import type { ChunkOptions } from './types.js';

const DEFAULT_CHUNK_SIZE = 512;
const DEFAULT_OVERLAP = 64;

/**
 * Splits text or Markdown into sentence- and paragraph-aware chunks without breaking words.
 */
export function chunkText(text: string, options: ChunkOptions = {}): string[] {
  const chunkSize = options.chunkSize ?? DEFAULT_CHUNK_SIZE;
  const overlap = options.overlap ?? DEFAULT_OVERLAP;

  if (chunkSize <= 0) {
    throw new RangeError('chunkSize must be a positive integer');
  }
  if (overlap < 0 || overlap >= chunkSize) {
    throw new RangeError('overlap must be >= 0 and < chunkSize');
  }

  const normalized = text.replace(/\r\n/g, '\n').trim();
  if (!normalized) {
    return [];
  }
  if (normalized.length <= chunkSize) {
    return [normalized];
  }

  const units = splitIntoUnits(normalized, chunkSize);
  const chunks: string[] = [];
  let current = '';

  for (const unit of units) {
    const candidate = current ? joinUnits(current, unit) : unit;
    if (candidate.length <= chunkSize) {
      current = candidate;
      continue;
    }

    if (current) {
      chunks.push(current.trim());
    }

    // Build overlap tail from the previous chunk without breaking words
    const tail = overlap > 0 && current ? extractOverlapTail(current, overlap) : '';
    const withOverlap = tail ? joinUnits(tail, unit) : unit;

    if (withOverlap.length <= chunkSize) {
      current = withOverlap;
    } else {
      // Unit itself is close to chunkSize; start cleanly with the unit
      current = unit;
    }
  }

  if (current.trim()) {
    chunks.push(current.trim());
  }

  return chunks;
}

function joinUnits(a: string, b: string): string {
  if (a.endsWith('\n') || b.startsWith('\n')) {
    return a + b;
  }
  return `${a} ${b}`;
}

/**
 * Splits text into paragraphs -> sentences -> words, ensuring no unit exceeds chunkSize
 * unless a single indivisible token exceeds chunkSize.
 */
function splitIntoUnits(text: string, maxLen: number): string[] {
  const units: string[] = [];
  const paragraphs = text.split(/\n{2,}/);

  for (const rawPara of paragraphs) {
    const para = rawPara.trim();
    if (!para) continue;

    if (para.length <= maxLen) {
      units.push(para);
      continue;
    }

    // Split paragraph by newlines or sentence boundaries
    const sentences = splitSentences(para);
    for (const sentence of sentences) {
      if (sentence.length <= maxLen) {
        units.push(sentence);
      } else {
        // Fall back to word-level packing without breaking words
        units.push(...splitByWords(sentence, maxLen));
      }
    }
  }

  return units;
}

function splitSentences(para: string): string[] {
  // Split after sentence-ending punctuation followed by whitespace, or on single newlines
  const parts = para.split(/(?<=[.!?])\s+|\n+/);
  return parts.map((p) => p.trim()).filter(Boolean);
}

function splitByWords(text: string, maxLen: number): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  const segments: string[] = [];
  let buf = '';

  for (const word of words) {
    if (!buf) {
      buf = word;
      continue;
    }
    if (buf.length + 1 + word.length <= maxLen) {
      buf = `${buf} ${word}`;
    } else {
      segments.push(buf);
      buf = word;
    }
  }

  if (buf) {
    segments.push(buf);
  }
  return segments;
}

/**
 * Extracts up to `overlap` characters from the end of `text`, aligned to a word boundary
 * so words are never broken.
 */
function extractOverlapTail(text: string, overlap: number): string {
  if (overlap <= 0 || text.length <= overlap) {
    return text.trim();
  }
  const start = text.length - overlap;
  // Find the first whitespace at or after `start` to avoid cutting a word in half
  const slice = text.slice(start);
  // If the character just before `start` is already whitespace, `start` is a word boundary
  if (/\s/.test(text[start - 1] ?? '')) {
    return slice.trim();
  }
  const nextSpace = slice.search(/\s/);
  if (nextSpace === -1) {
    return '';
  }
  return slice.slice(nextSpace + 1).trim();
}
