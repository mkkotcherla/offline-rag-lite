import type { ChatContextOptions, ChatContextResult, SearchResult } from './types.js';

const DEFAULT_MAX_TOKENS = 1500;
const DEFAULT_SEPARATOR = '\n\n---\n\n';
const DEFAULT_TAG_NAME = 'retrieved_context';

function defaultEstimateTokens(text: string): number {
  return Math.ceil(text.length / 4);
}

function normalizeForDedup(text: string): string {
  return text.toLowerCase().replace(/\s+/g, ' ').trim();
}

/**
 * Detects whether two chunks are exact duplicates or substantially overlapping
 * (e.g. adjacent chunks sharing a large overlap region or containment).
 */
function isDuplicateOrHeavilyOverlapping(candidate: string, existing: string[]): boolean {
  const normCand = normalizeForDedup(candidate);
  if (!normCand) return true;

  for (const prev of existing) {
    const normPrev = normalizeForDedup(prev);
    if (normCand === normPrev) return true;
    if (normPrev.includes(normCand)) return true;

    // Check significant token Jaccard overlap (> 85%)
    const candWords = new Set(normCand.split(' '));
    const prevWords = new Set(normPrev.split(' '));
    let intersection = 0;
    for (const w of candWords) {
      if (prevWords.has(w)) intersection++;
    }
    const union = candWords.size + prevWords.size - intersection;
    if (union > 0 && intersection / union >= 0.85) {
      return true;
    }
  }
  return false;
}

/**
 * Strips overlapping prefix from `text` if it duplicates the suffix of any previously selected chunk.
 */
function trimLeadingOverlap(text: string, previousTexts: string[], minOverlapChars = 24): string {
  for (const prev of previousTexts) {
    const maxCheck = Math.min(prev.length, text.length, 256);
    for (let len = maxCheck; len >= minOverlapChars; len--) {
      if (prev.endsWith(text.slice(0, len))) {
        const trimmed = text.slice(len).trimStart();
        if (trimmed.length > 0) {
          return trimmed;
        }
      }
    }
  }
  return text;
}

/**
 * Escapes any closing delimiter tag inside retrieved chunk text to preserve structural framing
 * (structural context delimiters, not a complete prompt-injection defense).
 */
function sanitizeBoundaryTag(text: string, tagName: string): string {
  const closingPattern = new RegExp(`</${tagName}>`, 'gi');
  return text.replace(closingPattern, `<\\/${tagName}>`);
}

/**
 * Selects top-K chunks within a `maxTokens` budget, deduplicates overlapping chunks,
 * and wraps the resulting context in structural `<retrieved_context>` delimiters.
 */
export function buildChatContext(
  results: SearchResult[],
  options: ChatContextOptions = {}
): ChatContextResult {
  const maxTokens = options.maxTokens ?? DEFAULT_MAX_TOKENS;
  const estimateTokens = options.estimateTokens ?? defaultEstimateTokens;
  const separator = options.separator ?? DEFAULT_SEPARATOR;
  const tagName = options.tagName ?? DEFAULT_TAG_NAME;

  const openTag = `<${tagName}>`;
  const closeTag = `</${tagName}>`;
  const wrapperTokens = estimateTokens(`${openTag}\n\n${closeTag}`);
  const sepTokens = estimateTokens(separator);

  const selected: SearchResult[] = [];
  const selectedTexts: string[] = [];
  let usedTokens = wrapperTokens;
  let truncated = false;

  for (const result of results) {
    const safeRaw = sanitizeBoundaryTag(result.text, tagName);
    if (isDuplicateOrHeavilyOverlapping(safeRaw, selectedTexts)) {
      continue;
    }

    const safeText = trimLeadingOverlap(safeRaw, selectedTexts);
    const chunkTokens = estimateTokens(safeText) + (selected.length > 0 ? sepTokens : 0);

    if (usedTokens + chunkTokens > maxTokens) {
      truncated = true;
      continue;
    }

    usedTokens += chunkTokens;
    selected.push({ ...result, text: safeText });
    selectedTexts.push(safeText);
  }

  const body = selectedTexts.join(separator);
  const context = body ? `${openTag}\n${body}\n${closeTag}` : `${openTag}${closeTag}`;

  return {
    context,
    chunks: selected,
    estimatedTokens: body ? usedTokens : estimateTokens(context),
    truncated,
  };
}
