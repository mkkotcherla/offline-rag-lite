import {
  computeFloat32Norm,
  computeInt8Norm,
  dequantizeInt8,
  quantizeInt8,
} from './quantize.js';
import { sha256, sha256Async, timingSafeEqual } from './sha256.js';
import type { ColdChunkRecord, QuantizationMode, StoredChunk } from './types.js';

export const SNAPSHOT_MAGIC = 'ORAG';
export const SNAPSHOT_VERSION = 0x02;
export const SNAPSHOT_HEADER_BYTES = 32;
export const SNAPSHOT_SECTION_COUNT = 6;
export const SNAPSHOT_SECTION_ENTRY_BYTES = 16;
export const SNAPSHOT_DIRECTORY_BYTES = SNAPSHOT_SECTION_COUNT * SNAPSHOT_SECTION_ENTRY_BYTES; // 96
export const SNAPSHOT_PREFIX_BYTES = SNAPSHOT_HEADER_BYTES + SNAPSHOT_DIRECTORY_BYTES; // 128

export const FLAG_INT8 = 0x01;
export const FLAG_HAS_BM25 = 0x02;

export const SECTION_SHA256 = 0x01;
export const SECTION_SCALES_NORMS = 0x02;
export const SECTION_VECTOR_MATRIX = 0x03;
export const SECTION_BM25_DICT = 0x04;
export const SECTION_BM25_POSTINGS = 0x05;
export const SECTION_COLD_METADATA = 0x06;

export const DEFAULT_MAX_SNAPSHOT_BYTES = 100 * 1024 * 1024; // 100 MiB

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

/**
 * Thrown when SHA-256 integrity verification against corruption fails on snapshot import.
 */
export class SnapshotIntegrityError extends SnapshotError {
  constructor(message = 'Snapshot integrity verification failed: SHA-256 digest mismatch') {
    super(message);
    this.name = 'SnapshotIntegrityError';
  }
}

export interface SectionDirectoryEntry {
  sectionType: number;
  byteOffset: number;
  byteLength: number;
  elementCount: number;
}

/** Precompiled hot-tier index hydrated directly from Sections 0x02..0x05 + namespace table. */
export interface HotSnapshotIndex {
  version: number;
  quantization: QuantizationMode;
  dims: number;
  chunkCount: number;
  /** Float32[N] per-vector quantization scales (Section 0x02). */
  scales: Float32Array;
  /** Float32[N] precomputed quantized (or float32) L2 norms (Section 0x02). */
  norms: Float32Array;
  /** Packed Int8[N * d] vector matrix when quantization === 'int8' (Section 0x03). */
  vectorsInt8: Int8Array | null;
  /** Packed Float32[N * d] vector matrix when quantization === 'float32' (Section 0x03). */
  vectorsFloat32: Float32Array | null;
  /** Precompiled BM25 dictionary (Section 0x04). */
  avgDocLength: number;
  vocabMap: Map<string, number>;
  docFreqs: Uint32Array;
  /** Precompiled BM25 posting lists (Section 0x05). */
  docLengths: Uint16Array;
  postingOffsets: Uint32Array;
  chunkIndices: Uint32Array;
  termFreqs: Uint16Array;
  /** Logical namespace lookup table (from Section 0x06 header). */
  namespaces: string[];
  /** Uint16[N] mapping each chunk index 0..N-1 to its namespace index. */
  chunkNamespaceIds: Uint16Array;
  /** Chunk ID strings for each index 0..N-1 (needed to fetch top-K cold records). */
  chunkIds: string[];
}

export interface DecodedSnapshot {
  version: number;
  quantization: QuantizationMode;
  dims: number;
  chunks: StoredChunk[];
  hotIndex: HotSnapshotIndex;
}

export interface DecodeSnapshotOptions {
  /** Maximum allowed snapshot size in bytes. Defaults to 100 MiB. */
  maxSnapshotBytes?: number;
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: true });

function alignTo(offset: number, alignment: number): number {
  const rem = offset % alignment;
  return rem === 0 ? offset : offset + (alignment - rem);
}

/** Deterministic UTF-8 byte-order comparator matching Python's `str` sort on UTF-8 bytes. */
function compareUtf8Bytes(a: Uint8Array, b: Uint8Array): number {
  const minLen = Math.min(a.length, b.length);
  for (let i = 0; i < minLen; i++) {
    const diff = a[i]! - b[i]!;
    if (diff !== 0) return diff;
  }
  return a.length - b.length;
}

/** Canonical compact JSON stringifier with sorted keys matching Python json.dumps(..., sort_keys=True, separators=(',', ':')). */
export function canonicalJsonStringify(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'boolean' || typeof value === 'number' || typeof value === 'string') {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return '[' + value.map((item) => canonicalJsonStringify(item)).join(',') + ']';
  }
  if (typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).sort((a, b) =>
      compareUtf8Bytes(textEncoder.encode(a), textEncoder.encode(b))
    );
    const parts: string[] = [];
    for (const k of keys) {
      const v = obj[k];
      if (v === undefined) continue;
      parts.push(`${JSON.stringify(k)}:${canonicalJsonStringify(v)}`);
    }
    return '{' + parts.join(',') + '}';
  }
  return JSON.stringify(value);
}

/**
 * Encodes chunks into the deterministic 7-section v2 `.rag` binary wire format.
 * Produces byte-for-byte identical output to Python's `encode_snapshot()`.
 */
export function encodeSnapshot(
  chunks: StoredChunk[],
  quantization: QuantizationMode = 'int8'
): Uint8Array {
  const isInt8 = quantization === 'int8';
  const N = chunks.length;

  // 1. Determine uniform embedding dimensionality d
  let dims = 0;
  for (let i = 0; i < N; i++) {
    const c = chunks[i]!;
    const hasI8 = c.vectorInt8 != null && c.vectorInt8.length > 0;
    const hasF32 = c.vectorFloat32 != null && c.vectorFloat32.length > 0;
    if (!hasI8 && !hasF32) continue;
    const len = hasI8 ? c.vectorInt8!.length : c.vectorFloat32!.length;
    if (dims === 0) {
      dims = len;
    } else if (dims !== len) {
      throw new SnapshotError(`Inconsistent vector dimensions: expected ${dims}, got ${len}`);
    }
  }
  if (dims > 0xffff) {
    throw new SnapshotError(`Embedding dimensions ${dims} exceed uint16 maximum (65535)`);
  }

  // 2. Prepare Section 0x02 (scales + norms) and Section 0x03 (vector matrix)
  const scales = new Float32Array(N);
  const norms = new Float32Array(N);
  const matrixInt8 = isInt8 ? new Int8Array(N * dims) : null;
  const matrixFloat32 = !isInt8 ? new Float32Array(N * dims) : null;

  for (let i = 0; i < N; i++) {
    const c = chunks[i]!;
    const hasI8 = c.vectorInt8 != null && c.vectorInt8.length > 0;
    const hasF32 = c.vectorFloat32 != null && c.vectorFloat32.length > 0;
    if (!hasI8 && !hasF32) continue;

    if (isInt8) {
      if (hasI8) {
        matrixInt8!.set(c.vectorInt8!, i * dims);
        scales[i] = c.vectorScale ?? 1;
        norms[i] = c.vectorNorm ?? computeInt8Norm(c.vectorInt8!);
      } else {
        const q = quantizeInt8(c.vectorFloat32!);
        matrixInt8!.set(q.vector, i * dims);
        scales[i] = q.scale;
        norms[i] = q.norm;
      }
    } else {
      const f32 = hasF32
        ? c.vectorFloat32!
        : dequantizeInt8(c.vectorInt8!, c.vectorScale ?? 1);
      matrixFloat32!.set(f32, i * dims);
      scales[i] = 1;
      norms[i] = computeFloat32Norm(f32);
    }
  }

  // 3. Build Precompiled BM25 Dictionary (Section 0x04) & Posting Lists (Section 0x05)
  const docLengths = new Uint16Array(N);
  let totalTokens = 0;
  // term -> Array<[chunkIdx, tf]>
  const postingsMap = new Map<string, Array<[number, number]>>();

  for (let i = 0; i < N; i++) {
    const tokens = chunks[i]!.bm25Tokens;
    const dl = Math.min(tokens.length, 0xffff);
    docLengths[i] = dl;
    totalTokens += dl;

    const tfMap = new Map<string, number>();
    for (let t = 0; t < tokens.length; t++) {
      const tok = tokens[t]!;
      tfMap.set(tok, (tfMap.get(tok) ?? 0) + 1);
    }
    for (const [term, freq] of tfMap.entries()) {
      let list = postingsMap.get(term);
      if (!list) {
        list = [];
        postingsMap.set(term, list);
      }
      list.push([i, Math.min(freq, 0xffff)]);
    }
  }

  const avgDocLength = N > 0 ? totalTokens / N : 0;

  // Sort vocabulary deterministically by UTF-8 bytes
  const sortedTerms = Array.from(postingsMap.keys())
    .map((term) => ({ term, bytes: textEncoder.encode(term) }))
    .sort((a, b) => compareUtf8Bytes(a.bytes, b.bytes));

  const V = sortedTerms.length;
  let totalTermBytes = 0;
  let totalPostings = 0;
  for (let i = 0; i < V; i++) {
    totalTermBytes += sortedTerms[i]!.bytes.length;
    totalPostings += postingsMap.get(sortedTerms[i]!.term)!.length;
  }

  // Serialize Section 0x04
  const sec04Len = 8 + 4 + (V + 1) * 4 + V * 4 + totalTermBytes;
  const sec04 = new Uint8Array(sec04Len);
  const sec04View = new DataView(sec04.buffer);
  sec04View.setFloat64(0, avgDocLength, true);
  sec04View.setUint32(8, V, true);
  const termOffsetsStart = 12;
  const docFreqsStart = termOffsetsStart + (V + 1) * 4;
  const termBytesStart = docFreqsStart + V * 4;

  let curTermOff = 0;
  for (let i = 0; i < V; i++) {
    const entry = sortedTerms[i]!;
    const postings = postingsMap.get(entry.term)!;
    sec04View.setUint32(termOffsetsStart + i * 4, curTermOff, true);
    sec04View.setUint32(docFreqsStart + i * 4, postings.length, true);
    sec04.set(entry.bytes, termBytesStart + curTermOff);
    curTermOff += entry.bytes.length;
  }
  sec04View.setUint32(termOffsetsStart + V * 4, curTermOff, true);

  // Serialize Section 0x05
  const docLenBytes = N * 2;
  const docLenPad = docLenBytes % 4 === 0 ? 0 : 2;
  const sec05Len = docLenBytes + docLenPad + (V + 1) * 4 + totalPostings * 4 + totalPostings * 2;
  const sec05 = new Uint8Array(sec05Len);
  const sec05View = new DataView(sec05.buffer);
  for (let i = 0; i < N; i++) {
    sec05View.setUint16(i * 2, docLengths[i]!, true);
  }
  const postOffsetsStart = docLenBytes + docLenPad;
  const chunkIdxStart = postOffsetsStart + (V + 1) * 4;
  const termFreqStart = chunkIdxStart + totalPostings * 4;

  let curPost = 0;
  for (let i = 0; i < V; i++) {
    const postings = postingsMap.get(sortedTerms[i]!.term)!;
    sec05View.setUint32(postOffsetsStart + i * 4, curPost, true);
    for (let p = 0; p < postings.length; p++) {
      const [cIdx, tf] = postings[p]!;
      sec05View.setUint32(chunkIdxStart + curPost * 4, cIdx, true);
      sec05View.setUint16(termFreqStart + curPost * 2, tf, true);
      curPost++;
    }
  }
  sec05View.setUint32(postOffsetsStart + V * 4, curPost, true);

  // 4. Serialize Section 0x06 (Cold Document Metadata & Independently Addressable Text Blocks)
  const nsSet = new Set<string>();
  for (let i = 0; i < N; i++) nsSet.add(chunks[i]!.namespace);
  const sortedNamespaces = Array.from(nsSet)
    .map((ns) => ({ ns, bytes: textEncoder.encode(ns) }))
    .sort((a, b) => compareUtf8Bytes(a.bytes, b.bytes));
  const nsToId = new Map<string, number>();
  let nsTableBytesLen = 0;
  for (let i = 0; i < sortedNamespaces.length; i++) {
    nsToId.set(sortedNamespaces[i]!.ns, i);
    nsTableBytesLen += 2 + sortedNamespaces[i]!.bytes.length;
  }
  const nsTablePaddedLen = alignTo(4 + nsTableBytesLen, 4);
  const nsIdsBytesLen = N * 2;
  const nsIdsPad = nsIdsBytesLen % 4 === 0 ? 0 : 2;

  const encodedRecords: Array<{ idB: Uint8Array; textB: Uint8Array; metaB: Uint8Array }> = [];
  let totalRecordsBytes = 0;
  for (let i = 0; i < N; i++) {
    const c = chunks[i]!;
    const idB = textEncoder.encode(c.id);
    const textB = textEncoder.encode(c.text);
    const metaB = textEncoder.encode(canonicalJsonStringify(c.metadata ?? {}));
    if (idB.length > 0xffff) {
      throw new SnapshotError(`Chunk ID byte length exceeds uint16 max: ${c.id}`);
    }
    encodedRecords.push({ idB, textB, metaB });
    totalRecordsBytes += 2 + 4 + 4 + idB.length + textB.length + metaB.length;
  }

  const recordOffsetsStart = nsTablePaddedLen + nsIdsBytesLen + nsIdsPad;
  const recordsDataStart = recordOffsetsStart + (N + 1) * 4;
  const sec06 = new Uint8Array(recordsDataStart + totalRecordsBytes);
  const sec06View = new DataView(sec06.buffer);

  sec06View.setUint32(0, sortedNamespaces.length, true);
  let nsOff = 4;
  for (const item of sortedNamespaces) {
    sec06View.setUint16(nsOff, item.bytes.length, true);
    nsOff += 2;
    sec06.set(item.bytes, nsOff);
    nsOff += item.bytes.length;
  }

  for (let i = 0; i < N; i++) {
    sec06View.setUint16(nsTablePaddedLen + i * 2, nsToId.get(chunks[i]!.namespace)!, true);
  }

  let recOff = 0;
  for (let i = 0; i < N; i++) {
    const r = encodedRecords[i]!;
    sec06View.setUint32(recordOffsetsStart + i * 4, recOff, true);
    let pos = recordsDataStart + recOff;
    sec06View.setUint16(pos, r.idB.length, true);
    pos += 2;
    sec06View.setUint32(pos, r.textB.length, true);
    pos += 4;
    sec06View.setUint32(pos, r.metaB.length, true);
    pos += 4;
    sec06.set(r.idB, pos);
    pos += r.idB.length;
    sec06.set(r.textB, pos);
    pos += r.textB.length;
    sec06.set(r.metaB, pos);
    recOff += 10 + r.idB.length + r.textB.length + r.metaB.length;
  }
  sec06View.setUint32(recordOffsetsStart + N * 4, recOff, true);

  // 5. Compute deterministic aligned section offsets
  const sec01Offset = SNAPSHOT_PREFIX_BYTES; // 128
  const sec01Len = 32;

  const sec02Offset = sec01Offset + sec01Len; // 160 (8-byte aligned)
  const sec02Len = N * 8;

  const sec03Offset = alignTo(sec02Offset + sec02Len, 8);
  const sec03Len = isInt8 ? N * dims : N * dims * 4;

  const sec04Offset = alignTo(sec03Offset + sec03Len, 8);
  const sec05Offset = alignTo(sec04Offset + sec04Len, 4);
  const sec06Offset = alignTo(sec05Offset + sec05Len, 4);
  const totalBytes = sec06Offset + sec06.byteLength;

  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer);

  // Write Section 0x02 (scales Float32[N], norms Float32[N])
  let pos = sec02Offset;
  for (let i = 0; i < N; i++) {
    view.setFloat32(pos, scales[i]!, true);
    pos += 4;
  }
  for (let i = 0; i < N; i++) {
    view.setFloat32(pos, norms[i]!, true);
    pos += 4;
  }

  // Write Section 0x03 (vector matrix)
  pos = sec03Offset;
  if (isInt8) {
    for (let i = 0; i < matrixInt8!.length; i++) {
      out[pos++] = matrixInt8![i]! & 0xff;
    }
  } else {
    for (let i = 0; i < matrixFloat32!.length; i++) {
      view.setFloat32(pos, matrixFloat32![i]!, true);
      pos += 4;
    }
  }

  // Write Sections 0x04, 0x05, 0x06
  out.set(sec04, sec04Offset);
  out.set(sec05, sec05Offset);
  out.set(sec06, sec06Offset);

  // Compute SHA-256 over sections 0x02..0x06 (bytes sec02Offset..totalBytes)
  const digest = sha256(out.subarray(sec02Offset));
  out.set(digest, sec01Offset);

  // Write 32-byte File Header
  out[0] = 0x4f; // 'O'
  out[1] = 0x52; // 'R'
  out[2] = 0x41; // 'A'
  out[3] = 0x47; // 'G'
  out[4] = SNAPSHOT_VERSION;
  out[5] = (isInt8 ? FLAG_INT8 : 0) | FLAG_HAS_BM25;
  view.setUint16(6, dims, true);
  view.setUint32(8, N, true);
  view.setUint16(12, SNAPSHOT_SECTION_COUNT, true);
  // [14..16] reserved zeros
  view.setUint32(16, totalBytes - SNAPSHOT_PREFIX_BYTES, true);
  // [20..32] reserved zeros

  // Write 96-byte Section Directory (6 * 16 bytes)
  const entries: SectionDirectoryEntry[] = [
    { sectionType: SECTION_SHA256, byteOffset: sec01Offset, byteLength: sec01Len, elementCount: 1 },
    { sectionType: SECTION_SCALES_NORMS, byteOffset: sec02Offset, byteLength: sec02Len, elementCount: N },
    { sectionType: SECTION_VECTOR_MATRIX, byteOffset: sec03Offset, byteLength: sec03Len, elementCount: N * dims },
    { sectionType: SECTION_BM25_DICT, byteOffset: sec04Offset, byteLength: sec04Len, elementCount: V },
    { sectionType: SECTION_BM25_POSTINGS, byteOffset: sec05Offset, byteLength: sec05Len, elementCount: totalPostings },
    { sectionType: SECTION_COLD_METADATA, byteOffset: sec06Offset, byteLength: sec06.byteLength, elementCount: N },
  ];

  let dirOff = SNAPSHOT_HEADER_BYTES;
  for (const e of entries) {
    view.setUint32(dirOff, e.sectionType, true);
    view.setUint32(dirOff + 4, e.byteOffset, true);
    view.setUint32(dirOff + 8, e.byteLength, true);
    view.setUint32(dirOff + 12, e.elementCount, true);
    dirOff += SNAPSHOT_SECTION_ENTRY_BYTES;
  }

  return out;
}

interface ParsedEnvelope {
  version: number;
  flags: number;
  quantization: QuantizationMode;
  dims: number;
  chunkCount: number;
  sections: Map<number, SectionDirectoryEntry>;
  expectedDigest: Uint8Array;
  digestSpanStart: number;
  digestSpanEnd: number;
}

/**
 * Strict pre-allocation validation of header, bounds, non-overlapping section directory,
 * and exact byte lengths. Allocates zero TypedArray data buffers on failure.
 */
function parseAndValidateEnvelope(
  data: Uint8Array,
  maxSnapshotBytes: number
): ParsedEnvelope {
  if (data.byteLength > maxSnapshotBytes) {
    throw new SnapshotError(
      `Snapshot size (${data.byteLength} bytes) exceeds maxSnapshotBytes limit (${maxSnapshotBytes} bytes)`
    );
  }
  if (data.byteLength < SNAPSHOT_PREFIX_BYTES) {
    throw new SnapshotError('Snapshot truncated: smaller than 128-byte header + section directory');
  }

  const magic = String.fromCharCode(data[0]!, data[1]!, data[2]!, data[3]!);
  if (magic !== SNAPSHOT_MAGIC) {
    throw new SnapshotError(`Invalid snapshot magic bytes: expected "ORAG", got "${magic}"`);
  }

  const version = data[4]!;
  if (version !== SNAPSHOT_VERSION) {
    throw new SnapshotError(
      `Unsupported snapshot protocol version: 0x${version.toString(16).padStart(2, '0')} (expected 0x02)`
    );
  }

  const flags = data[5]!;
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const dims = view.getUint16(6, true);
  const chunkCount = view.getUint32(8, true);
  const sectionCount = view.getUint16(12, true);
  const payloadLen = view.getUint32(16, true);

  if (sectionCount !== SNAPSHOT_SECTION_COUNT) {
    throw new SnapshotError(
      `Invalid section directory count: expected ${SNAPSHOT_SECTION_COUNT}, got ${sectionCount}`
    );
  }
  if (SNAPSHOT_PREFIX_BYTES + payloadLen !== data.byteLength) {
    throw new SnapshotError(
      `Snapshot payload length mismatch: header declares ${payloadLen} bytes, actual ${data.byteLength - SNAPSHOT_PREFIX_BYTES}`
    );
  }

  const sections = new Map<number, SectionDirectoryEntry>();
  const ordered: SectionDirectoryEntry[] = [];
  let dirOff = SNAPSHOT_HEADER_BYTES;
  for (let i = 0; i < sectionCount; i++) {
    const entry: SectionDirectoryEntry = {
      sectionType: view.getUint32(dirOff, true),
      byteOffset: view.getUint32(dirOff + 4, true),
      byteLength: view.getUint32(dirOff + 8, true),
      elementCount: view.getUint32(dirOff + 12, true),
    };
    dirOff += SNAPSHOT_SECTION_ENTRY_BYTES;

    if (sections.has(entry.sectionType)) {
      throw new SnapshotError(`Duplicate section type 0x${entry.sectionType.toString(16)}`);
    }
    if (entry.byteOffset < SNAPSHOT_PREFIX_BYTES || entry.byteOffset + entry.byteLength > data.byteLength) {
      throw new SnapshotError(
        `Section 0x${entry.sectionType.toString(16)} out of bounds (${entry.byteOffset}..${entry.byteOffset + entry.byteLength} vs ${data.byteLength})`
      );
    }
    sections.set(entry.sectionType, entry);
    ordered.push(entry);
  }

  // Verify required section types 0x01..0x06 exist and do not overlap
  for (let t = SECTION_SHA256; t <= SECTION_COLD_METADATA; t++) {
    if (!sections.has(t)) {
      throw new SnapshotError(`Missing required section 0x${t.toString(16)}`);
    }
  }
  ordered.sort((a, b) => a.byteOffset - b.byteOffset);
  for (let i = 1; i < ordered.length; i++) {
    const prev = ordered[i - 1]!;
    const curr = ordered[i]!;
    if (prev.byteOffset + prev.byteLength > curr.byteOffset) {
      throw new SnapshotError(
        `Overlapping sections 0x${prev.sectionType.toString(16)} and 0x${curr.sectionType.toString(16)}`
      );
    }
  }

  const isInt8 = (flags & FLAG_INT8) !== 0;
  const sec01 = sections.get(SECTION_SHA256)!;
  const sec02 = sections.get(SECTION_SCALES_NORMS)!;
  const sec03 = sections.get(SECTION_VECTOR_MATRIX)!;
  const sec06 = sections.get(SECTION_COLD_METADATA)!;

  if (sec01.byteLength !== 32) {
    throw new SnapshotError(`Invalid SHA-256 section length: expected 32, got ${sec01.byteLength}`);
  }
  if (sec02.byteLength !== chunkCount * 8) {
    throw new SnapshotError(
      `Invalid Section 0x02 length: expected ${chunkCount * 8}, got ${sec02.byteLength}`
    );
  }
  const expectedSec03Len = isInt8 ? chunkCount * dims : chunkCount * dims * 4;
  if (sec03.byteLength !== expectedSec03Len) {
    throw new SnapshotError(
      `Invalid Section 0x03 length: expected ${expectedSec03Len}, got ${sec03.byteLength}`
    );
  }
  if (sec03.byteOffset % 8 !== 0) {
    throw new SnapshotError(`Section 0x03 vector matrix is not 8-byte aligned (offset ${sec03.byteOffset})`);
  }

  return {
    version,
    flags,
    quantization: isInt8 ? 'int8' : 'float32',
    dims,
    chunkCount,
    sections,
    expectedDigest: data.subarray(sec01.byteOffset, sec01.byteOffset + 32),
    digestSpanStart: sec02.byteOffset,
    digestSpanEnd: sec06.byteOffset + sec06.byteLength,
  };
}

/**
 * Hydrates the hot-tier structures (Sections 0x02..0x05 + namespace/ID metadata from Section 0x06)
 * AND yields cold records chunk-by-chunk via `onColdBatch` without holding the full raw text corpus in JS heap.
 */
export async function hydrateSnapshotStreaming(
  data: Uint8Array,
  onColdBatch: (batch: ColdChunkRecord[]) => Promise<void>,
  options: { maxSnapshotBytes?: number; coldBatchSize?: number } = {}
): Promise<HotSnapshotIndex> {
  const maxBytes = options.maxSnapshotBytes ?? DEFAULT_MAX_SNAPSHOT_BYTES;
  const batchSize = Math.max(1, options.coldBatchSize ?? 500);

  const env = parseAndValidateEnvelope(data, maxBytes);

  // Verify SHA-256 via Web Crypto (crypto.subtle.digest) before allocating any buffers
  const actualDigest = await sha256Async(
    data.subarray(env.digestSpanStart, env.digestSpanEnd)
  );
  if (!timingSafeEqual(env.expectedDigest, actualDigest)) {
    throw new SnapshotIntegrityError();
  }

  const hot = hydrateHotSections(data, env);

  // Stream Section 0x06 cold records in bounded batches directly to IndexedDB / callback
  const sec06 = env.sections.get(SECTION_COLD_METADATA)!;
  const { recordOffsetsStart, recordsDataStart } = parseSec06Header(data, sec06, env.chunkCount);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);

  let batch: ColdChunkRecord[] = [];
  for (let i = 0; i < env.chunkCount; i++) {
    const recStart = recordsDataStart + view.getUint32(recordOffsetsStart + i * 4, true);
    const recEnd = recordsDataStart + view.getUint32(recordOffsetsStart + (i + 1) * 4, true);
    if (recEnd < recStart || recEnd > sec06.byteOffset + sec06.byteLength) {
      throw new SnapshotError(`Cold record ${i} byte span out of bounds`);
    }
    const record = decodeColdRecord(data, view, recStart, hot.namespaces[hot.chunkNamespaceIds[i]!]!);
    batch.push(record);
    if (batch.length >= batchSize) {
      await onColdBatch(batch);
      batch = [];
    }
  }
  if (batch.length > 0) {
    await onColdBatch(batch);
  }

  return hot;
}

/**
 * Synchronous full decoder (for in-memory usage, unit tests, and Python parity checks).
 * Validates envelope and verifies SHA-256 digest before allocating buffers.
 */
export function decodeSnapshot(
  data: Uint8Array,
  options: DecodeSnapshotOptions = {}
): DecodedSnapshot {
  const maxBytes = options.maxSnapshotBytes ?? DEFAULT_MAX_SNAPSHOT_BYTES;
  const env = parseAndValidateEnvelope(data, maxBytes);

  const actualDigest = sha256(data.subarray(env.digestSpanStart, env.digestSpanEnd));
  if (!timingSafeEqual(env.expectedDigest, actualDigest)) {
    throw new SnapshotIntegrityError();
  }

  const hot = hydrateHotSections(data, env);
  const sec06 = env.sections.get(SECTION_COLD_METADATA)!;
  const { recordOffsetsStart, recordsDataStart } = parseSec06Header(data, sec06, env.chunkCount);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);

  // Reconstruct per-chunk token lists from precompiled postings for StoredChunk compatibility
  const chunkTokens: string[][] = Array.from({ length: env.chunkCount }, () => []);
  for (const [term, termId] of hot.vocabMap.entries()) {
    const pStart = hot.postingOffsets[termId]!;
    const pEnd = hot.postingOffsets[termId + 1]!;
    for (let p = pStart; p < pEnd; p++) {
      const cIdx = hot.chunkIndices[p]!;
      const tf = hot.termFreqs[p]!;
      const arr = chunkTokens[cIdx]!;
      for (let k = 0; k < tf; k++) arr.push(term);
    }
  }

  const chunks: StoredChunk[] = [];
  for (let i = 0; i < env.chunkCount; i++) {
    const recStart = recordsDataStart + view.getUint32(recordOffsetsStart + i * 4, true);
    const ns = hot.namespaces[hot.chunkNamespaceIds[i]!]!;
    const cold = decodeColdRecord(data, view, recStart, ns);

    const chunk: StoredChunk = {
      id: cold.id,
      namespace: cold.namespace,
      text: cold.text,
      metadata: cold.metadata,
      bm25Tokens: chunkTokens[i]!,
    };

    if (env.dims > 0 && (hot.norms[i]! > 0 || hot.scales[i]! > 0)) {
      if (env.quantization === 'int8' && hot.vectorsInt8) {
        chunk.vectorInt8 = hot.vectorsInt8.slice(i * env.dims, (i + 1) * env.dims);
        chunk.vectorScale = hot.scales[i]!;
        chunk.vectorNorm = hot.norms[i]!;
      } else if (env.quantization === 'float32' && hot.vectorsFloat32) {
        chunk.vectorFloat32 = hot.vectorsFloat32.slice(i * env.dims, (i + 1) * env.dims);
        chunk.vectorScale = 1;
        chunk.vectorNorm = hot.norms[i]!;
      }
    }
    chunks.push(chunk);
  }

  return {
    version: env.version,
    quantization: env.quantization,
    dims: env.dims,
    chunks,
    hotIndex: hot,
  };
}

function hydrateHotSections(data: Uint8Array, env: ParsedEnvelope): HotSnapshotIndex {
  const N = env.chunkCount;
  const dims = env.dims;
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);

  // Section 0x02: scales + norms
  const sec02 = env.sections.get(SECTION_SCALES_NORMS)!;
  const scales = new Float32Array(N);
  const norms = new Float32Array(N);
  let pos = sec02.byteOffset;
  for (let i = 0; i < N; i++) {
    scales[i] = view.getFloat32(pos, true);
    pos += 4;
  }
  for (let i = 0; i < N; i++) {
    norms[i] = view.getFloat32(pos, true);
    pos += 4;
  }

  // Section 0x03: vector matrix
  const sec03 = env.sections.get(SECTION_VECTOR_MATRIX)!;
  let vectorsInt8: Int8Array | null = null;
  let vectorsFloat32: Float32Array | null = null;
  if (env.quantization === 'int8') {
    vectorsInt8 = new Int8Array(N * dims);
    for (let i = 0; i < N * dims; i++) {
      const raw = data[sec03.byteOffset + i]!;
      vectorsInt8[i] = raw > 127 ? raw - 256 : raw;
    }
  } else {
    vectorsFloat32 = new Float32Array(N * dims);
    pos = sec03.byteOffset;
    for (let i = 0; i < N * dims; i++) {
      vectorsFloat32[i] = view.getFloat32(pos, true);
      pos += 4;
    }
  }

  // Section 0x04: BM25 Dictionary
  const sec04 = env.sections.get(SECTION_BM25_DICT)!;
  if (sec04.byteLength < 16) {
    throw new SnapshotError('Section 0x04 BM25 dictionary truncated');
  }
  const avgDocLength = view.getFloat64(sec04.byteOffset, true);
  const V = view.getUint32(sec04.byteOffset + 8, true);
  const termOffsetsStart = sec04.byteOffset + 12;
  const docFreqsStart = termOffsetsStart + (V + 1) * 4;
  const termBytesStart = docFreqsStart + V * 4;
  if (termBytesStart > sec04.byteOffset + sec04.byteLength) {
    throw new SnapshotError('Section 0x04 BM25 dictionary table out of bounds');
  }

  const vocabMap = new Map<string, number>();
  const docFreqs = new Uint32Array(V);
  for (let i = 0; i < V; i++) {
    const tStart = view.getUint32(termOffsetsStart + i * 4, true);
    const tEnd = view.getUint32(termOffsetsStart + (i + 1) * 4, true);
    const term = textDecoder.decode(data.subarray(termBytesStart + tStart, termBytesStart + tEnd));
    vocabMap.set(term, i);
    docFreqs[i] = view.getUint32(docFreqsStart + i * 4, true);
  }

  // Section 0x05: BM25 Postings
  const sec05 = env.sections.get(SECTION_BM25_POSTINGS)!;
  const docLenBytes = N * 2;
  const docLenPad = docLenBytes % 4 === 0 ? 0 : 2;
  const postOffsetsStart = sec05.byteOffset + docLenBytes + docLenPad;
  const P = sec05.elementCount;
  const chunkIdxStart = postOffsetsStart + (V + 1) * 4;
  const termFreqStart = chunkIdxStart + P * 4;
  if (termFreqStart + P * 2 !== sec05.byteOffset + sec05.byteLength) {
    throw new SnapshotError('Section 0x05 BM25 postings length mismatch');
  }

  const docLengths = new Uint16Array(N);
  for (let i = 0; i < N; i++) {
    docLengths[i] = view.getUint16(sec05.byteOffset + i * 2, true);
  }
  const postingOffsets = new Uint32Array(V + 1);
  for (let i = 0; i <= V; i++) {
    postingOffsets[i] = view.getUint32(postOffsetsStart + i * 4, true);
  }
  const chunkIndices = new Uint32Array(P);
  for (let i = 0; i < P; i++) {
    chunkIndices[i] = view.getUint32(chunkIdxStart + i * 4, true);
  }
  const termFreqs = new Uint16Array(P);
  for (let i = 0; i < P; i++) {
    termFreqs[i] = view.getUint16(termFreqStart + i * 2, true);
  }

  // Section 0x06 header: namespaces + chunkNamespaceIds + chunkIds (only IDs, not raw text!)
  const sec06 = env.sections.get(SECTION_COLD_METADATA)!;
  const { namespaces, chunkNamespaceIds, recordOffsetsStart, recordsDataStart } = parseSec06Header(
    data,
    sec06,
    N
  );

  const chunkIds: string[] = new Array(N);
  for (let i = 0; i < N; i++) {
    const recStart = recordsDataStart + view.getUint32(recordOffsetsStart + i * 4, true);
    const idLen = view.getUint16(recStart, true);
    chunkIds[i] = textDecoder.decode(data.subarray(recStart + 10, recStart + 10 + idLen));
  }

  return {
    version: env.version,
    quantization: env.quantization,
    dims,
    chunkCount: N,
    scales,
    norms,
    vectorsInt8,
    vectorsFloat32,
    avgDocLength,
    vocabMap,
    docFreqs,
    docLengths,
    postingOffsets,
    chunkIndices,
    termFreqs,
    namespaces,
    chunkNamespaceIds,
    chunkIds,
  };
}

function parseSec06Header(
  data: Uint8Array,
  sec06: SectionDirectoryEntry,
  N: number
): {
  namespaces: string[];
  chunkNamespaceIds: Uint16Array;
  recordOffsetsStart: number;
  recordsDataStart: number;
} {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const base = sec06.byteOffset;
  const nsCount = view.getUint32(base, true);
  const namespaces: string[] = [];
  let nsOff = 4;
  for (let i = 0; i < nsCount; i++) {
    const len = view.getUint16(base + nsOff, true);
    nsOff += 2;
    namespaces.push(textDecoder.decode(data.subarray(base + nsOff, base + nsOff + len)));
    nsOff += len;
  }
  const nsTablePaddedLen = alignTo(nsOff, 4);
  const chunkNamespaceIds = new Uint16Array(N);
  for (let i = 0; i < N; i++) {
    chunkNamespaceIds[i] = view.getUint16(base + nsTablePaddedLen + i * 2, true);
  }
  const nsIdsPad = (N * 2) % 4 === 0 ? 0 : 2;
  const recordOffsetsStart = base + nsTablePaddedLen + N * 2 + nsIdsPad;
  const recordsDataStart = recordOffsetsStart + (N + 1) * 4;
  return { namespaces, chunkNamespaceIds, recordOffsetsStart, recordsDataStart };
}

function decodeColdRecord(
  data: Uint8Array,
  view: DataView,
  recStart: number,
  namespace: string
): ColdChunkRecord {
  const idLen = view.getUint16(recStart, true);
  const textLen = view.getUint32(recStart + 2, true);
  const metaLen = view.getUint32(recStart + 6, true);
  let pos = recStart + 10;
  const id = textDecoder.decode(data.subarray(pos, pos + idLen));
  pos += idLen;
  const text = textDecoder.decode(data.subarray(pos, pos + textLen));
  pos += textLen;
  const metaStr = textDecoder.decode(data.subarray(pos, pos + metaLen));
  const metadata = metaStr ? (JSON.parse(metaStr) as Record<string, unknown>) : {};
  return { id, namespace, text, metadata };
}
