import type { VectorLike } from './types.js';

export interface QuantizedInt8 {
  vector: Int8Array;
  scale: number;
}

/**
 * Symmetric Int8 scalar quantization: maps float32 vectors into [-127, 127].
 * Reduces vector RAM footprint by ~75% compared to Float32.
 */
export function quantizeInt8(vec: VectorLike): QuantizedInt8 {
  const len = vec.length;
  const out = new Int8Array(len);

  let maxAbs = 0;
  for (let i = 0; i < len; i++) {
    const abs = Math.abs(vec[i]!);
    if (abs > maxAbs) maxAbs = abs;
  }

  if (maxAbs === 0) {
    return { vector: out, scale: 0 };
  }

  const scale = maxAbs / 127;
  const invScale = 127 / maxAbs;
  for (let i = 0; i < len; i++) {
    const q = Math.round(vec[i]! * invScale);
    out[i] = q > 127 ? 127 : q < -127 ? -127 : q;
  }

  return { vector: out, scale };
}

/**
 * Reconstructs approximate Float32 vector from Int8 vector + scale factor.
 */
export function dequantizeInt8(vec: Int8Array, scale: number): Float32Array {
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i]! * scale;
  }
  return out;
}

/**
 * Approximate dot product of two Int8 quantized vectors using their scale factors.
 */
export function dotProductInt8(
  a: Int8Array,
  scaleA: number,
  b: Int8Array,
  scaleB: number
): number {
  if (a.length !== b.length) {
    throw new RangeError(`Vector dimension mismatch: ${a.length} vs ${b.length}`);
  }
  let dot = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i]! * b[i]!;
  }
  return dot * scaleA * scaleB;
}

/**
 * Cosine similarity directly on Int8 vectors (positive scale factors cancel out).
 */
export function cosineSimilarityInt8(a: Int8Array, b: Int8Array): number {
  if (a.length !== b.length) {
    throw new RangeError(`Vector dimension mismatch: ${a.length} vs ${b.length}`);
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i]!;
    const bv = b[i]!;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / Math.sqrt(normA * normB);
}

/**
 * Cosine similarity on Float32 / number[] vectors.
 */
export function cosineSimilarityFloat32(a: VectorLike, b: VectorLike): number {
  if (a.length !== b.length) {
    throw new RangeError(`Vector dimension mismatch: ${a.length} vs ${b.length}`);
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i]!;
    const bv = b[i]!;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / Math.sqrt(normA * normB);
}
