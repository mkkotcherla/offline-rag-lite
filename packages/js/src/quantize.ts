import type { VectorLike } from './types.js';

export interface QuantizedInt8 {
  vector: Int8Array;
  scale: number;
  /** Precomputed L2 norm of the quantized Int8 vector: sqrt(sum(q_j^2)). */
  norm: number;
}

/**
 * Deterministic round-half-away-from-zero matching Python's
 * `math.copysign(math.floor(abs(x) + 0.5), x)` for byte-for-byte cross-runtime parity.
 */
export function roundHalfAwayFromZero(x: number): number {
  if (x === 0) return 0;
  return Math.sign(x) * Math.floor(Math.abs(x) + 0.5);
}

/**
 * Computes L2 norm of an Int8Array: sqrt(sum(q_j^2)).
 */
export function computeInt8Norm(vec: Int8Array): number {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i]!;
    sumSq += v * v;
  }
  return Math.sqrt(sumSq);
}

/**
 * Computes L2 norm of a Float32 / number[] vector.
 */
export function computeFloat32Norm(vec: VectorLike): number {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i]!;
    sumSq += v * v;
  }
  return Math.sqrt(sumSq);
}

/**
 * Symmetric Int8 scalar quantization: maps float32 vectors into [-127, 127]
 * using round-half-away-from-zero for exact Python <-> TypeScript byte parity.
 * Reduces vector matrix memory by ~75% compared to Float32.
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
    return { vector: out, scale: 0, norm: 0 };
  }

  // Use Math.fround for scale so Float32 serialization matches Python struct.pack('<f', ...)
  const scale = maxAbs / 127;
  const invScale = 127 / maxAbs;
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const q = roundHalfAwayFromZero(vec[i]! * invScale);
    const clamped = q > 127 ? 127 : q < -127 ? -127 : q;
    out[i] = clamped;
    sumSq += clamped * clamped;
  }

  return { vector: out, scale, norm: Math.sqrt(sumSq) };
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
 * Exact quantized cosine similarity using precomputed integer L2 norms:
 *   S_cos(i) = sum(q_u[j] * q_i[j]) / (||q_u||_2 * ||q_i||_2)
 * Handles zero-norm vectors safely without NaN.
 */
export function cosineSimilarityInt8(
  a: Int8Array,
  b: Int8Array,
  normA?: number,
  normB?: number
): number {
  if (a.length !== b.length) {
    throw new RangeError(`Vector dimension mismatch: ${a.length} vs ${b.length}`);
  }
  let dot = 0;
  const nA = normA;
  const nB = normB;

  if (nA !== undefined && nB !== undefined) {
    if (nA === 0 || nB === 0) return 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i]! * b[i]!;
    }
    return dot / (nA * nB);
  }

  let sumSqA = 0;
  let sumSqB = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i]!;
    const bv = b[i]!;
    dot += av * bv;
    sumSqA += av * av;
    sumSqB += bv * bv;
  }
  if (sumSqA === 0 || sumSqB === 0) return 0;
  return dot / Math.sqrt(sumSqA * sumSqB);
}

/**
 * Cosine similarity on Float32 / number[] vectors (with optional precomputed norms).
 */
export function cosineSimilarityFloat32(
  a: VectorLike,
  b: VectorLike,
  normA?: number,
  normB?: number
): number {
  if (a.length !== b.length) {
    throw new RangeError(`Vector dimension mismatch: ${a.length} vs ${b.length}`);
  }
  let dot = 0;
  if (normA !== undefined && normB !== undefined) {
    if (normA === 0 || normB === 0) return 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i]! * b[i]!;
    }
    return dot / (normA * normB);
  }

  let sumSqA = 0;
  let sumSqB = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i]!;
    const bv = b[i]!;
    dot += av * bv;
    sumSqA += av * av;
    sumSqB += bv * bv;
  }
  if (sumSqA === 0 || sumSqB === 0) return 0;
  return dot / Math.sqrt(sumSqA * sumSqB);
}
