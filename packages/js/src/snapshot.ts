import { dequantizeInt8, quantizeInt8 } from './quantize.js';
import { sha256, timingSafeEqual } from './sha256.js';
import type { QuantizationMode, StoredChunk } from './types.js';

export const SNAPSHOT_MAGIC = 'ORAG';
export const SNAPSHOT_VERSION = 0x01;
export const SNAPSHOT_HEADER_BYTES = 44;

export const QUANT_FLOAT32 = 0;
export const QUANT_INT8 = 1;

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

export interface DecodedSnapshot {
  version: number;
  quantization: QuantizationMode;
  dims: number;
  chunks: StoredChunk[];
}

interface SerializedChunkMeta {
  id: string;
  namespace: string;
  text: string;
  metadata: Record<string, unknown>;
  bm25Tokens: string[];
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: true });

/**
 * Encodes chunks into the cross-platform portable `.rag` v1 binary format.
 *
 * Binary layout (Little-Endian):
 * Header (44 bytes):
 *   [0..4]   Magic bytes "ORAG"
 *   [4]      Version (0x01)
 *   [5]      Quantization mode (0 = float32, 1 = int8)
 *   [6..8]   Embedding dimensions (uint16)
 *   [8..12]  Chunk count (uint32)
 *   [12..44] SHA-256 checksum over payload bytes [44..EOF]
 *
 * Payload:
 *   presenceMask:       chunkCount bytes (1 = has vector, 0 = no vector)
 *   vectorMatrix:       packed Int8 (vectorCount * dims bytes) or Float32 LE (vectorCount * dims * 4 bytes)
 *   scales:             if int8: vectorCount * 4 bytes (Float32 LE); if float32: 0 bytes
 *   metadataByteLength: uint32 LE (4 bytes)
 *   metadataJson:       UTF-8 JSON array of { id, namespace, text, metadata, bm25Tokens }
 */
export function encodeSnapshot(
  chunks: StoredChunk[],
  quantization: QuantizationMode = 'int8'
): Uint8Array {
  const quantByte = quantization === 'int8' ? QUANT_INT8 : QUANT_FLOAT32;
  const chunkCount = chunks.length;

  // Determine uniform embedding dimensions across chunks that have vectors
  let dims = 0;
  const presenceMask = new Uint8Array(chunkCount);
  let vectorCount = 0;

  const preparedInt8: Array<{ vector: Int8Array; scale: number }> = [];
  const preparedFloat32: Float32Array[] = [];

  for (let i = 0; i < chunkCount; i++) {
    const chunk = chunks[i]!;
    const hasInt8 = chunk.vectorInt8 != null && chunk.vectorInt8.length > 0;
    const hasFloat32 = chunk.vectorFloat32 != null && chunk.vectorFloat32.length > 0;

    if (!hasInt8 && !hasFloat32) {
      presenceMask[i] = 0;
      continue;
    }

    const vecLen = hasInt8 ? chunk.vectorInt8!.length : chunk.vectorFloat32!.length;
    if (dims === 0) {
      dims = vecLen;
    } else if (dims !== vecLen) {
      throw new SnapshotError(
        `Inconsistent vector dimensions in snapshot: expected ${dims}, got ${vecLen}`
      );
    }

    if (dims > 0xffff) {
      throw new SnapshotError(`Embedding dimensions ${dims} exceed uint16 maximum (65535)`);
    }

    presenceMask[i] = 1;
    vectorCount++;

    if (quantByte === QUANT_INT8) {
      if (hasInt8) {
        preparedInt8.push({
          vector: chunk.vectorInt8!,
          scale: chunk.vectorScale ?? 1,
        });
      } else {
        preparedInt8.push(quantizeInt8(chunk.vectorFloat32!));
      }
    } else {
      if (hasFloat32) {
        preparedFloat32.push(chunk.vectorFloat32!);
      } else {
        preparedFloat32.push(dequantizeInt8(chunk.vectorInt8!, chunk.vectorScale ?? 1));
      }
    }
  }

  const metaArray: SerializedChunkMeta[] = chunks.map((c) => ({
    id: c.id,
    namespace: c.namespace,
    text: c.text,
    metadata: c.metadata,
    bm25Tokens: c.bm25Tokens,
  }));

  const metaBytes = textEncoder.encode(JSON.stringify(metaArray));

  const vectorBytesLen =
    quantByte === QUANT_INT8 ? vectorCount * dims : vectorCount * dims * 4;
  const scalesBytesLen = quantByte === QUANT_INT8 ? vectorCount * 4 : 0;
  const payloadLen =
    chunkCount + vectorBytesLen + scalesBytesLen + 4 + metaBytes.length;

  const output = new Uint8Array(SNAPSHOT_HEADER_BYTES + payloadLen);
  const view = new DataView(output.buffer, output.byteOffset, output.byteLength);

  // Write Payload starting at SNAPSHOT_HEADER_BYTES
  let offset = SNAPSHOT_HEADER_BYTES;

  // 1. presenceMask
  output.set(presenceMask, offset);
  offset += chunkCount;

  // 2. vectorMatrix
  if (quantByte === QUANT_INT8) {
    for (const item of preparedInt8) {
      for (let d = 0; d < dims; d++) {
        output[offset++] = item.vector[d]! & 0xff;
      }
    }
    // 3. scales (Float32 LE)
    for (const item of preparedInt8) {
      view.setFloat32(offset, item.scale, true);
      offset += 4;
    }
  } else {
    for (const vec of preparedFloat32) {
      for (let d = 0; d < dims; d++) {
        view.setFloat32(offset, vec[d]!, true);
        offset += 4;
      }
    }
  }

  // 4. metadataByteLength + metadataJson
  view.setUint32(offset, metaBytes.length, true);
  offset += 4;
  output.set(metaBytes, offset);

  // Compute SHA-256 over payload
  const payloadSlice = output.subarray(SNAPSHOT_HEADER_BYTES);
  const digest = sha256(payloadSlice);

  // Write Header
  output[0] = 0x4f; // 'O'
  output[1] = 0x52; // 'R'
  output[2] = 0x41; // 'A'
  output[3] = 0x47; // 'G'
  output[4] = SNAPSHOT_VERSION;
  output[5] = quantByte;
  view.setUint16(6, dims, true);
  view.setUint32(8, chunkCount, true);
  output.set(digest, 12);

  return output;
}

/**
 * Decodes and verifies a `.rag` v1 binary snapshot.
 * Rejects invalid magic bytes, unsupported versions, corrupted/tampered payloads (SHA-256 mismatch),
 * or truncated buffers.
 */
export function decodeSnapshot(data: Uint8Array): DecodedSnapshot {
  if (data.byteLength < SNAPSHOT_HEADER_BYTES) {
    throw new SnapshotError('Snapshot truncated: smaller than 44-byte header');
  }

  const magic = String.fromCharCode(data[0]!, data[1]!, data[2]!, data[3]!);
  if (magic !== SNAPSHOT_MAGIC) {
    throw new SnapshotError(`Invalid snapshot magic bytes: expected "ORAG", got "${magic}"`);
  }

  const version = data[4]!;
  if (version !== SNAPSHOT_VERSION) {
    throw new SnapshotError(`Unsupported snapshot version: ${version}`);
  }

  const quantByte = data[5]!;
  if (quantByte !== QUANT_FLOAT32 && quantByte !== QUANT_INT8) {
    throw new SnapshotError(`Invalid quantization mode byte: ${quantByte}`);
  }
  const quantization: QuantizationMode = quantByte === QUANT_INT8 ? 'int8' : 'float32';

  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const dims = view.getUint16(6, true);
  const chunkCount = view.getUint32(8, true);
  const expectedChecksum = data.subarray(12, 44);
  const payload = data.subarray(SNAPSHOT_HEADER_BYTES);

  // Verify SHA-256 integrity checksum over payload
  const actualChecksum = sha256(payload);
  if (!timingSafeEqual(expectedChecksum, actualChecksum)) {
    throw new SnapshotError('Snapshot integrity check failed: SHA-256 checksum mismatch');
  }

  let offset = SNAPSHOT_HEADER_BYTES;
  if (offset + chunkCount > data.byteLength) {
    throw new SnapshotError('Snapshot truncated while reading vector presence mask');
  }

  const presenceMask = data.subarray(offset, offset + chunkCount);
  offset += chunkCount;

  let vectorCount = 0;
  for (let i = 0; i < chunkCount; i++) {
    const flag = presenceMask[i]!;
    if (flag !== 0 && flag !== 1) {
      throw new SnapshotError(`Invalid presence mask value ${flag} at chunk ${i}`);
    }
    vectorCount += flag;
  }

  const vectorBytesLen =
    quantByte === QUANT_INT8 ? vectorCount * dims : vectorCount * dims * 4;
  const scalesBytesLen = quantByte === QUANT_INT8 ? vectorCount * 4 : 0;

  if (offset + vectorBytesLen + scalesBytesLen + 4 > data.byteLength) {
    throw new SnapshotError('Snapshot truncated while reading vector matrix');
  }

  const int8Vectors: Int8Array[] = [];
  const int8Scales: number[] = [];
  const float32Vectors: Float32Array[] = [];

  if (quantByte === QUANT_INT8) {
    for (let v = 0; v < vectorCount; v++) {
      const vec = new Int8Array(dims);
      for (let d = 0; d < dims; d++) {
        const raw = data[offset++]!;
        vec[d] = raw > 127 ? raw - 256 : raw;
      }
      int8Vectors.push(vec);
    }
    for (let v = 0; v < vectorCount; v++) {
      int8Scales.push(view.getFloat32(offset, true));
      offset += 4;
    }
  } else {
    for (let v = 0; v < vectorCount; v++) {
      const vec = new Float32Array(dims);
      for (let d = 0; d < dims; d++) {
        vec[d] = view.getFloat32(offset, true);
        offset += 4;
      }
      float32Vectors.push(vec);
    }
  }

  const metaByteLength = view.getUint32(offset, true);
  offset += 4;

  if (offset + metaByteLength !== data.byteLength) {
    throw new SnapshotError(
      `Snapshot length mismatch: metadata claims ${metaByteLength} bytes, remaining ${data.byteLength - offset}`
    );
  }

  let metaArray: SerializedChunkMeta[];
  try {
    const jsonStr = textDecoder.decode(data.subarray(offset, offset + metaByteLength));
    const parsed: unknown = JSON.parse(jsonStr);
    if (!Array.isArray(parsed) || parsed.length !== chunkCount) {
      throw new SnapshotError('Snapshot metadata array length does not match header chunk count');
    }
    metaArray = parsed as SerializedChunkMeta[];
  } catch (err) {
    if (err instanceof SnapshotError) throw err;
    throw new SnapshotError(`Failed to parse snapshot metadata JSON: ${String(err)}`);
  }

  const chunks: StoredChunk[] = [];
  let vecIdx = 0;
  for (let i = 0; i < chunkCount; i++) {
    const meta = metaArray[i]!;
    const hasVec = presenceMask[i] === 1;
    const chunk: StoredChunk = {
      id: String(meta.id),
      namespace: String(meta.namespace ?? 'default'),
      text: String(meta.text),
      metadata: meta.metadata && typeof meta.metadata === 'object' ? meta.metadata : {},
      bm25Tokens: Array.isArray(meta.bm25Tokens) ? meta.bm25Tokens.map(String) : [],
    };
    if (hasVec) {
      if (quantByte === QUANT_INT8) {
        chunk.vectorInt8 = int8Vectors[vecIdx]!;
        chunk.vectorScale = int8Scales[vecIdx]!;
      } else {
        chunk.vectorFloat32 = float32Vectors[vecIdx]!;
      }
      vecIdx++;
    }
    chunks.push(chunk);
  }

  return {
    version,
    quantization,
    dims,
    chunks,
  };
}
