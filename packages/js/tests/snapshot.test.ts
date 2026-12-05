import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  FLAG_HAS_BM25,
  FLAG_INT8,
  SNAPSHOT_HEADER_BYTES,
  SNAPSHOT_MAGIC,
  SNAPSHOT_PREFIX_BYTES,
  SNAPSHOT_SECTION_COUNT,
  SNAPSHOT_VERSION,
  SnapshotError,
  SnapshotIntegrityError,
  createOfflineRag,
  decodeSnapshot,
  roundHalfAwayFromZero,
} from '../src/index.js';

const PYTHON_SRC_DIR = fileURLToPath(new URL('../../python/src', import.meta.url));

function testEmbed(texts: string[]): number[][] {
  return texts.map((t) => {
    const v = [0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < t.length; i++) {
      v[i % 8] = v[i % 8]! + ((t.charCodeAt(i) % 19) - 9) * 0.1;
    }
    return v;
  });
}

describe('.rag v2 7-section binary wire protocol & integrity', () => {
  it('encodes 32B header + 96B section directory (6 entries) and round-trips int8, float32, and lexical', async () => {
    const rag = createOfflineRag({ embed: testEmbed, quantization: 'int8' });
    await rag.addDocuments([
      { id: 'doc-1', namespace: 'kb', text: 'Offline mobile RAG snapshot test one.' },
      { id: 'doc-2', namespace: 'kb', text: 'Second chunk with code ERR-503.' },
    ]);

    const snapInt8 = await rag.exportSnapshot();
    expect(snapInt8.byteLength).toBeGreaterThan(SNAPSHOT_PREFIX_BYTES);
    expect(String.fromCharCode(...snapInt8.subarray(0, 4))).toBe(SNAPSHOT_MAGIC);
    expect(snapInt8[4]).toBe(SNAPSHOT_VERSION); // 0x02
    expect(snapInt8[5]).toBe(FLAG_INT8 | FLAG_HAS_BM25);

    const view = new DataView(snapInt8.buffer, snapInt8.byteOffset, snapInt8.byteLength);
    expect(view.getUint16(6, true)).toBe(8); // dims
    expect(view.getUint32(8, true)).toBe(2); // chunkCount
    expect(view.getUint16(12, true)).toBe(SNAPSHOT_SECTION_COUNT); // 6

    // Verify Section 0x03 is 8-byte aligned
    const sec03Offset = view.getUint32(SNAPSHOT_HEADER_BYTES + 2 * 16 + 4, true);
    expect(sec03Offset % 8).toBe(0);

    const decodedInt8 = decodeSnapshot(snapInt8);
    expect(decodedInt8.version).toBe(0x02);
    expect(decodedInt8.dims).toBe(8);
    expect(decodedInt8.quantization).toBe('int8');
    expect(decodedInt8.chunks.length).toBe(2);
    expect(decodedInt8.hotIndex.norms[0]).toBeGreaterThan(0);
    expect(decodedInt8.hotIndex.vocabMap.has('err-503')).toBe(true);

    // Float32 mode
    const snapF32 = await rag.exportSnapshot({ quantization: 'float32' });
    expect(snapF32[5]! & FLAG_INT8).toBe(0);
    const decodedF32 = decodeSnapshot(snapF32);
    expect(decodedF32.quantization).toBe('float32');
    expect(decodedF32.chunks[0]!.vectorFloat32?.length).toBe(8);

    // Lexical-only (no embedder)
    const lexRag = createOfflineRag();
    await lexRag.addDocuments([{ id: 'lex-1', text: 'Pure BM25 lexical index.' }]);
    const lexSnap = await lexRag.exportSnapshot();
    const decodedLex = decodeSnapshot(lexSnap);
    expect(decodedLex.dims).toBe(0);
    expect(decodedLex.chunks.length).toBe(1);
    expect(decodedLex.chunks[0]!.vectorInt8).toBeUndefined();
  });

  it('rejects tampered payloads with SnapshotIntegrityError, plus oversized, overlapping, and malformed snapshots', async () => {
    const rag = createOfflineRag({ embed: testEmbed });
    await rag.addDocuments([{ id: 'd1', text: 'Integrity verification test payload.' }]);
    const snap = await rag.exportSnapshot();

    // 1. Oversized snapshot rejection before allocation
    expect(() => decodeSnapshot(snap, { maxSnapshotBytes: snap.byteLength - 1 })).toThrow(
      SnapshotError
    );
    await expect(
      rag.importSnapshot(snap, { maxSnapshotBytes: snap.byteLength - 1 })
    ).rejects.toThrow(/maxSnapshotBytes/i);

    // 2. Flip 1 bit in Section 0x06 -> SnapshotIntegrityError via SHA-256
    const tampered = new Uint8Array(snap);
    tampered[tampered.byteLength - 5]! ^= 0x01;
    expect(() => decodeSnapshot(tampered)).toThrow(SnapshotIntegrityError);
    await expect(rag.importSnapshot(tampered, { replace: true })).rejects.toThrow(
      SnapshotIntegrityError
    );

    // 3. Overlapping section directory entries
    const overlapping = new Uint8Array(snap);
    const ovView = new DataView(overlapping.buffer);
    // Force section 0x03 offset to overlap section 0x02
    ovView.setUint32(SNAPSHOT_HEADER_BYTES + 2 * 16 + 4, 160, true);
    expect(() => decodeSnapshot(overlapping)).toThrow(/Overlapping/i);

    // 4. Corrupt magic bytes & unsupported version & truncated buffer
    const badMagic = new Uint8Array(snap);
    badMagic[0] = 0x58;
    expect(() => decodeSnapshot(badMagic)).toThrow(SnapshotError);

    const badVer = new Uint8Array(snap);
    badVer[4] = 0x01;
    expect(() => decodeSnapshot(badVer)).toThrow(/version/i);

    expect(() => decodeSnapshot(snap.subarray(0, 64))).toThrow(SnapshotError);
  });

  it('verifies roundHalfAwayFromZero parity and byte-for-byte identical Python <-> TypeScript .rag snapshots', async () => {
    expect(roundHalfAwayFromZero(0.5)).toBe(1);
    expect(roundHalfAwayFromZero(-0.5)).toBe(-1);
    expect(roundHalfAwayFromZero(2.5)).toBe(3);
    expect(roundHalfAwayFromZero(-2.5)).toBe(-3);

    const dir = mkdtempSync(join(tmpdir(), 'orag-v2-parity-'));
    try {
      const pyFile = join(dir, 'from_python.rag');
      const jsFile = join(dir, 'from_js.rag');

      const docs = [
        {
          id: 'doc-alpha',
          namespace: 'mobile',
          text: 'Python prebuilt offline manual for error code ERR-777.',
          metadata: { lang: 'shared', priority: 1 },
        },
        {
          id: 'doc-beta',
          namespace: 'mobile',
          text: 'Battery optimization tips for PWA IndexedDB storage.',
          metadata: { lang: 'shared', priority: 2 },
        },
      ];

      // 1. Export in TypeScript
      const jsRag = createOfflineRag({ embed: testEmbed, quantization: 'int8' });
      await jsRag.addDocuments(docs);
      const jsBytes = await jsRag.exportSnapshot();
      writeFileSync(jsFile, jsBytes);

      // 2. Export the EXACT same documents & vectors in Python
      const pyExportScript = `
import json, sys
sys.path.insert(0, ${JSON.stringify(PYTHON_SRC_DIR)})
from offline_rag_lite import OfflineRag

def embed(texts):
    out = []
    for t in texts:
        v = [0.0] * 8
        for i, ch in enumerate(t):
            v[i % 8] += ((ord(ch) % 19) - 9) * 0.1
        out.append(v)
    return out

rag = OfflineRag(embed=embed, quantization="int8")
rag.add_documents(${JSON.stringify(docs)})
snap = rag.export_snapshot()
with open(${JSON.stringify(pyFile)}, "wb") as f:
    f.write(snap)
`;
      execFileSync('python3', ['-c', pyExportScript], { stdio: 'pipe' });
      const pyBytes = new Uint8Array(readFileSync(pyFile));

      // 3. Assert BYTE-FOR-BYTE IDENTICAL .rag v2 binary snapshots!
      expect(jsBytes.byteLength).toBe(pyBytes.byteLength);
      expect(Buffer.compare(jsBytes, pyBytes)).toBe(0);

      // 4. Import Python snapshot into fresh JS engine and compare top-K ranking with Python
      const jsReader = createOfflineRag({ embed: testEmbed });
      expect(await jsReader.importSnapshot(pyBytes, { replace: true })).toBe(2);
      const jsHits = await jsReader.search('ERR-777 manual', { namespace: 'mobile', topK: 2 });

      const pySearchScript = `
import json, sys
sys.path.insert(0, ${JSON.stringify(PYTHON_SRC_DIR)})
from offline_rag_lite import OfflineRag

def embed(texts):
    out = []
    for t in texts:
        v = [0.0] * 8
        for i, ch in enumerate(t):
            v[i % 8] += ((ord(ch) % 19) - 9) * 0.1
        out.append(v)
    return out

rag = OfflineRag(embed=embed)
with open(${JSON.stringify(jsFile)}, "rb") as f:
    count = rag.import_snapshot(f.read(), replace=True)
hits = rag.search("ERR-777 manual", namespace="mobile", top_k=2)
print(json.dumps({"count": count, "ids": [h.id for h in hits], "vec0": hits[0].vector_score}))
`;
      const pyOut = JSON.parse(
        execFileSync('python3', ['-c', pySearchScript], { encoding: 'utf-8' }).trim()
      ) as { count: number; ids: string[]; vec0: number };

      expect(pyOut.count).toBe(2);
      expect(jsHits.map((h) => h.id)).toEqual(pyOut.ids);
      expect(Math.abs(jsHits[0]!.vectorScore - pyOut.vec0)).toBeLessThan(1e-6);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
