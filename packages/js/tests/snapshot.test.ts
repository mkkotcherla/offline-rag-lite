import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  SNAPSHOT_HEADER_BYTES,
  SNAPSHOT_MAGIC,
  SNAPSHOT_VERSION,
  SnapshotError,
  createOfflineRag,
  decodeSnapshot,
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

describe('.rag binary snapshot format & integrity', () => {
  it('encodes valid ORAG v1 header and round-trips int8, float32, and lexical-only snapshots', async () => {
    const rag = createOfflineRag({ embed: testEmbed, quantization: 'int8' });
    await rag.addDocuments([
      { id: 'doc-1', namespace: 'kb', text: 'Offline mobile RAG snapshot test one.' },
      { id: 'doc-2', namespace: 'kb', text: 'Second chunk with code ERR-503.' },
    ]);

    const snapInt8 = await rag.exportSnapshot();
    expect(snapInt8.byteLength).toBeGreaterThan(SNAPSHOT_HEADER_BYTES);
    expect(String.fromCharCode(...snapInt8.subarray(0, 4))).toBe(SNAPSHOT_MAGIC);
    expect(snapInt8[4]).toBe(SNAPSHOT_VERSION);
    expect(snapInt8[5]).toBe(1); // int8

    const decodedInt8 = decodeSnapshot(snapInt8);
    expect(decodedInt8.dims).toBe(8);
    expect(decodedInt8.quantization).toBe('int8');
    expect(decodedInt8.chunks.length).toBe(2);

    // Float32 mode
    const snapF32 = await rag.exportSnapshot({ quantization: 'float32' });
    expect(snapF32[5]).toBe(0);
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

  it('rejects tampered payloads (1-bit flip), bad magic, and truncated files', async () => {
    const rag = createOfflineRag({ embed: testEmbed });
    await rag.addDocuments([{ id: 'd1', text: 'Tamper detection test payload.' }]);
    const snap = await rag.exportSnapshot();

    // Flip 1 bit in the payload
    const tampered = new Uint8Array(snap);
    tampered[SNAPSHOT_HEADER_BYTES + 2]! ^= 0x01;
    expect(() => decodeSnapshot(tampered)).toThrow(SnapshotError);
    expect(() => decodeSnapshot(tampered)).toThrow(/SHA-256/i);

    // Corrupt magic bytes
    const badMagic = new Uint8Array(snap);
    badMagic[0] = 0x58; // 'X'
    expect(() => decodeSnapshot(badMagic)).toThrow(SnapshotError);

    // Truncated buffer
    expect(() => decodeSnapshot(snap.subarray(0, 20))).toThrow(SnapshotError);
  });

  it('round-trips .rag binary snapshots seamlessly between Python and TypeScript', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'orag-bridge-'));
    try {
      const pyToJsFile = join(dir, 'from_python.rag');
      const jsToPyFile = join(dir, 'from_js.rag');

      // 1. Build index in Python and export .rag snapshot
      const pyExportScript = `
import sys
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
rag.add_documents([
    {"id": "py-1", "namespace": "mobile", "text": "Python prebuilt offline manual for error code ERR-777.", "metadata": {"lang": "python"}},
    {"id": "py-2", "namespace": "mobile", "text": "Battery optimization tips for PWA IndexedDB storage.", "metadata": {"lang": "python"}},
])
snap = rag.export_snapshot()
with open(${JSON.stringify(pyToJsFile)}, "wb") as f:
    f.write(snap)
`;
      execFileSync('python3', ['-c', pyExportScript], { stdio: 'pipe' });

      // 2. Import Python-built .rag snapshot into TypeScript engine and search
      const pyBytes = new Uint8Array(readFileSync(pyToJsFile));
      const jsRag = createOfflineRag({ embed: testEmbed });
      const importedCount = await jsRag.importSnapshot(pyBytes);
      expect(importedCount).toBe(2);

      const jsResults = await jsRag.search('ERR-777 manual', { namespace: 'mobile', topK: 2 });
      expect(jsResults.length).toBeGreaterThan(0);
      expect(jsResults[0]!.id).toBe('py-1');
      expect(jsResults[0]!.metadata).toMatchObject({ lang: 'python' });
      expect(jsResults[0]!.vectorScore).toBeGreaterThan(0);

      // 3. Add a JS document, export .rag from TypeScript, and import/search in Python
      await jsRag.addDocuments([
        {
          id: 'js-3',
          namespace: 'mobile',
          text: 'TypeScript added offline note for SKU_9001.',
          metadata: { lang: 'ts' },
        },
      ]);
      const jsSnap = await jsRag.exportSnapshot();
      writeFileSync(jsToPyFile, jsSnap);

      const pyImportScript = `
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
with open(${JSON.stringify(jsToPyFile)}, "rb") as f:
    count = rag.import_snapshot(f.read())
res = rag.search("SKU_9001", namespace="mobile", top_k=3)
print(json.dumps({"count": count, "top_id": res[0].id, "lang": res[0].metadata.get("lang")}))
`;
      const stdout = execFileSync('python3', ['-c', pyImportScript], { encoding: 'utf-8' });
      const parsed = JSON.parse(stdout.trim()) as { count: number; top_id: string; lang: string };
      expect(parsed.count).toBe(3);
      expect(parsed.top_id).toBe('js-3');
      expect(parsed.lang).toBe('ts');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
