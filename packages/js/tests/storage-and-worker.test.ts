import 'fake-indexeddb/auto';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { IndexedDBStorage, StorageQuotaError, createOfflineRag } from '../src/index.js';
import { attachRagWorkerHost, createRagWorker } from '../src/worker/index.js';
import type { WorkerPortLike } from '../src/worker/index.js';

function createMockWorkerPair(): { clientPort: WorkerPortLike; hostPort: WorkerPortLike } {
  const clientListeners = new Set<(event: MessageEvent) => void>();
  const hostListeners = new Set<(event: MessageEvent) => void>();

  const clientPort: WorkerPortLike = {
    postMessage(msg) {
      queueMicrotask(() => {
        for (const l of hostListeners) l({ data: msg } as MessageEvent);
      });
    },
    addEventListener(_type, l) {
      clientListeners.add(l);
    },
    removeEventListener(_type, l) {
      clientListeners.delete(l);
    },
    terminate() {
      clientListeners.clear();
      hostListeners.clear();
    },
  };

  const hostPort: WorkerPortLike = {
    postMessage(msg) {
      queueMicrotask(() => {
        for (const l of clientListeners) l({ data: msg } as MessageEvent);
      });
    },
    addEventListener(_type, l) {
      hostListeners.add(l);
    },
    removeEventListener(_type, l) {
      hostListeners.delete(l);
    },
  };

  return { clientPort, hostPort };
}

describe('IndexedDBStorage', () => {
  const originalNavigator = globalThis.navigator;

  afterEach(() => {
    Object.defineProperty(globalThis, 'navigator', {
      value: originalNavigator,
      configurable: true,
    });
  });

  it('persists chunks, auto-requests storage.persist(), and supports wipeStorage on destroy', async () => {
    const persistMock = vi.fn().mockResolvedValue(true);
    const estimateMock = vi.fn().mockResolvedValue({ quota: 50_000_000, usage: 1000 });
    Object.defineProperty(globalThis, 'navigator', {
      value: { storage: { persist: persistMock, estimate: estimateMock } },
      configurable: true,
    });

    const storage = new IndexedDBStorage({ dbName: `orag-test-${Date.now()}` });
    const rag = createOfflineRag({ storage });

    await rag.addDocuments([
      { id: 'idb-1', namespace: 'chat-1', text: 'Offline message persisted in IndexedDB.' },
      { id: 'idb-2', namespace: 'chat-2', text: 'Other namespace message.' },
    ]);

    expect(persistMock).toHaveBeenCalledTimes(1);
    expect(await rag.count('chat-1')).toBe(1);
    expect(await rag.count('chat-2')).toBe(1);

    const results = await rag.search('IndexedDB', { namespace: 'chat-1' });
    expect(results[0]!.id).toBe('idb-1');

    await rag.deleteNamespace('chat-2');
    expect(await rag.count('chat-2')).toBe(0);

    await rag.destroy({ wipeStorage: true });
  });

  it('throws StorageQuotaError when navigator.storage.estimate() reports insufficient space', async () => {
    const estimateMock = vi.fn().mockResolvedValue({ quota: 1000, usage: 950 });
    Object.defineProperty(globalThis, 'navigator', {
      value: { storage: { persist: vi.fn().mockResolvedValue(false), estimate: estimateMock } },
      configurable: true,
    });

    const storage = new IndexedDBStorage({
      dbName: `orag-quota-${Date.now()}`,
      quotaCheckThresholdBytes: 100,
    });
    const rag = createOfflineRag({ storage });

    await expect(
      rag.addDocuments([{ id: 'big', text: 'A'.repeat(400) }])
    ).rejects.toThrow(StorageQuotaError);

    await rag.destroy({ wipeStorage: true });
  });
});

describe('Web Worker client/host bridge', () => {
  it('executes addDocuments, search, buildChatContext, snapshot round-trip, and destroy over worker port', async () => {
    const { clientPort, hostPort } = createMockWorkerPair();
    const detach = attachRagWorkerHost(hostPort, {});
    const workerClient = createRagWorker(clientPort);

    await workerClient.addDocuments([
      { id: 'w1', namespace: 'notes', text: 'Web Worker keeps mobile scrolling at 60fps.' },
    ]);

    const hits = await workerClient.search('60fps mobile', { namespace: 'notes' });
    expect(hits.length).toBe(1);
    expect(hits[0]!.id).toBe('w1');

    const ctx = await workerClient.buildChatContext('60fps', { namespace: 'notes' });
    expect(ctx.context).toContain('<retrieved_context>');
    expect(ctx.context).toContain('60fps');

    const snap = await workerClient.exportSnapshot();
    expect(snap.byteLength).toBeGreaterThan(44);

    expect(await workerClient.deleteNamespace('notes')).toBe(1);
    expect(await workerClient.count('notes')).toBe(0);

    expect(await workerClient.importSnapshot(snap)).toBe(1);
    expect(await workerClient.count('notes')).toBe(1);

    await workerClient.destroy();
    workerClient.terminate();
    detach();
  });
});
