import type { DestroyOptions, StorageAdapter, StoredChunk } from '../types.js';

export class StorageQuotaError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StorageQuotaError';
  }
}

export interface IndexedDBStorageOptions {
  /** IndexedDB database name. Defaults to "offline-rag-lite". */
  dbName?: string;
  /** Object store name. Defaults to "chunks". */
  storeName?: string;
  /** Minimum byte threshold before checking navigator.storage.estimate(). Defaults to 64 KiB. */
  quotaCheckThresholdBytes?: number;
  /** Auto-request navigator.storage.persist() on init. Defaults to true. */
  requestPersistentStorage?: boolean;
}

interface IDBChunkRecord {
  key: string;
  id: string;
  namespace: string;
  text: string;
  metadata: Record<string, unknown>;
  bm25Tokens: string[];
  vectorInt8: Int8Array | null;
  vectorScale: number;
  vectorFloat32: Float32Array | null;
}

/**
 * Browser / PWA IndexedDB StorageAdapter with mobile storage guards:
 * - Auto-requests `navigator.storage.persist()` when available.
 * - Checks `navigator.storage.estimate()` before large writes to prevent silent mobile eviction.
 * - Deterministic `destroy({ wipeStorage })` that zeroes in-memory references and optionally deletes the DB.
 */
export class IndexedDBStorage implements StorageAdapter {
  private readonly dbName: string;
  private readonly storeName: string;
  private readonly quotaCheckThresholdBytes: number;
  private readonly requestPersistentStorage: boolean;
  private db: IDBDatabase | null = null;
  private persistRequested = false;

  constructor(options: IndexedDBStorageOptions = {}) {
    this.dbName = options.dbName ?? 'offline-rag-lite';
    this.storeName = options.storeName ?? 'chunks';
    this.quotaCheckThresholdBytes = options.quotaCheckThresholdBytes ?? 64 * 1024;
    this.requestPersistentStorage = options.requestPersistentStorage ?? true;
  }

  async init(): Promise<void> {
    await this.openDb();
    await this.maybeRequestPersistence();
  }

  async upsert(chunks: StoredChunk[]): Promise<void> {
    if (chunks.length === 0) return;

    const estimatedBytes = this.estimateChunksBytes(chunks);
    if (estimatedBytes >= this.quotaCheckThresholdBytes) {
      await this.assertSufficientQuota(estimatedBytes);
    }

    const db = await this.openDb();
    await this.maybeRequestPersistence();

    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(this.storeName, 'readwrite');
      const store = tx.objectStore(this.storeName);

      for (const chunk of chunks) {
        const record: IDBChunkRecord = {
          key: `${chunk.namespace}\u0000${chunk.id}`,
          id: chunk.id,
          namespace: chunk.namespace,
          text: chunk.text,
          metadata: chunk.metadata,
          bm25Tokens: chunk.bm25Tokens,
          vectorInt8: chunk.vectorInt8 ? new Int8Array(chunk.vectorInt8) : null,
          vectorScale: chunk.vectorScale ?? 0,
          vectorFloat32: chunk.vectorFloat32 ? new Float32Array(chunk.vectorFloat32) : null,
        };
        store.put(record);
      }

      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB upsert transaction failed'));
      tx.onabort = () => reject(tx.error ?? new Error('IndexedDB upsert transaction aborted'));
    });
  }

  async getAll(namespace?: string): Promise<StoredChunk[]> {
    const db = await this.openDb();
    return new Promise<StoredChunk[]>((resolve, reject) => {
      const tx = db.transaction(this.storeName, 'readonly');
      const store = tx.objectStore(this.storeName);
      const req =
        namespace !== undefined
          ? store.index('by_namespace').getAll(IDBKeyRange.only(namespace))
          : store.getAll();

      req.onsuccess = () => {
        const rows = (req.result as IDBChunkRecord[]) ?? [];
        resolve(
          rows.map((r) => ({
            id: r.id,
            namespace: r.namespace,
            text: r.text,
            metadata: r.metadata,
            bm25Tokens: r.bm25Tokens,
            vectorInt8: r.vectorInt8 ? new Int8Array(r.vectorInt8) : null,
            vectorScale: r.vectorScale,
            vectorFloat32: r.vectorFloat32 ? new Float32Array(r.vectorFloat32) : null,
          }))
        );
      };
      req.onerror = () => reject(req.error ?? new Error('IndexedDB getAll failed'));
    });
  }

  async deleteNamespace(namespace: string): Promise<number> {
    const db = await this.openDb();
    return new Promise<number>((resolve, reject) => {
      const tx = db.transaction(this.storeName, 'readwrite');
      const store = tx.objectStore(this.storeName);
      const index = store.index('by_namespace');
      const req = index.openKeyCursor(IDBKeyRange.only(namespace));
      let deleted = 0;

      req.onsuccess = () => {
        const cursor = req.result;
        if (cursor) {
          store.delete(cursor.primaryKey);
          deleted++;
          cursor.continue();
        }
      };

      tx.oncomplete = () => resolve(deleted);
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB deleteNamespace failed'));
    });
  }

  async clear(): Promise<void> {
    const db = await this.openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(this.storeName, 'readwrite');
      tx.objectStore(this.storeName).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB clear failed'));
    });
  }

  async count(namespace?: string): Promise<number> {
    const db = await this.openDb();
    return new Promise<number>((resolve, reject) => {
      const tx = db.transaction(this.storeName, 'readonly');
      const store = tx.objectStore(this.storeName);
      const req =
        namespace !== undefined
          ? store.index('by_namespace').count(IDBKeyRange.only(namespace))
          : store.count();

      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error('IndexedDB count failed'));
    });
  }

  async destroy(options: DestroyOptions = {}): Promise<void> {
    if (this.db) {
      this.db.close();
      this.db = null;
    }

    if (options.wipeStorage) {
      const idb = globalThis.indexedDB;
      if (idb) {
        await new Promise<void>((resolve, reject) => {
          const req = idb.deleteDatabase(this.dbName);
          req.onsuccess = () => resolve();
          req.onerror = () => reject(req.error ?? new Error('IndexedDB deleteDatabase failed'));
          req.onblocked = () => resolve();
        });
      }
    }
  }

  private async openDb(): Promise<IDBDatabase> {
    if (this.db) return this.db;
    const idb = globalThis.indexedDB;
    if (!idb) {
      throw new Error('IndexedDB is not available in this environment');
    }

    this.db = await new Promise<IDBDatabase>((resolve, reject) => {
      const req = idb.open(this.dbName, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(this.storeName)) {
          const store = db.createObjectStore(this.storeName, { keyPath: 'key' });
          store.createIndex('by_namespace', 'namespace', { unique: false });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
    });

    return this.db;
  }

  private async maybeRequestPersistence(): Promise<void> {
    if (!this.requestPersistentStorage || this.persistRequested) return;
    this.persistRequested = true;
    try {
      const storageManager = globalThis.navigator?.storage;
      if (storageManager && typeof storageManager.persist === 'function') {
        await storageManager.persist();
      }
    } catch {
      // Best-effort on mobile browsers; never fail writes if persist() is denied
    }
  }

  private async assertSufficientQuota(requiredBytes: number): Promise<void> {
    try {
      const storageManager = globalThis.navigator?.storage;
      if (!storageManager || typeof storageManager.estimate !== 'function') {
        return;
      }
      const estimate = await storageManager.estimate();
      if (
        typeof estimate.quota === 'number' &&
        typeof estimate.usage === 'number'
      ) {
        const remaining = estimate.quota - estimate.usage;
        // Require a 1.25x safety margin for IndexedDB B-tree overhead
        const needed = Math.ceil(requiredBytes * 1.25);
        if (remaining < needed) {
          throw new StorageQuotaError(
            `Insufficient browser storage quota: need ~${needed} bytes, only ${remaining} bytes remaining.`
          );
        }
      }
    } catch (err) {
      if (err instanceof StorageQuotaError) throw err;
      // Ignore non-quota errors from estimate() in restricted contexts
    }
  }

  private estimateChunksBytes(chunks: StoredChunk[]): number {
    let total = 0;
    for (const c of chunks) {
      total += c.text.length * 2 + 128;
      if (c.vectorInt8) total += c.vectorInt8.byteLength;
      if (c.vectorFloat32) total += c.vectorFloat32.byteLength;
    }
    return total;
  }
}
