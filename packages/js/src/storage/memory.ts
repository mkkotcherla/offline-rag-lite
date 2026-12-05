import type { ColdChunkRecord, DestroyOptions, StorageAdapter, StoredChunk } from '../types.js';

/**
 * In-memory StorageAdapter with deterministic Int8Array / Float32Array buffer zeroing on destroy().
 */
export class MemoryStorage implements StorageAdapter {
  private readonly store = new Map<string, StoredChunk>();
  private readonly coldStore = new Map<string, ColdChunkRecord>();

  async upsert(chunks: StoredChunk[]): Promise<void> {
    for (const chunk of chunks) {
      const key = this.keyFor(chunk.namespace, chunk.id);
      this.store.set(key, chunk);
      this.coldStore.set(key, {
        id: chunk.id,
        namespace: chunk.namespace,
        text: chunk.text,
        metadata: chunk.metadata,
      });
    }
  }

  async putColdBatch(records: ColdChunkRecord[]): Promise<void> {
    for (const r of records) {
      this.coldStore.set(this.keyFor(r.namespace, r.id), r);
    }
  }

  async getColdByKeys(
    keys: Array<{ namespace: string; id: string }>
  ): Promise<Map<string, ColdChunkRecord>> {
    const out = new Map<string, ColdChunkRecord>();
    for (const k of keys) {
      const composite = this.keyFor(k.namespace, k.id);
      const rec = this.coldStore.get(composite);
      if (rec) {
        out.set(composite, rec);
      } else {
        const full = this.store.get(composite);
        if (full) {
          out.set(composite, {
            id: full.id,
            namespace: full.namespace,
            text: full.text,
            metadata: full.metadata,
          });
        }
      }
    }
    return out;
  }

  async getAll(namespace?: string): Promise<StoredChunk[]> {
    const out: StoredChunk[] = [];
    for (const chunk of this.store.values()) {
      if (namespace === undefined || chunk.namespace === namespace) {
        out.push(chunk);
      }
    }
    return out;
  }

  async deleteNamespace(namespace: string): Promise<number> {
    let deleted = 0;
    for (const [key, chunk] of this.store.entries()) {
      if (chunk.namespace === namespace) {
        this.zeroChunkVectors(chunk);
        this.store.delete(key);
        deleted++;
      }
    }
    let coldDeleted = 0;
    for (const [key, rec] of this.coldStore.entries()) {
      if (rec.namespace === namespace) {
        this.coldStore.delete(key);
        coldDeleted++;
      }
    }
    return Math.max(deleted, coldDeleted);
  }

  async clear(): Promise<void> {
    for (const chunk of this.store.values()) {
      this.zeroChunkVectors(chunk);
    }
    this.store.clear();
    this.coldStore.clear();
  }

  async count(namespace?: string): Promise<number> {
    const source = this.coldStore.size >= this.store.size ? this.coldStore : this.store;
    if (namespace === undefined) return source.size;
    let total = 0;
    for (const item of source.values()) {
      if (item.namespace === namespace) total++;
    }
    return total;
  }

  async destroy(_options?: DestroyOptions): Promise<void> {
    await this.clear();
  }

  private keyFor(namespace: string, id: string): string {
    return `${namespace}\u0000${id}`;
  }

  private zeroChunkVectors(chunk: StoredChunk): void {
    if (chunk.vectorInt8) {
      chunk.vectorInt8.fill(0);
    }
    if (chunk.vectorFloat32) {
      chunk.vectorFloat32.fill(0);
    }
  }
}
