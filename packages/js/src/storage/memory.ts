import type { DestroyOptions, StorageAdapter, StoredChunk } from '../types.js';

/**
 * In-memory StorageAdapter with deterministic Int8Array buffer zeroing on destroy().
 */
export class MemoryStorage implements StorageAdapter {
  private readonly store = new Map<string, StoredChunk>();

  async upsert(chunks: StoredChunk[]): Promise<void> {
    for (const chunk of chunks) {
      this.store.set(this.keyFor(chunk.namespace, chunk.id), chunk);
    }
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
    return deleted;
  }

  async clear(): Promise<void> {
    for (const chunk of this.store.values()) {
      this.zeroChunkVectors(chunk);
    }
    this.store.clear();
  }

  async count(namespace?: string): Promise<number> {
    if (namespace === undefined) return this.store.size;
    let total = 0;
    for (const chunk of this.store.values()) {
      if (chunk.namespace === namespace) total++;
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
