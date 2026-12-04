import { ɵɵdefineInjectable } from '@angular/core';
import { createOfflineRag } from '../engine.js';
import type {
  ChatContextOptions,
  ChatContextResult,
  DestroyOptions,
  DocumentInput,
  OfflineRagInstance,
  OfflineRagOptions,
  SearchOptions,
  SearchResult,
  SnapshotExportOptions,
  SnapshotImportOptions,
  StoredChunk,
} from '../types.js';

/**
 * Angular injectable service wrapping `createOfflineRag` (Ivy root-provided, zero decorators required).
 */
export class OfflineRagService {
  private instance: OfflineRagInstance;

  constructor(options: OfflineRagOptions = {}) {
    this.instance = createOfflineRag(options);
  }

  /** Re-configure the underlying OfflineRag instance (destroying any previous instance). */
  async configure(options: OfflineRagOptions): Promise<void> {
    await this.instance.destroy();
    this.instance = createOfflineRag(options);
  }

  addDocuments(docs: DocumentInput[]): Promise<string[]> {
    return this.instance.addDocuments(docs);
  }

  addChunks(chunks: Omit<StoredChunk, 'bm25Tokens'>[]): Promise<void> {
    return this.instance.addChunks(chunks);
  }

  search(query: string, options?: SearchOptions): Promise<SearchResult[]> {
    return this.instance.search(query, options);
  }

  buildChatContext(
    query: string,
    searchOptions?: SearchOptions,
    contextOptions?: ChatContextOptions
  ): Promise<ChatContextResult> {
    return this.instance.buildChatContext(query, searchOptions, contextOptions);
  }

  exportSnapshot(options?: SnapshotExportOptions): Promise<Uint8Array> {
    return this.instance.exportSnapshot(options);
  }

  importSnapshot(data: Uint8Array, options?: SnapshotImportOptions): Promise<number> {
    return this.instance.importSnapshot(data, options);
  }

  clearCache(): void {
    this.instance.clearCache();
  }

  deleteNamespace(namespace: string): Promise<number> {
    return this.instance.deleteNamespace(namespace);
  }

  count(namespace?: string): Promise<number> {
    return this.instance.count(namespace);
  }

  destroy(options?: DestroyOptions): Promise<void> {
    return this.instance.destroy(options);
  }

  ngOnDestroy(): void {
    void this.instance.destroy();
  }

  static ɵfac = (): OfflineRagService => new OfflineRagService();
  static ɵprov = ɵɵdefineInjectable({
    token: OfflineRagService,
    factory: OfflineRagService.ɵfac,
    providedIn: 'root',
  });
}
