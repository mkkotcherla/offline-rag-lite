import { onBeforeUnmount, ref, shallowRef } from 'vue';
import type { Ref, ShallowRef } from 'vue';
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
} from '../types.js';

export interface UseOfflineRagVueOptions extends OfflineRagOptions {
  /** Whether to call destroy() automatically on component unmount. Defaults to true. */
  destroyOnUnmount?: boolean;
  /** Whether to wipe persistent storage on unmount destroy. Defaults to false. */
  wipeStorageOnUnmount?: boolean;
}

export interface UseOfflineRagVueReturn {
  rag: OfflineRagInstance;
  results: ShallowRef<SearchResult[]>;
  context: ShallowRef<ChatContextResult | null>;
  loading: Ref<boolean>;
  error: ShallowRef<Error | null>;
  addDocuments: (docs: DocumentInput[]) => Promise<string[]>;
  search: (query: string, options?: SearchOptions) => Promise<SearchResult[]>;
  buildChatContext: (
    query: string,
    searchOptions?: SearchOptions,
    contextOptions?: ChatContextOptions
  ) => Promise<ChatContextResult>;
  exportSnapshot: (options?: SnapshotExportOptions) => Promise<Uint8Array>;
  importSnapshot: (data: Uint8Array, options?: SnapshotImportOptions) => Promise<number>;
  deleteNamespace: (namespace: string) => Promise<number>;
  clearCache: () => void;
  destroy: (options?: DestroyOptions) => Promise<void>;
}

/**
 * Vue 3 composable wrapping `createOfflineRag` with reactive state and unmount cleanup.
 */
export function useOfflineRag(options: UseOfflineRagVueOptions = {}): UseOfflineRagVueReturn {
  const { destroyOnUnmount = true, wipeStorageOnUnmount = false, ...ragOptions } = options;

  const rag = createOfflineRag(ragOptions);
  const results = shallowRef<SearchResult[]>([]);
  const context = shallowRef<ChatContextResult | null>(null);
  const loading = ref(false);
  const error = shallowRef<Error | null>(null);

  if (destroyOnUnmount) {
    onBeforeUnmount(() => {
      void rag.destroy({ wipeStorage: wipeStorageOnUnmount });
    });
  }

  async function runAsync<T>(fn: () => Promise<T>): Promise<T> {
    loading.value = true;
    error.value = null;
    try {
      return await fn();
    } catch (err) {
      const normalized = err instanceof Error ? err : new Error(String(err));
      error.value = normalized;
      throw normalized;
    } finally {
      loading.value = false;
    }
  }

  return {
    rag,
    results,
    context,
    loading,
    error,
    addDocuments: (docs) => runAsync(() => rag.addDocuments(docs)),
    search: async (query, searchOptions) => {
      const res = await runAsync(() => rag.search(query, searchOptions));
      results.value = res;
      return res;
    },
    buildChatContext: async (query, searchOptions, contextOptions) => {
      const res = await runAsync(() =>
        rag.buildChatContext(query, searchOptions, contextOptions)
      );
      context.value = res;
      results.value = res.chunks;
      return res;
    },
    exportSnapshot: (exportOptions) => runAsync(() => rag.exportSnapshot(exportOptions)),
    importSnapshot: (data, importOptions) =>
      runAsync(() => rag.importSnapshot(data, importOptions)),
    deleteNamespace: (namespace) => runAsync(() => rag.deleteNamespace(namespace)),
    clearCache: () => rag.clearCache(),
    destroy: (destroyOptions) => runAsync(() => rag.destroy(destroyOptions)),
  };
}
