import { useCallback, useEffect, useRef, useState } from 'react';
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

export interface UseOfflineRagOptions extends OfflineRagOptions {
  /** Whether to call destroy() automatically when the component unmounts. Defaults to true. */
  destroyOnUnmount?: boolean;
  /** Whether to wipe persistent storage on unmount destroy. Defaults to false. */
  wipeStorageOnUnmount?: boolean;
}

export interface UseOfflineRagReturn {
  rag: OfflineRagInstance;
  results: SearchResult[];
  context: ChatContextResult | null;
  loading: boolean;
  error: Error | null;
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
 * React hook wrapping `createOfflineRag` with reactive search/context state
 * and deterministic cleanup on unmount.
 */
export function useOfflineRag(options: UseOfflineRagOptions = {}): UseOfflineRagReturn {
  const { destroyOnUnmount = true, wipeStorageOnUnmount = false, ...ragOptions } = options;

  const ragRef = useRef<OfflineRagInstance | null>(null);
  if (!ragRef.current) {
    ragRef.current = createOfflineRag(ragOptions);
  }
  const rag = ragRef.current;

  const [results, setResults] = useState<SearchResult[]>([]);
  const [context, setContext] = useState<ChatContextResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<Error | null>(null);

  useEffect(() => {
    return () => {
      if (destroyOnUnmount && ragRef.current) {
        void ragRef.current.destroy({ wipeStorage: wipeStorageOnUnmount });
      }
    };
  }, [destroyOnUnmount, wipeStorageOnUnmount]);

  const runAsync = useCallback(async <T,>(fn: () => Promise<T>): Promise<T> => {
    setLoading(true);
    setError(null);
    try {
      return await fn();
    } catch (err) {
      const normalized = err instanceof Error ? err : new Error(String(err));
      setError(normalized);
      throw normalized;
    } finally {
      setLoading(false);
    }
  }, []);

  const addDocuments = useCallback(
    (docs: DocumentInput[]) => runAsync(() => rag.addDocuments(docs)),
    [rag, runAsync]
  );

  const search = useCallback(
    async (query: string, searchOptions?: SearchOptions) => {
      const res = await runAsync(() => rag.search(query, searchOptions));
      setResults(res);
      return res;
    },
    [rag, runAsync]
  );

  const buildChatContext = useCallback(
    async (
      query: string,
      searchOptions?: SearchOptions,
      contextOptions?: ChatContextOptions
    ) => {
      const res = await runAsync(() =>
        rag.buildChatContext(query, searchOptions, contextOptions)
      );
      setContext(res);
      setResults(res.chunks);
      return res;
    },
    [rag, runAsync]
  );

  const exportSnapshot = useCallback(
    (exportOptions?: SnapshotExportOptions) =>
      runAsync(() => rag.exportSnapshot(exportOptions)),
    [rag, runAsync]
  );

  const importSnapshot = useCallback(
    (data: Uint8Array, importOptions?: SnapshotImportOptions) =>
      runAsync(() => rag.importSnapshot(data, importOptions)),
    [rag, runAsync]
  );

  const deleteNamespace = useCallback(
    (namespace: string) => runAsync(() => rag.deleteNamespace(namespace)),
    [rag, runAsync]
  );

  const clearCache = useCallback(() => {
    rag.clearCache();
  }, [rag]);

  const destroy = useCallback(
    (destroyOptions?: DestroyOptions) => runAsync(() => rag.destroy(destroyOptions)),
    [rag, runAsync]
  );

  return {
    rag,
    results,
    context,
    loading,
    error,
    addDocuments,
    search,
    buildChatContext,
    exportSnapshot,
    importSnapshot,
    deleteNamespace,
    clearCache,
    destroy,
  };
}
