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

/** Minimal Worker-like port interface compatible with Web Worker and MessagePort. */
export interface WorkerPortLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (event: MessageEvent) => void): void;
  removeEventListener(type: 'message', listener: (event: MessageEvent) => void): void;
  terminate?: () => void;
}

type WorkerMethod =
  | 'addDocuments'
  | 'addChunks'
  | 'search'
  | 'buildChatContext'
  | 'exportSnapshot'
  | 'importSnapshot'
  | 'clearCache'
  | 'deleteNamespace'
  | 'count'
  | 'destroy';

interface WorkerRequest {
  __orag: 1;
  id: number;
  method: WorkerMethod;
  args: unknown[];
}

interface WorkerResponse {
  __orag: 1;
  id: number;
  ok: boolean;
  result?: unknown;
  error?: string;
}

function isRagInstance(
  value: OfflineRagOptions | OfflineRagInstance
): value is OfflineRagInstance {
  return 'search' in value && typeof value.search === 'function';
}

/**
 * Host side (runs inside a Web Worker): binds an OfflineRagInstance to a worker global scope or MessagePort.
 */
export function attachRagWorkerHost(
  port: WorkerPortLike,
  optionsOrInstance: OfflineRagOptions | OfflineRagInstance = {}
): () => void {
  const rag: OfflineRagInstance = isRagInstance(optionsOrInstance)
    ? optionsOrInstance
    : createOfflineRag(optionsOrInstance);

  const onMessage = async (event: MessageEvent): Promise<void> => {
    const req = event.data as WorkerRequest | undefined;
    if (!req || req.__orag !== 1 || typeof req.id !== 'number') return;

    try {
      let result: unknown;
      switch (req.method) {
        case 'addDocuments':
          result = await rag.addDocuments(req.args[0] as DocumentInput[]);
          break;
        case 'addChunks':
          result = await rag.addChunks(req.args[0] as Omit<StoredChunk, 'bm25Tokens'>[]);
          break;
        case 'search':
          result = await rag.search(req.args[0] as string, req.args[1] as SearchOptions | undefined);
          break;
        case 'buildChatContext':
          result = await rag.buildChatContext(
            req.args[0] as string,
            req.args[1] as SearchOptions | undefined,
            req.args[2] as ChatContextOptions | undefined
          );
          break;
        case 'exportSnapshot':
          result = await rag.exportSnapshot(req.args[0] as SnapshotExportOptions | undefined);
          break;
        case 'importSnapshot':
          result = await rag.importSnapshot(
            req.args[0] as Uint8Array,
            req.args[1] as SnapshotImportOptions | undefined
          );
          break;
        case 'clearCache':
          rag.clearCache();
          result = undefined;
          break;
        case 'deleteNamespace':
          result = await rag.deleteNamespace(req.args[0] as string);
          break;
        case 'count':
          result = await rag.count(req.args[0] as string | undefined);
          break;
        case 'destroy':
          await rag.destroy(req.args[0] as DestroyOptions | undefined);
          result = undefined;
          break;
        default:
          throw new Error(`Unknown worker method: ${String(req.method)}`);
      }

      const response: WorkerResponse = { __orag: 1, id: req.id, ok: true, result };
      if (result instanceof Uint8Array && result.byteOffset === 0 && result.byteLength === result.buffer.byteLength) {
        port.postMessage(response, [result.buffer]);
      } else {
        port.postMessage(response);
      }
    } catch (err) {
      const response: WorkerResponse = {
        __orag: 1,
        id: req.id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      };
      port.postMessage(response);
    }
  };

  port.addEventListener('message', onMessage as (event: MessageEvent) => void);
  return () => {
    port.removeEventListener('message', onMessage as (event: MessageEvent) => void);
  };
}

export interface RagWorkerClient {
  addDocuments(docs: DocumentInput[]): Promise<string[]>;
  addChunks(chunks: Omit<StoredChunk, 'bm25Tokens'>[]): Promise<void>;
  search(query: string, options?: SearchOptions): Promise<SearchResult[]>;
  buildChatContext(
    query: string,
    searchOptions?: SearchOptions,
    contextOptions?: ChatContextOptions
  ): Promise<ChatContextResult>;
  exportSnapshot(options?: SnapshotExportOptions): Promise<Uint8Array>;
  importSnapshot(data: Uint8Array, options?: SnapshotImportOptions): Promise<number>;
  clearCache(): Promise<void>;
  deleteNamespace(namespace: string): Promise<number>;
  count(namespace?: string): Promise<number>;
  destroy(options?: DestroyOptions): Promise<void>;
  terminate(): void;
}

/**
 * Client side (runs on the main UI thread): creates a non-blocking RPC proxy to a Web Worker
 * hosting `attachRagWorkerHost`.
 */
export function createRagWorker(worker: WorkerPortLike): RagWorkerClient {
  let nextId = 1;
  const pending = new Map<
    number,
    { resolve: (value: unknown) => void; reject: (err: Error) => void }
  >();

  const onMessage = (event: MessageEvent): void => {
    const res = event.data as WorkerResponse | undefined;
    if (!res || res.__orag !== 1 || typeof res.id !== 'number') return;
    const entry = pending.get(res.id);
    if (!entry) return;
    pending.delete(res.id);
    if (res.ok) {
      entry.resolve(res.result);
    } else {
      entry.reject(new Error(res.error ?? 'Worker RPC error'));
    }
  };

  worker.addEventListener('message', onMessage);

  function call<T>(method: WorkerMethod, args: unknown[], transfer?: Transferable[]): Promise<T> {
    const id = nextId++;
    const req: WorkerRequest = { __orag: 1, id, method, args };
    return new Promise<T>((resolve, reject) => {
      pending.set(id, {
        resolve: resolve as (value: unknown) => void,
        reject,
      });
      if (transfer && transfer.length > 0) {
        worker.postMessage(req, transfer);
      } else {
        worker.postMessage(req);
      }
    });
  }

  return {
    addDocuments: (docs) => call<string[]>('addDocuments', [docs]),
    addChunks: (chunks) => call<void>('addChunks', [chunks]),
    search: (query, options) => call<SearchResult[]>('search', [query, options]),
    buildChatContext: (query, searchOptions, contextOptions) =>
      call<ChatContextResult>('buildChatContext', [query, searchOptions, contextOptions]),
    exportSnapshot: (options) => call<Uint8Array>('exportSnapshot', [options]),
    importSnapshot: (data, options) => {
      // Copy buffer before transferring so caller retains ownership of original Uint8Array
      const copy = new Uint8Array(data);
      return call<number>('importSnapshot', [copy, options], [copy.buffer]);
    },
    clearCache: () => call<void>('clearCache', []),
    deleteNamespace: (namespace) => call<number>('deleteNamespace', [namespace]),
    count: (namespace) => call<number>('count', [namespace]),
    destroy: async (options) => {
      await call<void>('destroy', [options]);
    },
    terminate: () => {
      worker.removeEventListener('message', onMessage);
      for (const entry of pending.values()) {
        entry.reject(new Error('Worker terminated'));
      }
      pending.clear();
      worker.terminate?.();
    },
  };
}
