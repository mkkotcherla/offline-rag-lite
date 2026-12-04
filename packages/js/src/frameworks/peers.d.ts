// Minimal ambient declarations for optional peer dependencies so local typecheck/build
// succeeds without installing React, Vue, or Angular.
declare module 'react' {
  export function useState<T>(initial: T | (() => T)): [T, (value: T | ((prev: T) => T)) => void];
  export function useRef<T>(initial: T): { current: T };
  export function useEffect(effect: () => void | (() => void), deps?: readonly unknown[]): void;
  export function useCallback<T extends (...args: never[]) => unknown>(
    callback: T,
    deps: readonly unknown[]
  ): T;
}

declare module 'vue' {
  export interface Ref<T = unknown> {
    value: T;
  }
  export interface ShallowRef<T = unknown> {
    value: T;
  }
  export function ref<T>(value: T): Ref<T>;
  export function shallowRef<T>(value: T): ShallowRef<T>;
  export function onBeforeUnmount(hook: () => void): void;
}

declare module '@angular/core' {
  export function ɵɵdefineInjectable<T>(opts: {
    token: unknown;
    factory: () => T;
    providedIn?: 'root' | 'platform' | 'any' | null;
  }): unknown;
}
