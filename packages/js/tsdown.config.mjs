import { defineConfig } from 'tsdown';

export default defineConfig({
  entry: {
    index: 'src/index.ts',
    worker: 'src/worker/index.ts',
    react: 'src/frameworks/react.ts',
    vue: 'src/frameworks/vue.ts',
    angular: 'src/frameworks/angular.ts',
  },
  format: ['esm', 'cjs'],
  dts: true,
  clean: true,
  sourcemap: true,
  treeshake: true,
  fixedExtension: true,
  external: ['react', 'vue', '@angular/core'],
});
