import { defineConfig } from 'vite'
import wasm            from 'vite-plugin-wasm'
import topLevelAwait   from 'vite-plugin-top-level-await'

export default defineConfig({
  plugins: [
    // Handle .wasm files — lets us `import` the wasm-pack output directly
    wasm(),
    // Allow `await` at the module top level (needed for `await init()`)
    topLevelAwait(),
  ],
  server: {
    // Allow Vite to serve files from the parent directory (for web/pkg/)
    fs: { allow: ['..'] },
    // WebGPU requires either localhost or HTTPS
    host: 'localhost',
    port: 5173,
  },
  // Vite build output — not needed for dev, but useful if you want to deploy
  build: {
    target: 'esnext',
  },
})
