// Copies ONNX Runtime Web and Three.js from node_modules into public/vendor so
// the site has no CDN dependency for them. Runs before dev and build.
import { cpSync, mkdirSync, rmSync } from 'node:fs'

const out = new URL('../public/vendor/', import.meta.url)
rmSync(out, { recursive: true, force: true })

const ort = new URL('../node_modules/onnxruntime-web/dist/', import.meta.url)
mkdirSync(new URL('ort/', out), { recursive: true })
for (const f of [
  'ort.min.js',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
]) cpSync(new URL(f, ort), new URL(`ort/${f}`, out))

mkdirSync(new URL('three/', out), { recursive: true })
cpSync(new URL('../node_modules/three/build/three.min.js', import.meta.url), new URL('three/three.min.js', out))
