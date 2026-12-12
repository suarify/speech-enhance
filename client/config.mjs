/**
 * Runtime configuration for the browser client.
 *
 * Defaults load the pinned ONNX Runtime build and the checkpoint from CDNs, so
 * the app works from any static host. `scripts/build-static.mjs` rewrites this
 * file in `dist/` to point at bundled copies instead.
 */
export const CONFIG = {
  /** Self-hosted ORT WebGPU bundle; null = pinned jsDelivr build. */
  ortUrl: null,
  /** Self-hosted ORT WASM bundle for browsers without WebGPU. */
  wasmOrtUrl: null,
  /** Self-hosted checkpoint directory; null = default CDN. */
  assetBase: null,
}
