import { defineConfig, type Plugin } from "vite";

// NOTE: The cross-origin isolation lets ONNX Runtime use several threads
// (SharedArrayBuffer); without it, it runs on one, slower, but it still runs.
// "credentialless" (rather than "require-corp") still lets the cards show
// images from other sites, which send no Cross-Origin-Resource-Policy.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

// NOTE: A second wall behind the sanitizer of the cards: the built page runs
// only its own scripts, and talks to no other site (the images of the cards
// excepted). Only in the build: the development server needs its websocket.
const CSP = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "worker-src 'self' blob:",
  "connect-src 'self' data: blob:",
  "img-src 'self' https: http: data: blob:",
  "media-src 'self' blob: mediastream:",
  "style-src 'self' 'unsafe-inline'",
  "font-src 'self' data:",
  "object-src 'none'",
  "frame-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
].join("; ");

const contentSecurityPolicy: Plugin = {
  name: "content-security-policy",
  apply: "build",
  transformIndexHtml: (html) => html.replace('<meta charset="UTF-8" />', `<meta charset="UTF-8" />\n    <meta http-equiv="Content-Security-Policy" content="${CSP}" />`),
};

export default defineConfig({
  base: "./",
  plugins: [contentSecurityPolicy],
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: "es" },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  build: { target: "es2022", chunkSizeWarningLimit: 2000 },
  test: { testTimeout: 120000 },
} as any);
