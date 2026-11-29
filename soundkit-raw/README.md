# soundkit-raw

Pure-Rust camera RAW decoding and photographic development for native Rust and
browser applications. Powered by vendored `rawler` 0.8.0 compiled directly to
`wasm32-unknown-unknown` — zero C/C++, zero Emscripten, zero LibRaw.

## Build and test

Requires Rust (`wasm32-unknown-unknown` target), `wasm-bindgen`, and Node.js.

From the SoundKit repository:

```sh
npm run build:raw
npm test --workspace @wavey-ai/soundkit-raw
```

`soundkit-raw/dist/` contains `index.mjs`, `raw.js`, `raw_bg.wasm`, `develop.mjs`,
`LICENSE`, `LICENSE.rawler`, `NOTICE`, and `provenance.json`. Serve the whole
directory. The module runs single-threaded without COOP/COEP or `SharedArrayBuffer`.

## Worker API

```js
import { createRawDecoder, linearPreview, develop } from './dist/index.mjs';

const decoder = await createRawDecoder();
try {
  const metadata = decoder.open(new Uint8Array(await file.arrayBuffer()));
  const jpeg = decoder.thumbnail(); // Optional camera preview JPEG.
  const frame = decoder.decode({ half: true });
  const preview = linearPreview(frame, 1400);
  const display = develop(preview, { exposure: .5, temperature: 10 });
} finally {
  decoder.close();
}
```

## Camera coverage and limits

Supports 29 camera RAW formats via pure-Rust `rawler`, including DNG (including
JPEG-XL DNG), CR2/CR3, NEF/NRW, ARW, RAF (Bayer & X-Trans), ORF, RW2, PEF,
SRW, IIQ, and 3FR. Enforces an 80 megapixel limit.

## Licenses

SoundKit wrapper and linear development kernel: MIT (`LICENSE`).
`rawler` 0.8.0: LGPL-2.1 (`LICENSE.rawler`).
