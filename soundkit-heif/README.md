# soundkit-heif

Pure-Rust HEIC/HEIF still-image decoding for native Rust and browser applications.
Powered by SoundKit's bounded ISOBMFF/MIAF container parser and `rust_h265` (with
HEVC deblocking and SAO in-loop filters always enabled). Zero C/C++, zero Emscripten,
and MIT licensed.

## Build and test

Requires Rust (`wasm32-unknown-unknown` target), `wasm-bindgen`, and Node.js.

From the SoundKit repository:

```sh
cargo test -p soundkit-heif
npm run build:heif
npm test --workspace @wavey-ai/soundkit-heif
```

`soundkit-heif/dist/` contains:

- `index.mjs`, `heif.js`, and `heif_bg.wasm`: the ES module and pure-Rust WASM decoder.
- `LICENSE` and `provenance.json`.

Serve the whole directory. `heif.js` loads `heif_bg.wasm` from its own directory.
The module runs single-threaded without `SharedArrayBuffer` or COOP/COEP headers.

## Worker API

```js
import { createHeifDecoder, isHeif } from './dist/index.mjs';

const bytes = new Uint8Array(await file.arrayBuffer());
if (isHeif(bytes)) {
  const decoder = await createHeifDecoder();
  try {
    const image = decoder.decode(bytes);
    // image: { width, height, data, bitDepth, icc, hasAlpha, premultiplied, nclx }
  } finally {
    decoder.close();
  }
}
```

`isHeif(bytes)` inspects the `ftyp` box (`heic`/`heix`/etc., or generic `mif1`/`msf1` without an AVIF brand).

`createHeifDecoder(options)` loads the WebAssembly module (accepting optional `wasmBinary` or `locateFile`) and returns `{ decode, close }`.

`decoder.decode(bytes)` decodes the primary HEVC image (single image, tiled `grid`, optional monochrome `auxl` alpha channel, `clap`/`irot`/`imir` transforms, 8-bit or 10/12-bit, ICC and `nclx` metadata) and enforces an 80 megapixel limit.

## License

MIT. See `LICENSE`.

HEVC is subject to patents that third parties hold. The license of this package does not include a license to those patents.
