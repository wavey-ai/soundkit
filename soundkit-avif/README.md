# soundkit-avif

Pure-Rust AVIF still-image encoding and decoding for native Rust and browser workers.
Powered by `rav1e` (pure Rust, zero asm) for 8-, 10-, and 12-bit AV1 encoding,
`rusty_av1d` (pure Rust, zero asm) for 8-, 10-, and 12-bit AV1 decoding, and
SoundKit's own ISOBMFF/MIAF container muxer and parser. Zero C/C++, zero Emscripten,
zero CMake, and MIT licensed.

## Build and test

Requires Rust (`wasm32-unknown-unknown` target), `wasm-bindgen`, and Node.js.
From the SoundKit repository:

```sh
cargo test -p soundkit-avif
npm run build:avif
npm test --workspace @wavey-ai/soundkit-avif
```

Serve the entire `soundkit-avif/dist/` directory. WASM files resolve relative
to their modules; `initEncoder` and `initDecoder` accept `{ locateFile }` or
`{ wasmBinary }`.

## API

```js
import { encode, encodeSRGB, decode } from './dist/index.mjs';

const avif = await encode(rgba8, { quality: 80, speed: 8 });
const image = await decode(avif);
const tagged = await encodeSRGB(rgba10, { quality: 90, speed: 8 });
```

`encode`, `encodeSRGB`, `decode`, `tagAvifSRGB`, and `@wavey-ai/soundkit-avif/target`
(`createAvifEncoder` with `encode`, `encodeForTarget`, and `rgbaToGreyscale`) preserve
the exact drop-in worker API.

## License

MIT. See `LICENSE`.
