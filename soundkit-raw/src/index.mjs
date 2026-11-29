import initWasm, { WasmRawDecoder } from './raw.js';
export { defaultRecipe, normalizeRecipe, develop, linearPreview, fromRGBA, autoTone, hasDaylightReference,
    COLOUR_BANDS, COLOUR_BAND_HUES, WHITE_BALANCES, RAW_WHITE_BALANCES, PROFILES, whiteOf } from './develop.mjs';

async function resolveWasmInput(options = {}) {
    if (options.wasmBinary) return options.wasmBinary;
    const url = options.locateFile
        ? options.locateFile('raw_bg.wasm', new URL('./', import.meta.url).href)
        : new URL('./raw_bg.wasm', import.meta.url);
    const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
    if (isNode && (url instanceof URL ? url.protocol === 'file:' : !/^https?:/.test(String(url)))) {
        const [{ readFile }, { fileURLToPath }] = await Promise.all([
            import('node:fs/promises'),
            import('node:url'),
        ]);
        const path = url instanceof URL ? fileURLToPath(url) : url.startsWith('file:') ? fileURLToPath(url) : url;
        return await readFile(path);
    }
    return url;
}

function asBytes(input) {
    if (input instanceof Uint8Array) return input;
    if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    return new Uint8Array(input);
}

function toError(err, fallback) {
    if (err instanceof Error) return err;
    return new Error(typeof err === 'string' && err ? err : fallback);
}

// Pure-Rust camera RAW decoder (rawler WebAssembly). One decoder per worker.
export async function createRawDecoder(options = {}) {
    await initWasm({ module_or_path: await resolveWasmInput(options) });
    let decoder = new WasmRawDecoder();
    const close = () => {
        if (decoder) {
            decoder.close();
            decoder.free();
            decoder = null;
        }
    };
    const ensure = () => {
        if (!decoder) decoder = new WasmRawDecoder();
        return decoder;
    };
    return {
        open(bytes) {
            const dec = ensure();
            try {
                return JSON.parse(dec.open(asBytes(bytes)));
            } catch (err) {
                throw toError(err, 'This RAW could not be read.');
            }
        },
        thumbnail() {
            if (!decoder) return null;
            return decoder.thumbnail() ?? null;
        },
        decode({ half = false } = {}) {
            if (!decoder) throw new Error('Open a RAW first.');
            let raw;
            try {
                raw = decoder.decode(Boolean(half));
            } catch (err) {
                throw toError(err, 'This RAW could not be decoded.');
            }
            const meta = JSON.parse(raw.metadataJson);
            const green = meta.wb[1] || 1;
            const daylightGreen = meta.daylight?.[1] || 0;
            return {
                width: raw.width,
                height: raw.height,
                data: raw.data,
                scale: 1 / Math.max(1, meta.maximum),
                wb: meta.wb.slice(0, 3).map(value => (value || green) / green),
                daylight: daylightGreen > 0 ? meta.daylight.slice(0, 3).map(value => (value || daylightGreen) / daylightGreen) : null,
                matrix: meta.matrix,
                metadata: meta,
                linear: true,
            };
        },
        close,
    };
}
