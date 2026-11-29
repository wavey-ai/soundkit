import initWasm, { encodeAvifU8, encodeAvifU16 } from './codec/enc/avif_enc.js';
import { tagAvifSRGB } from './srgb.mjs';

let ready;

async function resolveWasmInput(options = {}) {
    if (options.wasmBinary) return options.wasmBinary;
    const url = options.locateFile
        ? options.locateFile('avif_enc.wasm', new URL('./codec/enc/', import.meta.url).href)
        : new URL('./codec/enc/avif_enc.wasm', import.meta.url);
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

export function init(options = {}) {
    ready = (async () => {
        const input = await resolveWasmInput(options);
        return await initWasm({ module_or_path: input });
    })().catch(error => {
        ready = null;
        throw error;
    });
    return ready;
}

export default async function encode(pixels, options = {}) {
    const { width, height, data } = pixels;
    const bitDepth = options.bitDepth ?? 8;
    if (![8, 10, 12].includes(bitDepth)) throw new Error('AVIF bit depth must be 8, 10 or 12.');
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 || width * height > 80000000) {
        throw new Error('AVIF dimensions must be positive integers within the 80 megapixel limit.');
    }
    const validType = bitDepth === 8 ? data instanceof Uint8Array || data instanceof Uint8ClampedArray : data instanceof Uint16Array;
    if (!validType || data.length !== width * height * 4) {
        throw new Error('AVIF requires a complete RGBA buffer matching its dimensions and bit depth.');
    }
    const samples = (data.byteOffset || data.byteLength !== data.buffer.byteLength)
        ? (bitDepth === 8 ? new Uint8Array(data) : new Uint16Array(data))
        : (bitDepth === 8 && data instanceof Uint8ClampedArray ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : data);

    await (ready || init());

    const quality = options.quality ?? 75;
    const qualityAlpha = options.qualityAlpha ?? -1;
    const speed = options.speed ?? 6;
    const subsample = options.subsample ?? 1;
    const lossless = Boolean(options.lossless);
    const primaries = options.primaries ?? 2;
    const transfer = options.transfer ?? 2;
    const matrix = options.matrix ?? 6;

    try {
        const out = bitDepth === 8
            ? encodeAvifU8(samples, width, height, 8, subsample, quality, qualityAlpha, speed, lossless, primaries, transfer, matrix)
            : encodeAvifU16(samples, width, height, bitDepth, subsample, quality, qualityAlpha, speed, lossless, primaries, transfer, matrix);
        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
    } catch (err) {
        if (err instanceof Error) throw err;
        throw new Error(typeof err === 'string' && err ? err : 'AVIF encode failed.');
    }
}

export async function encodeSRGB(pixels, options = {}) {
    if ((options.bitDepth ?? 10) !== 10 || (options.subsample ?? 3) !== 3 || options.lossless) {
        throw new Error('Tagged sRGB AVIF requires 10-bit 4:4:4 lossy encoding.');
    }
    const bytes = await encode(pixels, { ...options, bitDepth: 10, subsample: 3 });
    return tagAvifSRGB(new Uint8Array(bytes));
}
