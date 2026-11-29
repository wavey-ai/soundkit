import initWasm, { decodeAvif as wasmDecodeAvif } from './codec/dec/avif_dec.js';

let ready;

async function resolveWasmInput(options = {}) {
    if (options.wasmBinary) return options.wasmBinary;
    const url = options.locateFile
        ? options.locateFile('avif_dec.wasm', new URL('./codec/dec/', import.meta.url).href)
        : new URL('./codec/dec/avif_dec.wasm', import.meta.url);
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

export default async function decode(buffer, options = {}) {
    const bitDepth = options.bitDepth ?? 8;
    if (![8, 10, 12].includes(bitDepth)) throw new Error('AVIF bit depth must be 8, 10 or 12.');
    await (ready || init());
    const input = buffer instanceof Uint8Array
        ? buffer
        : ArrayBuffer.isView(buffer)
            ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
            : new Uint8Array(buffer);
    let result;
    try {
        result = wasmDecodeAvif(input, bitDepth);
    } catch (err) {
        if (err instanceof Error) throw err;
        throw new Error(typeof err === 'string' && err ? err : 'AVIF decode failed.');
    }
    if (bitDepth === 8 && typeof globalThis.ImageData === 'function') {
        return new globalThis.ImageData(result.data, result.width, result.height);
    }
    return result;
}
