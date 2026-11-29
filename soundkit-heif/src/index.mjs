import initWasm, { decodeHeif as wasmDecodeHeif } from './heif.js';

const HEVC_BRANDS = new Set(['heic', 'heix', 'heim', 'heis', 'hevc', 'hevx', 'hevm', 'hevs']);
const AV1_BRANDS = new Set(['avif', 'avis']);
const GENERIC_BRANDS = new Set(['mif1', 'msf1']);

// Reads the file type box. A HEIC file names an HEVC brand. A file that names
// only the generic image brands is HEIF unless it also names an AVIF brand.
export function isHeif(bytes) {
    if (!bytes || bytes.length < 16) return false;
    const text = at => String.fromCharCode(bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]);
    if (text(4) !== 'ftyp') return false;
    const size = Math.min(bytes.length, ((bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3]) >>> 0);
    const brands = [text(8)];
    for (let at = 16; at + 4 <= size; at += 4) brands.push(text(at));
    if (brands.some(brand => HEVC_BRANDS.has(brand))) return true;
    return brands.some(brand => GENERIC_BRANDS.has(brand)) && !brands.some(brand => AV1_BRANDS.has(brand));
}

async function resolveWasmInput(options) {
    if (options.wasmBinary) return options.wasmBinary;
    const url = options.locateFile
        ? options.locateFile('heif_bg.wasm', new URL('./', import.meta.url).href)
        : new URL('./heif_bg.wasm', import.meta.url);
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

// Pure-Rust HEIF/HEIC decoder (ISOBMFF/MIAF + rust_h265 WebAssembly).
// One decoder per worker. Each decode releases its Rust allocations before returning.
export async function createHeifDecoder(options = {}) {
    let instance = await initWasm({ module_or_path: await resolveWasmInput(options) });
    return {
        decode(bytes) {
            if (!instance) throw new Error('This decoder is closed.');
            const input = bytes instanceof Uint8Array
                ? bytes
                : ArrayBuffer.isView(bytes)
                    ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
                    : new Uint8Array(bytes);
            try {
                return wasmDecodeHeif(input);
            } catch (err) {
                if (err instanceof Error) throw err;
                throw new Error(typeof err === 'string' && err ? err : 'This photograph could not be decoded.');
            }
        },
        close() { instance = null; },
    };
}
