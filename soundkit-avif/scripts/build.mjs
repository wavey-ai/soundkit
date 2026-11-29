import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const workspace = resolve(root, '..');
const dist = join(root, 'dist');
const sha256 = file => createHash('sha256').update(readFileSync(file)).digest('hex');

function resolveCommand(name) {
    const dirs = [
        join(homedir(), '.cargo/bin'),
        ...(process.env.PATH || '').split(':').filter(Boolean),
    ];
    for (const dir of dirs) {
        const full = join(dir, name);
        if (existsSync(full)) return full;
    }
    return name;
}

function findWasmBindgen() {
    if (process.env.WASM_BINDGEN && existsSync(process.env.WASM_BINDGEN)) return process.env.WASM_BINDGEN;
    const cargoToml = readFileSync(join(root, 'Cargo.toml'), 'utf8');
    const match = cargoToml.match(/(?:^|\n)\s*wasm-bindgen\s*=\s*"=?([0-9.]+)"/);
    const wanted = match ? match[1] : null;
    const cacheDirs = [
        join(homedir(), 'Library/Caches/worker-build'),
        join(homedir(), '.cache/worker-build'),
    ];
    if (wanted) {
        for (const dir of cacheDirs) {
            if (!existsSync(dir)) continue;
            for (const entry of readdirSync(dir)) {
                if (entry.startsWith('wasm-bindgen-') && entry.endsWith(`-${wanted}`)) {
                    const bin = join(dir, entry, 'wasm-bindgen');
                    if (existsSync(bin)) return bin;
                }
            }
        }
    }
    return resolveCommand('wasm-bindgen');
}

function findWasmOpt() {
    if (process.env.WASM_OPT && existsSync(process.env.WASM_OPT)) return process.env.WASM_OPT;
    const cacheDirs = [
        join(homedir(), 'Library/Caches/worker-build'),
        join(homedir(), '.cache/worker-build'),
    ];
    for (const dir of cacheDirs) {
        if (!existsSync(dir)) continue;
        for (const entry of readdirSync(dir)) {
            if (entry.startsWith('wasm-opt-')) {
                const bin = join(dir, entry, 'wasm-opt');
                if (existsSync(bin)) return bin;
            }
        }
    }
    const fromPath = resolveCommand('wasm-opt');
    return existsSync(fromPath) ? fromPath : null;
}

const cargo = resolveCommand('cargo');
const rustc = resolveCommand('rustc');
const bindgen = findWasmBindgen();
const wasmOpt = findWasmOpt();

function buildVariant(feature, outDir, outName) {
    const targetDir = join(homedir(), `.cache/cargo-target-wasm/soundkit-avif-${feature}`);
    const env = { ...process.env, CARGO_TARGET_DIR: targetDir };
    execFileSync(cargo, [
        'build',
        '--release',
        '--target', 'wasm32-unknown-unknown',
        '-p', 'soundkit-avif',
        '--no-default-features',
        '--features', feature,
    ], { cwd: workspace, env, stdio: 'inherit' });

    mkdirSync(outDir, { recursive: true });
    const wasmIn = join(targetDir, 'wasm32-unknown-unknown/release/soundkit_avif.wasm');
    execFileSync(bindgen, [
        '--target', 'web',
        '--out-dir', outDir,
        '--out-name', outName,
        '--no-typescript',
        wasmIn,
    ], { cwd: workspace, env, stdio: 'inherit' });

    // Rename `<outName>_bg.wasm` to `<outName>.wasm` so existing callers and
    // locateFile overrides (`avif_enc.wasm`, `avif_dec.wasm`, `soundkit_avif.wasm`) match verbatim.
    const bgWasm = join(outDir, `${outName}_bg.wasm`);
    const finalWasm = join(outDir, `${outName}.wasm`);
    renameSync(bgWasm, finalWasm);
    const jsFile = join(outDir, `${outName}.js`);
    writeFileSync(jsFile, readFileSync(jsFile, 'utf8').replaceAll(`${outName}_bg.wasm`, `${outName}.wasm`));

    if (wasmOpt) {
        execFileSync(wasmOpt, [
            '-O3',
            '--enable-simd',
            '--enable-bulk-memory',
            '--enable-nontrapping-float-to-int',
            '--enable-sign-ext',
            '--enable-mutable-globals',
            '--enable-reference-types',
            finalWasm,
            '-o', finalWasm,
        ], { cwd: workspace, env, stdio: 'inherit' });
    }
    return finalWasm;
}

rmSync(dist, { recursive: true, force: true });
mkdirSync(dist, { recursive: true });

const encWasm = buildVariant('encode', join(dist, 'codec/enc'), 'avif_enc');
const decWasm = buildVariant('decode', join(dist, 'codec/dec'), 'avif_dec');

// Populate `dist/target/` from the same pure-Rust encoder WASM (zero C/libavif/CMake).
const targetOut = join(dist, 'target');
mkdirSync(targetOut, { recursive: true });
cpSync(encWasm, join(targetOut, 'soundkit_avif.wasm'));
writeFileSync(
    join(targetOut, 'soundkit_avif.js'),
    readFileSync(join(dist, 'codec/enc/avif_enc.js'), 'utf8').replaceAll('avif_enc.wasm', 'soundkit_avif.wasm'),
);
cpSync(join(root, 'src/target.mjs'), join(targetOut, 'index.mjs'));
cpSync(join(root, 'LICENSE'), join(targetOut, 'LICENSE'));

for (const name of ['index.mjs', 'encode.js', 'decode.js', 'srgb.mjs']) {
    cpSync(join(root, 'src', name), join(dist, name));
}
// Keep tiny no-op compat shims for prefetch lists that reference legacy helper paths.
writeFileSync(join(dist, 'meta.js'), 'export const defaultOptions = {};\n');
writeFileSync(join(dist, 'threads.js'), 'export const threads = async () => false;\n');
writeFileSync(join(dist, 'utils.js'), 'export {};\n');
cpSync(join(root, 'LICENSE'), join(dist, 'LICENSE'));
writeFileSync(join(dist, 'package.json'), JSON.stringify({ type: 'module', private: true }) + '\n');

const rustcVersion = execFileSync(rustc, ['--version'], { encoding: 'utf8' }).trim();
const encSha = sha256(encWasm);
const decSha = sha256(decWasm);
writeFileSync(
    join(dist, 'provenance.json'),
    JSON.stringify({
        package: '@wavey-ai/soundkit-avif',
        backend: 'pure-rust (rav1e + rusty_av1d + soundkit-avif)',
        license: 'MIT',
        compiler: rustcVersion,
        sha256: { enc: encSha, dec: decSha },
    }, null, 2) + '\n',
);
writeFileSync(
    join(targetOut, 'provenance.json'),
    JSON.stringify({
        backend: 'pure-rust (rav1e + soundkit-avif)',
        license: 'MIT',
        compiler: rustcVersion,
        sha256: encSha,
    }, null, 2) + '\n',
);

console.log(
    `SoundKit AVIF (pure Rust): enc ${(statSync(encWasm).size / 1048576).toFixed(2)} MB, dec ${(statSync(decWasm).size / 1048576).toFixed(2)} MB`,
);
