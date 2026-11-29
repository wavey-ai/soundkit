import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const workspace = resolve(root, '..');
const dist = join(root, 'dist');
const targetDir = process.env.CARGO_TARGET_DIR || join(homedir(), '.cache/cargo-target-wasm/soundkit-raw');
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
const env = { ...process.env, CARGO_TARGET_DIR: targetDir };
const run = (command, args) => execFileSync(command, args, { cwd: workspace, env, stdio: 'inherit' });

rmSync(dist, { recursive: true, force: true });
mkdirSync(dist, { recursive: true });

run(cargo, [
    'build',
    '--release',
    '--target', 'wasm32-unknown-unknown',
    '-p', 'soundkit-raw',
]);

const wasmIn = join(targetDir, 'wasm32-unknown-unknown/release/soundkit_raw.wasm');
run(findWasmBindgen(), [
    '--target', 'web',
    '--out-dir', dist,
    '--out-name', 'raw',
    '--no-typescript',
    wasmIn,
]);

const wasmOut = join(dist, 'raw_bg.wasm');
const wasmOpt = findWasmOpt();
if (wasmOpt) {
    run(wasmOpt, [
        '-O3',
        '--enable-simd',
        '--enable-bulk-memory',
        '--enable-nontrapping-float-to-int',
        '--enable-sign-ext',
        '--enable-mutable-globals',
        '--enable-reference-types',
        wasmOut,
        '-o', wasmOut,
    ]);
}

cpSync(join(root, 'src/index.mjs'), join(dist, 'index.mjs'));
cpSync(join(root, 'src/develop.mjs'), join(dist, 'develop.mjs'));
cpSync(join(root, 'LICENSE'), join(dist, 'LICENSE'));
cpSync(join(workspace, 'vendor/rawler/LICENSE'), join(dist, 'LICENSE.rawler'));

const rustcVersion = execFileSync(rustc, ['--version'], { env, encoding: 'utf8' }).trim();
writeFileSync(
    join(dist, 'NOTICE'),
    `soundkit-raw pure-Rust WebAssembly decoder.\nWrapper and linear development kernel: MIT (LICENSE).\nrawler 0.8.0: https://github.com/dnglab/dnglab (LGPL-2.1, LICENSE.rawler).\n`,
);
writeFileSync(
    join(dist, 'provenance.json'),
    JSON.stringify({
        backend: 'pure-rust (rawler 0.8.0 + soundkit-raw)',
        wasmSha256: sha256(wasmOut),
        compiler: rustcVersion,
    }, null, 2) + '\n',
);
console.log(`RAW WASM (pure Rust): ${(statSync(wasmOut).size / 1048576).toFixed(2)} MB`);
