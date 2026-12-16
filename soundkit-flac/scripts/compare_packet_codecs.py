#!/usr/bin/env python3
"""Check both directions before timing 5 ms stereo 24-bit packet codecs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def run(command):
    env = dict(os.environ, SOUNDKIT_FLAC_BULK="1", SOUNDKIT_FLAC_VERIFY_CRC="1",
               SOUNDKIT_FLAC_BENCH_MODE="both")
    output = subprocess.check_output(list(map(str, command)), env=env, text=True)
    rows = re.findall(r"(\w+) (encode|decode) .*?ns_per_packet=([\d.]+)", output)
    if not rows or any(float(value) <= 0 for _, _, value in rows):
        raise RuntimeError(f"Missing timing from {command[0]}: {output}")
    if any(op == "decode" for _, op, _ in rows) and "parity=ok" not in output:
        raise RuntimeError(f"Missing PCM check from {command[0]}")
    if rows[0][0] == "soundkit" and "crc=true" not in output:
        raise RuntimeError("SoundKit needs CRC checks and both timing modes")
    return {op: float(value) for _, op, value in rows}


def compare(args, folder, rate, profile, level, writer):
    pcm = args.inputs / f"{rate}.pcm"
    frames, tail = divmod(pcm.stat().st_size, rate // 200 * 2 * 4)
    if not frames or tail:
        raise ValueError(f"{pcm} must contain whole stereo 5 ms frames")
    # Use full traversals to give every frame equal weight.
    calls = ((args.iterations + frames - 1) // frames) * frames
    c, ff, sk, old = [folder / name for name in ("libflac", "ffmpeg", "soundkit", "old")]

    def rust(binary, n, packets):
        return [binary, rate, 2, 24, profile, n, pcm, packets]

    def encode(binary, n):
        return [binary, rate, level, n, 1, pcm]

    def decode(binary, n, packets):
        cmd = [binary, packets, pcm, rate, n, 1]
        return cmd + ["--checked"] if binary == args.ffdec else cmd

    run(encode(args.enc, 1) + [c])
    run(encode(args.ffenc, 1) + [ff])
    run(rust(args.soundkit, 1, c) + [sk])
    run(rust(args.soundkit, 1, ff))
    run(decode(args.dec, 1, sk))
    run(decode(args.ffdec, 1, sk))
    if args.baseline:
        run(rust(args.baseline, 1, c) + [old])
        if digest(sk) != digest(old):
            raise RuntimeError(f"SoundKit changed encoded bytes at {rate} {profile}")

    commands = [
        ("libflac", encode(args.enc, calls)),
        ("libflac", decode(args.dec, calls, c)),
        ("soundkit", rust(args.soundkit, calls, c)),
        ("ffmpeg", encode(args.ffenc, calls)),
        ("ffmpeg", decode(args.ffdec, calls, c)),
    ]
    if args.baseline:
        commands.append(("baseline", rust(args.baseline, calls, c)))

    times = {}
    for index in range(args.rounds):
        for codec, command in (commands if index % 2 == 0 else reversed(commands)):
            for op, ns in run(command).items():
                writer.writerow([rate, profile, index + 1, codec, op, calls, ns])
                times.setdefault(op, {}).setdefault(codec, []).append(ns)

    medians = {}
    for op, codecs in times.items():
        medians[op] = {key: median(values) for key, values in codecs.items()}
        sk_ns = medians[op]["soundkit"]
        ratios = " ".join(f"vs {key} {ns/sk_ns:.2f}x" for key, ns in medians[op].items()
                          if key != "soundkit")
        print(f"{rate} {profile} {op} {sk_ns:.1f} ns/packet {ratios}", flush=True)

    return dict(rate=rate, profile=profile, level=level, frames=frames, calls=calls,
                rounds=args.rounds, pcm_sha256=digest(pcm), ns_per_packet=medians,
                payload_bytes={path.name: path.stat().st_size - 4 * frames for path in (sk, c, ff)},
                bundle_sha256={path.name: digest(path) for path in (sk, c, ff)},
                parity="ok", baseline_byte_match=True if args.baseline else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="48000.pcm and 96000.pcm, right-aligned S32LE")
    parser.add_argument("--out", type=Path, required=True)
    for binary in ("soundkit", "baseline", "enc", "dec", "ffenc", "ffdec"):
        parser.add_argument("--" + binary, type=Path, required=binary != "baseline")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=80000, help="Minimum calls per round")
    args = parser.parse_args()
    if min(args.rounds, args.iterations) < 1:
        parser.error("rounds and iterations must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.out / "times.csv").open("w", newline="") as stream, TemporaryDirectory() as scratch:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["rate", "profile", "round", "codec", "operation", "calls", "ns_per_packet"])
        for profile, level in [("balanced", 2), ("realtime", 0)]:
            for rate in (48000, 96000):
                results.append(compare(args, Path(scratch), rate, profile, level, writer))
                stream.flush()
                (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
