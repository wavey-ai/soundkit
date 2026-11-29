# Safety Policy

`soundkit-opus` is a Rust-first codec. Its public API uses checked slices and
owned state. A private module contains the audited low-level kernels.

The rules are:

- no C API
- no C ABI artifacts
- no raw-pointer public API
- no unsafe public API
- no unchecked public kernel API
- validate slice lengths, indices, and CPU features before each unsafe kernel
- keep each unsafe block next to its safety argument
- no codec logic hidden behind FFI wrappers

The crate root requires explicit unsafe operations inside unsafe functions:

```rust
#![deny(unsafe_op_in_unsafe_fn)]
```

The private `kernels` module contains the unsafe boundary. It provides checked
safe functions for MDCT indexing, AArch64 NEON, x86 SIMD, and wasm32
SIMD128. Other modules do
not receive raw pointers from that boundary.

Each pointer operation needs an explicit unsafe block. Unit tests compare
kernel reductions with checked reference calculations. Codec tests verify the
same packet and PCM invariants.

The forward and inverse MDCT wrappers validate transform sizes, trig-table
lengths, bit-reversal indices, strides, and output capacity. Their inner loops
then use unchecked indexing without changing the scalar operation order.

The pulse-cache wrapper validates the maximum index in the first cache byte.
The fixed six-step search cannot read outside that checked range.

The compact ragged CWRS table (`CwrsTable`) validates every row offset and
monotonic row length at construction time (`const fn new`) and checks the
dimension, pulse count, and output slice length before any unchecked table
indexing during encode or decode.

The x86 pitch-correlation wrapper checks AVX2 and FMA support, all input
ranges, and every output group. Its short tail uses a fixed 15-value mask. The
selected eight-value mask window remains inside that array for tail lengths
from one through seven.

The AArch64 NEON FFT wrappers (radix-2 `m == 4`, radix-3, radix-4, radix-4
`m == 1`, and radix-5) check multiplication overflow, value and packed-twiddle
slice lengths, and NEON support before using raw pointers. `Complex32` has a
C-compatible pair-of-`f32` layout for interleaved NEON loads. Direct unit tests
compare every output bit against scalar butterflies and check invalid-length
rejection.

The AArch64 NEON MDCT, PVQ search (`pvq_search_full_neon`,
`pvq_search_pulses_neon`, including register-resident `n = 4, 8, 16` paths),
8-lane exact pitch correlation (`pitch_xcorr_8_exact`), 16-lag pitch
correlation (`pitch_xcorr_4`), stereo theta band energy
(`stereo_itheta_energy_neon`), stereo FIR preemphasis
(`preemphasis_stereo_f32_neon`), signed 24-bit input conversion
(`convert_i24_to_f32_neon`), and round-half-to-even PCM conversion
(`round_f32_to_i32_even`) wrappers validate all slice bounds, strides, and NEON
support before entering `unsafe` kernels. Standard HQ CELT uses single-rounding
FMA FFT/MDCT kernels while Opus Custom (`exact_math`) retains exact non-FMA
scalar operation order. Direct unit tests verify output against checked scalar
references and boundary/error rejection.

The stereo i24 CELT deemphasis wrapper checks output-length multiplication,
equal channel lengths, two filter-state values, and output capacity before it
uses raw pointers. The inner kernel clamps each sample to a finite signed
24-bit range before float-to-integer conversion (four stereo frames per vector
iteration on AArch64 NEON plus scalar tail). Direct tests cover odd and even
lengths, compare every output value and final filter state with the scalar
calculation, and reject invalid slice lengths.

The wasm32 SIMD128 kernels take checked slices. Each wrapper checks the block
lengths before the vector loads and stores. The two MDCT pre-rotation heads
store to bit-reversed indices. They are `unsafe fn`, and their only caller
passes indices that `InRangeIndices::new` checked against the output length.
Every SIMD128 kernel keeps the scalar operation order. The wasm A/B harness
confirms that the packets and the decoded PCM do not change.
