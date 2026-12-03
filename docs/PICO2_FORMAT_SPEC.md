# `.pico2` model format — version 1.0

Reference implementations: `pico2/formats/pico2fmt.py` (writer + validating reader) and
`runtime/c/pico2_model.c` (validating zero-copy loader). Both are tested against the same malformed corpus and a
fuzz corpus on which their accept/reject decisions must agree (`tests/test_runtime.py::test_c_fuzz_never_crashes`).

## Why a new format
`.pico` v1 (SONAPSE-PICO) stores a JSON header, which a microcontroller or a 10 KB WASM module should not have to
parse, and it supports GRU/connectome only through JSON fields. `.pico2` keeps v1's quantisation convention exactly
(per-row f16 scales, low-nibble-first INT4), so `tools/convert_pico.py` converts GRU `.pico` files losslessly
(integer codes are copied), and replaces the header with a fixed binary layout.

## Layout (all integers little-endian)

| Offset | Type | Field |
|---:|---|---|
| 0 | char[4] | magic `PIC2` |
| 4 | u16 | version_major = 1 (readers reject other majors) |
| 6 | u16 | version_minor = 0 (readers accept any minor) |
| 8 | u32 | header_bytes = 64 |
| 12 | u32 | file_bytes (must equal the actual length) |
| 16 | u16 | arch: 1 = GRU (PyTorch gate order r, z, n) |
| 18 | u16 | flags: bit0 encoder present, bit1 diagnostic heads present |
| 20 | u16 | obs_dim (1..4096) |
| 22 | u16 | act_dim (1..4096) |
| 24 | u16 | hidden (1..4096) |
| 26 | u16 | enc_dim (0 = none; must agree with flags bit0) |
| 28 | u16 | n_tensors (1..32) |
| 30 | u16 | reserved (0) |
| 32 | u32 | table_offset = 64 |
| 36 | u32 | meta_offset = 64 + 32·n_tensors |
| 40 | u32 | meta_bytes (optional UTF-8 JSON provenance; ignored by runtimes) |
| 44 | u32 | payload_offset (4-byte aligned, ≥ meta_offset + meta_bytes) |
| 48 | u32 | payload_bytes (= file_bytes − 4 − payload_offset) |
| 52–63 | | reserved (0) |

Tensor table entry (32 bytes): `u16 id, u8 dtype, u8 reserved, u32 rows, u32 cols, u32 data_offset,
u32 data_bytes, u32 scale_offset, u32 scale_bytes, u32 reserved`. Offsets are relative to the payload.

Trailer: `u32` CRC-32 (IEEE 802.3, reflected polynomial 0xEDB88320, init/xorout 0xFFFFFFFF — identical to
`zlib.crc32`) of every preceding byte. SHA-256 of the whole file is recorded in manifests, not in the file.

### Tensor ids and required shapes (H hidden, D obs_dim, A act_dim, E enc_dim, In = E or D)

| id | name | shape | required |
|---:|---|---|---|
| 1 / 2 | enc_w / enc_b | E×D / 1×E | iff E > 0 (ReLU encoder) |
| 3 / 4 | w_ih / w_hh | 3H×In / 3H×H | yes |
| 5 / 6 | b_ih / b_hh | 1×3H | yes |
| 7 / 8 | head_w / head_b | A×H / 1×A | yes |
| 16 / 17 | occ_w / occ_b | 243×H / 1×243 | diagnostic only |
| 18 / 19, 20 / 21 | res, vis | 81×H / 1×81 | diagnostic only |
| 22 / 23 | fr_w / fr_b | 5×H / 1×5 | diagnostic only |

Duplicate ids, unknown ids, wrong shapes and missing required tensors are rejected.

### dtypes
| code | dtype | bytes | scales |
|---:|---|---|---|
| 0 | f32 | 4·n | none |
| 1 | f16 | 2·n | none |
| 2 | i8 | n | f16 per row (scale_bytes = 2·rows) |
| 3 | i4 | ⌈n/2⌉ | f16 per row |

Biases must be f32 or f16. Non-finite weights or scales are rejected. Data offsets are 4-aligned, scale offsets
2-aligned, and every range must lie inside the payload (checked with overflow-safe arithmetic in C).

## Quantisation convention (training = export = runtime)
```
qmax = 7 (INT4) | 127 (INT8)
s_r  = f16( max_j |W[r,j]| / qmax ), or 1.0 for an all-zero row
q_rj = clamp(round_half_even(W[r,j] / s_r), -qmax-1, qmax)
INT4 packing: element k of the row-major tensor -> byte k>>1; low nibble if k even, high nibble if odd;
              two's complement (nibble n -> (n ^ 8) - 8); an odd total pads the final high nibble with 0
runtime:      y_r = s_r * Σ_j q_rj · x_j + b_r      (float32 activations and accumulators)
```
The training fake-quantiser (`pico2/architectures/torch_model.py::fake_quant`) applies the same f16 rounding of
`s_r`, so the trained forward pass and the exported integer model coincide (`tests/test_core.py::test_fake_quant_matches_export`).

### Accumulation order (normative for bit-exact runtimes)
Partial sums a0..a3 over j mod 4 (an INT4 row that starts on a high nibble adds its first element to a0 first),
remainder into a0, combined `(a0 + a1) + (a2 + a3)`, then `* s_r + b_r`. Transcendentals use the fixed-order
polynomial `pico2_expf` (no libm). With `-ffp-contract=off` the native and WebAssembly builds are bit-identical
(verified). The NumPy reference uses BLAS order, so Python parity is tolerance-based (|Δlogit| ≤ 1e-4 and 100%
action agreement on real multi-step trajectories).

## Runtime memory
* Model: borrowed zero-copy; `sizeof(Pico2Model)` = 1,256 B on 64-bit hosts.
* State: `pico2_state_bytes = 4·(H + E + 6H)` (persistent part 4·H).
* VoteMap hybrid filter: 292 B (16×16 cells × (4+4+1 bits) + 4 B).
