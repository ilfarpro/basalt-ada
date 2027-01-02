# FITQ 2.0 Precision and Execution

Basalt supports FITQ 2.0 (container version 2) natively for routed experts, dense projections, block-diagonal grouped
attention output projections, `int8row` token embeddings, and `packedrow` Engram tables.

## Type IDs

| Type ID | Name | Role |
|---|---|---|
| `240..254` | `fq0p5..fq6` | Packed trellis matrices (`[n_out / 16, n_in / 16, W]` `u32`, output-major) |
| `255` | `plain8` | Rotated unsigned 8-bit matrix (`c_eff = 0.0f`, `unit = 1.0f`) |
| `256` | `int8row` | Token embedding rows (`[F16 scale (2 B) \| U8 q[d]]`) |
| `260..274` | `packedrow` | 256-value Engram rows (`[F16 scale (2 B) \| u32[W]]`, e.g. `274` = `fq6`, 194 B/row) |

## Arithmetic

Each packed matrix computes:

$$y = s_{\mathrm{out}} \odot H_{\mathrm{rot\_out}}\!\left(s_{\mathrm{row}} \cdot \mathrm{unit} \cdot \left(\mathrm{inner}(q) \cdot H_{\mathrm{rot\_in}}(s_{\mathrm{in}} \odot x)\right)\right)$$

where $H_{128}$ is the normalized Sylvester Hadamard transform (scale $1/\sqrt{128}$) and sign bit `1` means `-1`.
`s_row * unit` is applied before $H_{\mathrm{rot\_out}}$, and `s_out` after.

Decode and dense activations use block-128 dynamic A8 quantization: FP32 ties-to-even rounding (`rintf` / `nearbyintf`)
clamped to `[-127, 127]` with a `1e-8f` absmax floor. The factored-centre epilogue computes:

$$\tilde{y}_r = (s_{\mathrm{row},r} \cdot \mathrm{unit}) \left(\sum_b s_b \cdot \mathrm{acc}_{r,b} - c_{\mathrm{eff}} \sum_b s_b \sum_i a_{b,i}\right)$$

Codes `fq0p5..fq4p5` (`q <= 57`) pass directly as signed `s8` (`c_eff = centre`). Codes `fq5`, `fq5p5`, `fq6`, and
`plain8` XOR with `0x80` (`c_eff = centre - 128.0f`, or `0.0f` for `plain8`).

## Kernel Paths

- **CPU (`kernels_cpu`):** Scalar reference plus AVX2, AVX-512, and NEON kernels (`fitq_cpu.cpp`, `fitq_avx2.cpp`,
  `fitq_avx512.cpp`, `fitq_neon.cpp`). Every token's output is bitwise invariant to batch width and token position.
- **GPU decode and dense (`kernels`):** Native INT8 tensor cores (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)
  across `fitq_rows_lo.cu` (`fq0p5..fq2p5`), `fitq_rows_hi.cu` (`fq3..fq6` and `plain8`), `fitq_dense.cu`, and
  `fitq_experts.cu` (single-rate and multi-rate v8). Dense projections pass their 32-byte `FitqMatHeader` on the host.
- **GPU large-row prompt prefill:** Experts with more than `kStqFusedRows` (`24`) routed tokens dequantize once per
  expert to original-basis FP16 (`fitq_dequant_gu_f16` interleaved `2r = gate r, 2r+1 = up r` and
  `fitq_dequant_down_f16`) in FP32 with a single round to FP16, feeding the existing FP16 cuBLAS + clamped SwiGLU path.
  Experts with `<= 24` tokens stay on the fused INT8 MMA path.
- **Engram:** CPU decoding via `fitq_engram_row_f32` and GPU prefill decoding via `engram_dequant_fitq_f32`.

## Validation

Run the synthetic parity suites after building with CMake:

```sh
ctest --test-dir build --output-on-failure -R "fitq_cpu_parity|fitq_gpu_parity|engram_rows_test|ds41_pack_test"
```

- `fitq_cpu_parity` checks all 15 codes, `plain8`, `rot_out=1`, `256x5120`, and Engram `packedrow` (SIMD bitwise equal
  to scalar, accuracy against FP64 reference).
- `fitq_gpu_parity` checks all 15 codes, `plain8`, `rot_out=1`, grouped `wo_a`, single-rate and mixed-rate v8 experts,
  interleaved FP16 dequant, and batch/position invariance.
- `engram_rows_test` checks `engram_block`, `engram_row_bytes`, and `engram_row_f32` including FITQ 2.0 `fq6`
  `packedrow` (194 B/row).
