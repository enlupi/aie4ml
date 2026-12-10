# Distributed argmin for vector quantization: topology B

**Phase 1 design. Investigation only; nothing is implemented.** Date: 2026-11-18.

| | |
| --- | --- |
| Toolchain read | Vitis 2026.1.1 at `~/AMD/2026.1.1/Vitis`, the install that compiles and simulates VEK385 |
| Documents read | UG1603 v2025.2 (text mirror in `docs/vendor/aie-ml/2025.2/`, untracked), the AIE API mirror next to it, AM027 rev 1.1 (2025-10-23) and AM020 on docs.amd.com |
| Targets | VEK280 (AIE-ML) and VEK385 (AIE-MLv2, part `xc2ve3858`) |
| Model | A toy model defined in §3. The ORBIT tokenizer is not used. A sibling checkout `../vq-tokenizer-l1t` exists and was deliberately not read. |

The quantizer stage of a VQ-VAE emits `idx = argmin_j ||z - e_j||^2`. This document designs that stage for aie4ml
when the codebook `E` (K x D) is split across tiles and the per-tile minima are combined by a reducer column chained
north to south by the cascade ("topology B"). Symbols are defined once, in §1 (Notation).

---

## 0. Answers at a glance

1. **Gate 0 passes, for topology B as specified.**
   - AIE-MLv2 (and AIE-ML) select the cascade input direction (North or West) and the output direction (South or
     East) in two separate fields of one per-tile register. The aie-rt driver takes them as two separate
     arguments. UG1603 and AM027 agree.
   - ADF has no direction parameter: direction follows from where the two connected kernels are placed. The
     compiler derives each tile's input and output direction itself.
   - What is **not** yet observed: aiecompiler 2026.1.1 producing a generated manifest for a vertical chain on VEK385.
     A first hardware compile of probe P0-a passed mapping and routing, but the machine crashed during ELF generation,
     before `gen_cdo.cpp` existed (§13). The probes then ran in x86sim only, which does not check placement.
   - Topology B never turns a chain: reducers are North-in/South-out and the codeword tiles use no cascade. The
     unverified case, a chain that changes direction mid-way (West-in/South-out), is therefore not used.
   - Each side of a cascade link has a FIFO two 512-bit words deep. No source gives the cycle cost of a read plus
     write; P0 measures it.
2. **Toy model** (§3): a two-layer Dense encoder (16 → 16 → 8) feeding a Dense quantizer and an ArgMin. Exact by
   construction, deterministic from one seed.
   - **Split** configuration: K = 2048 over 2 tiles. The current memory rules cannot place it on one tile.
   - **Control** configuration: K = 512 on 1 tile.
3. **Exact keys.** With weight `W = -2Eᵀ` and bias `b_j = ||e_j||^2 + C`, the accumulator holds an exact integer
   distance key, provided `fz = fe + 1` and the codebook codes avoid -128.
4. **Bit budget.** A packed key needs `ceil(log2(D (Q + Z/2)^2 + 1)) + ceil(log2 K_pad)` bits, where Q bounds
   `|E_c|` and Z bounds `|z_c|`.
   - With int8 operands and D = 8: 19 + log2 K bits. K = 4096 fits a non-negative int32 exactly, with no headroom.
   - **K = 16384 needs 33 bits and does not fit** (§4.3).
5. **The argmin must run on the 32-bit accumulator, inside the Dense epilogue.** A separate op would read
   requantized int8 distances. In a numpy model of this design that agrees on only 29 to 94 % of tokens, and
   saturation breaks the error bound (§5). So the argmin is fused into the Dense, not added as a separate op.
6. **Index of a lane.** In a column tile, lane `l` holds codeword `g = base_c + u*N + (l mod N)`, where
   `base_c = c * N_slice` for chain c and u is the column-tile number. The constant index vector is a per-chain
   ROM of `M*N` int32 values. Two named assertions catch the plausible-but-wrong-index bug (§6).
7. **Pipeline skew.** Reducer r's lag (r counted from the top) is held in the reducer's input buffer, which is the producing tile's ADF
   ping-pong pair in that tile's memory.
   - Depth constant: `SKEW_DEPTH(r) = r + 2` cascade words of 16 keys.
   - Ping-pong alone suffices when `B >= (r+1)*16`, or when the producing tile is slower than the reducer chain.
     The second holds by more than 10x at toy sizes (§8).
8. **Registry.**
   - Op family `dense`, with two new variants: `dense.b.argmin.tile.v1` (K on one tile) and
     `dense.b.argmin.column.v1` (topology B).
   - A new fusion `argmin`, a `FusedArgmin` attribute set by `FuseOps`, and a placement footprint hook.
   - The IR and the precision plumbing accept an int32 index of frac 0. ONNX's native int64 index does not fit and
     must be narrowed. The "int8 in and out" rule is per variant (LayerNorm), not a framework rule (§9.7).
9. **Validation.** Two checks per run:
   - index agreement rate against an exact integer reference computed from the AIE's own z codes;
   - distance regret: `d_int[t, idx_aie[t]] - min_j d_int[t, j]`, which must be 0 on the exact path and at most one
     quantization step on a lossy one. `max_code_diff` is unusable for indices (§10).
10. **Staging** (§11):
    - Stage 0: hand-written ADF probes for Gate 0.
    - Stage 1: hand edits in an aie4ml-emitted project, run in x86sim then aiesim, before any compiler change.
    - Stage 2: compiler automation. Stage 3: tests in the suite.
11. **Open items** are listed in §12, each with what resolves it. The largest are:
    - K = 16384: bit budget and per-tile capacity;
    - the throughput of the argmin epilogue;
    - whether the real model's quantization satisfies the exactness rule.

---

## 1. Scope, sources, conventions

**Scope.** This document covers the quantizer only: Dense, then ArgMin over codewords. The encoder is ordinary
aie4ml Dense layers. Everything is validated against a toy model (§3) and is meant to carry over unchanged when the
real model arrives.

**What was run.** `grep`/`strings` over the toolchain and repository, reads of docs.amd.com, and a throwaway numpy
model of the arithmetic in the session scratchpad (results in Appendix A). No Vitis build or simulation was run.
Nothing outside `docs/design/` was edited.

**Evidence ranking**, as asked: header declaration > generated manifest > UG prose > architecture manual. Tags:

| Tag | Meaning |
| --- | --- |
| [H] | header declaration in the installed Vitis 2026.1.1 tree |
| [M] | generated manifest: compiler output of a real build. **None exists for a cascade design on this machine**: no `gen_cdo.cpp` under `~/Work/repo`, the Trash, or test folders, and the compiled `Work/` trees found have no cascade. Every Gate 0 item therefore lacks [M]; P0 produces it. |
| [U] | UG1603 v2025.2 text, by line |
| [A] | AM027 rev 1.1, or AM020 where AM027 is silent; HTML sections on docs.amd.com, read 2026-11-18, quoted as rendered (no page numbers) |
| [S] | supporting, outside the ranking: strings in the aiecompiler binary, the open-source mlir-aie checkout, repository history |

**Excluded** as first-generation material, per the brief: UG1079, AM009, and anything from Vitis 2022 or earlier.

**Citation roots.**

| Prefix | Path |
| --- | --- |
| `$AIET/` | `~/AMD/2026.1.1/Vitis/aietools/` |
| `UG1603:` | `docs/vendor/aie-ml/2025.2/ug1603/ug1603-ai-engine-ml-kernel-graph-en-us-2025.2.txt` |
| `APIDOC/` | `docs/vendor/aie-ml/2025.2/aie_api/` |
| (none) | repository-relative paths, against `main` at e2301c7 |

**AGENTS.md.** It is not on `main`; it lives on branch `sparse_dense_notes` (commit 6e4cc72, "NOT FOR MAIN"). Its
conventions are followed. Where it is stale, this document follows `main` (Appendix B).

### Notation

**Real values and integer codes.** A symbol with no suffix is a real value. The suffix `_c` marks the integer code
that the AIE stores for it. A tensor with `f` fractional bits links the two by `x = x_c * 2^-f`. Lowercase symbols
are vectors, uppercase ones matrices.

| Real value | Integer code | Meaning |
| --- | --- | --- |
| `z` (D) | `z_c` | one token's encoder output; `z[t]` and `z_c[t]` for token t, `z_c[i]` for dimension i |
| `e_j` (D) | `E_c[j]` | codeword j |
| `E` (K × D) | `E_c` | the codebook, one codeword per row; `E_c[j, i]` is one code |
| `W = -2Eᵀ` (D × K) | `-E_cᵀ` | the quantizer Dense's weight, stored at `fw = fe - 1` (§4.1) |
| `b_j = ‖e_j‖² + C` | `‖E_c[j]‖² + C_c` | the quantizer Dense's bias for codeword j |
| `C` | `C_c` | the constant offset that keeps distance keys non-negative (§4.2) |

**Fixed-point parameters.** `fz`, `fe` and `fw` are the fractional bits of z, of the codebook and of W, and
`frac(T)` is the same quantity for any tensor T. `s` is a shift: a requantization step of `2^s`, or a number of
dropped low bits.

**Keys and distances**, all integers in accumulator LSBs:

| Symbol | Meaning |
| --- | --- |
| `acc_j` | the quantizer's accumulator for codeword j, bias included |
| `d_j`, `d[t, j]` | the **distance key**, equal to `acc_j`; the offset `C_c` enters through the bias, so it is ≥ 0 (§4.1–4.2). `d_max` is its upper bound |
| `d_int[t, j]` | the host's int64 reference for `d[t, j]` (§10) |
| `g_j` | the global index of codeword j, in `[0, K_pad)` |
| `L` | the index bits, `ceil(log2 K_pad)` |
| `key_j` | the packed key `(d_j << L) + g_j` |
| `idx` | the argmin output. `idx_aie` is the AIE's result and `idx_ref` the reference |
| `Z`, `Q` | bounds on `\|z_c\|` and `\|E_c\|` |
| `b_key` | the bits a packed key needs |

**Sizes.**

| Symbol | Meaning |
| --- | --- |
| K | the codebook size |
| `K_pad` | `R * N_slice ≥ K` |
| D | the codeword dimension |
| `D_pad` | D padded to `2 * microtile_k` |
| B | tokens per batch (kernel iteration) |
| `B_pad` | B padded to whole row microtiles |
| R | the number of distance tiles, which is `cas_num` |
| `N_slice` | codewords per distance tile |
| (M, K_m, N) | the microtile. `K_m` is the reduction depth, not the codebook size |

**Indices.**

| Symbol | Range | Meaning |
| --- | --- | --- |
| j | [0, K) | codeword |
| t | [0, B) | token |
| i | [0, D) | dimension |
| c | [0, R) | chain; row 0 is the bottom one, `kk[c]` and `rr[c]` |
| r | [0, R) | reducer counted from the top, so reducer r is `rr[R-1-r]` (§8) |
| u | [0, N_slice/N) | column tile |
| `band` | [0, B_pad/M) | row band |
| l | [0, M N) | lane of one microtile result |
| (m, n) | | that lane's row and column in the microtile |
| v | | cascade word, 16 keys |

**Names that are not math symbols.**

- Graph tensors (`x_q`, `h`, `z`, `Wq`, `bq`, `idx`, `W1`, ...) are ONNX tensor names. What they store are codes.
- In code sketches and numpy recipes, variables hold integer codes. Uppercase identifiers (`N_SLICE`, `B_PAD`,
  `KEY_SHIFT`, `INDEX_MASK`, `COL`, `ROW`) are compile-time constants.
- `C`, `C0` and `C1` in kernel code are mmul accumulators, named as in `dense_bias_relu.cpp`. They are unrelated to
  the offset C.
- Template parameters in §7.5 are written `Elems`, so they do not collide with the microtile N.

---

## 2. Gate 0: is the north-to-south cascade usable?

### 2.1 What topology B asks of the cascade

```
          col COL (distance tiles)     col COL+1 (reducers)
ROW+R-1   [ kk[R-1]: Dense+epilogue ]  [ rr[R-1]: reads west buffer -------> S ]
              |                         |  cascade N->S
   ...        |  (no cascade)           v
ROW+1     [ kk[1]                    ]  [ rr[1]: west buffer, N in, S out      ]
ROW       [ kk[0]                    ]  [ rr[0]: west buffer, N in -> index buf ]
```

- Reducers need cascade input from the North and output to the South: one vertical chain on a single axis.
- The distance tiles need no cascade when D fits one tile (`cas_length = 1`, the D = 8 case).
- A reducer reads its row's partial keys from its West neighbour's data memory. AIE-ML and AIE-MLv2 cores reach
  their own, North, South and West memories (`UG1603:542-543`; `src/aie4ml/op_impls/base.py:83-87`).
- The "reducer at the end of a Dense chain" idea needs West-in/South-out, which is a direction change. Topology B
  does not use it (§2.4).

### 2.2 Hardware: are input and output direction selected independently, per tile?

**Yes.**

| Tag | Source | What it says |
| --- | --- | --- |
| [H] | `$AIET/include/drivers/aiengine/aie_codegen_inc/xaie2psgbl_params.h:3527-3537` | AIE-MLv2 core register `ACCUMULATOR_CONTROL`, offset `0x36060`, mask `0x3`. **Two separate one-bit fields:** `INPUT` (bit 0) and `OUTPUT` (bit 1). |
| [H] | `.../xaiemlgbl_params.h:4073-4084` | The same register and fields on AIE-ML. The composing macro takes the two fields as independent arguments, `value_...(Output, Input)` (`:4084`). |
| [H] | `.../xaie_core.h:140-141` | Driver API `XAie_CoreConfigAccumulatorControl(DevInst, Loc, StrmSwPortType InDir, StrmSwPortType OutDir)`: separate input and output arguments. `StrmSwPortType` has `SOUTH, WEST, NORTH, EAST` (`.../xaiegbl.h:277-280`). |
| [M] | none | No generated manifest exists (§1). |
| [U] | `UG1603:10654-10658` | AIE-ML v2: "one 512-bit cascade stream input (coming from north or west), one 512-bit cascade stream output (going to south or east)". AIE-ML: `UG1603:10648-10652`, same wording. |
| [U] | `UG1603:10686-10687` | "one dedicated cascade stream input port (selectable between north and west) and output port (selectable between east and south)" |
| [U] | `UG1603:10216-10219` | "The cascade stream is connected within the AI Engine-ML array either horizontally or vertically, directed from west to east or north to south." |
| [A] | AM027, *AIE-ML v2 Tile Architecture* | "The AIE-ML v2 has both horizontal and vertical cascade connections, directed from north to south and from west to east." "The cascade start points and end points are tied off at the array edges." Silent on how a direction is selected. |
| [A] | AM020, *AIE-ML Interfaces* (used because AM027 is silent on selection) | "In addition to the horizontal cascade, there is additional vertical cascade interface ... the direction is controlled by the configuration memory-mapped AXI4 register." |
| [S] | `~/Work/repo/mlir-aie/lib/Dialect/AIE/IR/AIEDialect.cpp:974-1000` (mlir-aie eee70243d4) | On AIE2 its verifier accepts any input in {North, West} with any output in {South, East}. |

**Not established:** which bit value selects North versus West. The driver source `xaie_core.c` is not installed,
and the aie-rt submodule of the mlir-aie checkout is empty. The design does not need it: the compiler programs the
register.

### 2.3 Does ADF expose it, and how does aiecompiler handle direction?

**ADF exposes cascade connections, not directions. Direction is implied by placement.**

| Tag | Source | What it says |
| --- | --- | --- |
| [H] | `$AIET/include/adf/new_frontend/types.h:289-291` | `adf::cascade` is a port-type tag (`porttype = port_cascade`) with no direction. |
| [H] | `$AIET/include/adf/new_frontend/adf.h:413-435` | `adf::connect<L, R>(port, port)`: two ports and nothing else. |
| [H] | `.../adf.h:627-628`, `:663` | `adf::location<adf::kernel>(kern) = adf::tile(column, row)` pins a kernel. This is the only lever on direction (repo use: `src/aie4ml/templates/nnet_utils/dense_bias_relu/dense_bias_relu_graph.h:97`). |
| [H] | `$AIET/include/adf/stream/me/structs.h:156,162` / `:190,196` | `input_cascade<int32>` and `output_cascade<int32>` are legal on every architecture; `uint32` is legal on arch 20/21/22 (`:185`, `:219`). |
| [H] | `$AIET/include/aie_api/adf/stream.hpp:394-401` | The vector cascade helper uses `cascade_width = 512` on arch 20/21/22, so one transfer carries 16 int32 lanes. |
| [U] | `UG1603:11998-12001` | `fifo_depth()` is not available on cascade connections. |
| [S] | `$AIET/lib/lnx64.o/libaiecompiler_client.so` (strings) | Symbols `CControlProgramMaker::getCascadeSrcDir`, `::getCascadeDstDir` and `::emitCascadeStreamConfiguration`. Emitted text `driverStatus \|= XAie_CoreConfigAccumulatorControl(&DevInst, XAie_TileLoc(`. Diagnostics: "Invalid mapping of cascade stream from core (%d,%d) to core (%d,%d) on AIE-ML"; "For a cascade connection, FIFO depth cannot be specified"; "kernel %s sends data to kernel %s via both the cascade stream and synchronous IO buffers, which may lead to deadlock". |

Reading: the compiler derives a source and a destination direction per cascade connection and writes one
`XAie_CoreConfigAccumulatorControl` call per tile into the generated control program. Tile-level legality is
checked per edge.

The emitted file is the CDO source `gen_cdo.cpp`, a name found in the same library's strings. Its directory is
unverified, probably under `Work/ps/cdo/`.

**Inference, not proof:** strings show the capability, not the behaviour on a given placement. P0-a is the
behavioural check.

The deadlock lint does not apply to topology B. It fires on one kernel pair connected by both a cascade and a
buffer. Here, `kk[c]` reaches `rr[c]` by buffer only, and `rr[c]` reaches `rr[c-1]` by cascade only.

### 2.4 A chain that changes direction mid-way

**Unverified either way, and not needed.**

- No local document addresses whether aiecompiler accepts a cascade chain that turns, for example West-to-East and
  then North-to-South.
- The per-edge mapping check in §2.3 is consistent with pairwise legality, but that is an inference.
- Topology B uses two disjoint chain kinds: reducers, always North-in/South-out, and, only for the K = 16384 case of
  §7.6, row min-chains, always West-in/East-out. No tile in either changes direction.

A hardware fact limits the "reducers at the end of a Dense chain" variant regardless of the compiler. **One cascade
input per tile** (§2.2) means a tile cannot take a row chain from the West and the column chain from the North. That
variant would need its column link through memory. Probe P0-c tests the direction change only if that variant is
ever pursued.

### 2.5 FIFO depth and cost

| Item | Answer | Evidence |
| --- | --- | --- |
| FIFO depth per side | **2 words of 512 bits** on the input and 2 on the output: 4 words between adjacent cores | [U] `UG1603:11998-12001`. [A] AM027 *AIE-ML v2 Interfaces*: "a small FIFO which accumulates up to two 512-bit wide words on both input and output streams. This allows the storing of four accumulator words in FIFO between each AIE-ML v2 core." Repeated in AM027 *Register Move Functionality* and AM020 *AIE-ML Interfaces*. The repository catalog agrees (`src/aie4ml/aie_devices.json:72-74`, added in 4feff15 citing AM027), but nothing in Python reads those two keys; only `CascadeWidthBits` and `CascadeLayout` are loaded (`src/aie4ml/ir/context.py:139,150`). |
| Width | 512 bits | `UG1603:10246-10247`; `stream.hpp:401`; catalog `:72` |
| Cycles for one read plus one write | **No source states it.** | UG1603 says only that a cascade read moves all values in parallel (`UG1603:10342-10343`). AM027 *Register Move Functionality* gives no cycle data. The repository's `CASCADE_HOP_CYCLES = 30` (`src/aie4ml/passes/estimate.py:19`) is the added end-to-end latency per cascade stage of a conv, not a read/write cost. **P0-a measures it.** |

### 2.6 Verdict

**Gate 0 passes for topology B.** Hardware, driver header, UG and architecture manual all support a vertical chain
with independently selected input and output directions.

The design does not depend on the one unverified behaviour, a chain that turns. It does depend on aiecompiler
2026.1.1 accepting a vertical chain on VEK385 and VEK280 when the kernels are pinned with `location<kernel>`.
UG1603 documents that, but it has not been observed here. That is P0-a (§11), the first thing run. If P0-a fails,
use §2.7.

**Stage 0 status (§13).** In x86sim, topology B computes exact indices end to end on both parts. On VEK385, a hardware
compile of P0-a got through mapping and routing with the pinned vertical chain, then the machine crashed in ELF
generation. The [M] evidence and the cycle measurements wait for a hardware build and aiesim.

### 2.7 Fallbacks if the vertical cascade is unusable

Ordered by how little else changes.

| | Fallback | What changes | Cost |
| --- | --- | --- | --- |
| F1 | **Memory chain.** Same tiles; reducer `rr[c]` reads the running minima from its North neighbour's memory instead of the cascade. Cores reach North and South memory (`UG1603:542-543`; `base.py:83-87`). | The `rr[c] -> rr[c-1]` cascade becomes an ADF buffer pinned in shared memory. | A lock per batch per hop, at least 7 cycles to acquire (`UG1603:9037-9040`). The chain latency is R batches, not R words. Throughput is unchanged at these batch sizes. |
| F2 | **Stream or memory-tile gather**, the brief's "PLIO/stream" fallback. Each distance tile's B partial keys go to one combine op through existing transport (memory-tile concat, or `pktorderedmerge` on ML: `PacketOrderedMerge` in the catalog). | The combine becomes its own op over a concatenated (R, B) int32 tensor. No cascade and no shared memory between reducers. | One more hop through a memory tile; DMA channels. Fits current transport rules. |
| F3 | **Combine in the PL.** The R partial-key streams leave by PLIO and the data mover takes the minimum. | `system_plan` and the PL templates. | PL HLS work. aiesim can only check it with a host-side minimum. |

F1 and F2 need nothing from Gate 0. F1 is recommended if P0-a fails.

---

## 3. Gate 1: toy model

### 3.1 Graph

```
x_q int8 (16,16) --DQ(2^-4)--> Gemm enc1 (W1 16x16, b1) -> Relu -> QDQ int8 2^-4 = h
h --> Gemm enc2 (W2 16x8, b2) -> QDQ int8 2^-5 = z            (z is also a graph output, for validation)
z --> Gemm vq (Wq 8xK = -2 Eᵀ, bq_j = ||e_j||^2 + C) -> ArgMin(axis=1, keepdims=1, select_last_index=0) = idx (16,1)
```

There is deliberately **no QDQ between `vq` and ArgMin**. The ONNX reference then takes the argmin of exact
distances, which is also what the fused AIE path computes (§5).

The QDQ pattern, int8 weights and an int32 bias through a DequantizeLinear, follows
`tests/ops/test_dense_vector.py:34-66`.

### 3.2 Shapes and quantization

| Tensor | Shape | Storage | frac (scale) | Notes |
| --- | --- | --- | --- | --- |
| `x_q` | (16, 16) | int8 | 4 | graph input; B = 16 rows per iteration |
| `W1`, `b1` | (16, 16), (16) | int8, int32 | 6, 10 | bias at frac 4 + 6 |
| `h` | (16, 16) | int8 | 4 | after the fused ReLU |
| `W2`, `b2` | (16, 8), (8) | int8, int32 | 6, 10 | |
| `z` | (16, 8) | int8 | **5** | D = 8 |
| `Wq` | (8, K) | int8 | **3** | codes `-E_cᵀ`; real value `W = -2Eᵀ` |
| `bq` | (K) | int32 | **8** = 5 + 3 | codes `‖E_c[j]‖² + C_c`, `C_c = 32768`; real value `‖e_j‖² + C`, `C = 128` |
| `idx` | (16, 1) | ONNX int64; AIE int32 | 0 | |

The codebook codes `E_c` are int8 at `fe = 4`, so `E = E_c * 2^-4` and every component lies in [-4, 3.94]. That
matches z's real range [-4, 3.97] at `fz = 5`.

The relation **`fz = fe + 1`** is what makes the keys exact (§4.1). Every QDQ uses power-of-two scales with
zero point 0, as the frontend requires (`src/aie4ml/frontends/onnx/utils.py:85-111`).

### 3.3 Deterministic generation

One generator, `np.random.default_rng(20261118)`, drawn in this order:

1. `W1 = integers(-8, 8, (16,16))`, `b1 = integers(-64, 64, 16)`, `W2 = integers(-32, 32, (16,8))`,
   `b2 = integers(-64, 64, 8)`.
2. Codebook seed inputs `xs = integers(-64, 64, (K,16))`. Run the numpy reference of `enc1` and `enc2` (round half to
   even, saturate) to get z codes `zs`.
3. `E_c = clip(round_half_even(zs / 2) + integers(-2, 3, (K,8)), -64, 63)`. Each codeword sits where an encoder
   output lands, as after k-means. The codes never reach -128, so `-E_c` fits int8.
4. Engineered ties, after step 3:
   - `E_c[K/2 + 3] = E_c[5]`: an exact duplicate in the other tile (or across the slice midpoint when R = 1);
   - `E_c[17] = E_c[9]`: an exact duplicate within a tile;
   - `E_c[K/2 + 7] = E_c[11]` with dimension 0 moved by one code: a near tie across tiles.
5. Feeds: `integers(-64, 64, (iterations, 16, 16))`, distinct per iteration (`per_iteration=True` in
   `tests/helpers.py:161-200`).

The codebook depends only on the seed and K. The control and split configurations draw their own codebooks after
step 1.

### 3.4 Configurations

The quantizer's per-tile memory follows the current Dense rules:

- the reduction pads to `2 * microtile_k`, so D = 8 pads to `D_pad = 16` (`src/aie4ml/op_impls/families/matmul/resolver.py:344`);
- a tile's weights must fit one 16 KB bank (`dense_bias_relu.cpp:12-14`; `resolver.py:228-240`; `aie_devices.json` `BankMemBytes`);
- the bias sits in the stack bank with 1536 B reserved (`base.py:71-75`).

So one tile holds at most 1024 codewords.

| Config | K | Directive on `vq` | Tiles | Weights per tile | Bias per tile | Key bits |
| --- | --- | --- | --- | --- | --- | --- |
| **control** | 512 | `parallelism: {cas_num: 1, cas_length: 1}` | 1 distance tile | 8 KB | 2 KB | 17 + 9 = 26 (worst case 28) |
| **split** | 2048 | `parallelism: {cas_num: 2, cas_length: 1, contract: inner}` | 2 distance + 2 reducer | 16 KB, one full bank | 4 KB | 17 + 11 = 28 (worst case 30) |
| deep (optional, Stage 1c) | 4096 | `cas_num: 4` | 4 + 4, all 4 VEK385 rows | 16 KB | 4 KB | 17 + 12 = 29 (worst case 31) |

Both parts are run: VEK280, platform `xilinx_vek280_base_202610_1` as in `tests/helpers.py:15`, and VEK385,
`xc2ve3858-ssva2112-2MP-e-S` as in `tests/ops/test_dense_pool.py:35`.

Use microtile **(4, 8, 8)** on both parts, pinned with a `microtiling` directive
(`{microtile_m: 4, microtile_k: 8, microtile_n: 8}`) next to each configuration's parallelism. It is in both parts'
option lists (`common.py:31`, `:39`), but the resolver would not choose it on both by itself: its default is the first
option, which is (8, 8, 8) on AIE-MLv2, and its `fewest_rows` rule picks (2, 8, 8) on AIE-ML (`resolver.py:184-188`).
(4, 8, 8) keeps the running-minimum vector at 32 lanes (§12, R8). B = 16 is then four row microtiles, so no rows are
padded.

Iterations: 16 on x86sim (256 tokens) and 4 on aiesim.

### 3.5 Why "split" cannot quietly become intra-tile

- **Memory.** 2048 codewords x 16 B is 32 KB of weights: two banks. The resolver refuses `cas_num = 1`
  (`resolver.py:239-240`). The directive is a second guard.
- **Assertion A3** (§10), on the resolved ExecutionIR before simulating: `cas_num == 2`, and the column variant is
  selected.
- **Coverage.** The reference winners must fall in every tile, at least 5 % each. In the numpy model the split was
  2100/1996 of 4096 tokens. The cross-tile duplicate must resolve to the lower index.

### 3.6 Supplementary quantizer-only model (stress only)

`z_q int8 (16,8) -> vq -> ArgMin`, with z as a graph input. It feeds engineered z codes (all-corner vectors,
`z_c = 2*E_c[j]` for chosen codewords j) and a full-range codebook (`E_c ∈ [-127, 127]`) to drive the keys to their
worst-case magnitude. It is not "the full path", so it supplements rather than replaces §3.1.

---

## 4. From distance to an exact integer key

### 4.1 The quantizer is a Dense with bias, exactly

Write `z = z_c * 2^-fz` and `e_j = E_c[j] * 2^-fe`. Since `||z||^2` does not depend on j,

```
argmin_j ||z - e_j||^2 = argmin_j ( ||e_j||^2 - 2 z.e_j + C )        for any constant C.
```

That is a Dense with weight `W[:, j] = -2 e_j` and bias `b_j = ||e_j||^2 + C`.

Quantize W at `fw = fe - 1`. Its codes are then `-E_cᵀ`, which are int8 as long as no codebook code is -128.

The accumulator then holds, in units of `2^-(fz+fw)`, with `C_c = C * 2^(fz+fw)`:

```
acc_j = -z_c . E_c[j]  +  ||E_c[j]||^2 * 2^(fz - fe - 1)  +  C_c
```

The bias term is an integer for every codebook **iff `fz >= fe + 1`**. With `fz = fe + 1`:

```
acc_j = ||E_c[j]||^2 - z_c . E_c[j] + C_c  =  2^(2 fe) (||z - e_j||^2 - ||z||^2) + C_c
```

This is an exact integer, and its argmin is exactly the argmin of the true distance. The factor 2 of `-2 z.e_j` is
absorbed by the scales: `z_c` carries one more fractional bit than `E_c`. From here on this value is called the
**distance key** `d_j = acc_j`, in accumulator LSBs, and `d[t, j]` for token t.

- If a model has `fz < fe + 1`, upcast z to int16 at frac `fe + 1`. That shift is lossless, and int16 x int8 runs in
  acc32 on both generations (`common.py:32,40`; `precision.py:109-110`). int8 x int16 is refused by the plumbing
  (`precision.py:173-177`), and int16 x int16 has the AIE-MLv2 accumulator problem in
  `docs/issue_int16_dense_accumulator.md`.
- The bias is quantized at `frac(lhs) + frac(rhs)` (`dense.py:243-253`). The toy's bias is exact at frac 8 by
  construction. The variant must **check** exactness rather than round silently (§9.4).

### 4.2 Range and offset

Let Z bound `|z_c|` (128 for int8) and Q bound `|E_c|`. For each dimension i, completing the square gives
`E_c[j,i]^2 - z_c[i] E_c[j,i] = (E_c[j,i] - z_c[i]/2)^2 - z_c[i]^2/4 >= -z_c[i]^2/4`, so
`d_j - C_c >= -D Z^2/4` for any codebook.

Choose **`C_c = D Z^2 / 4`**, which is 32768 for D = 8 and int8 z. Every key is then non-negative, and

```
0 <= d_j <= D (Q + Z/2)^2          (tight: E_c[j,i] = Q, z_c[i] = -Z for every i)
```

The compile-time check (§9.4) computes the exact range from the actual codebook instead. The z box is separable per
dimension, so for each codeword it is a sum over dimensions of a per-dimension maximum (and minimum) over
`z_c[i] ∈ [-Z, Z-1]`, in O(K D).

| Codebook | Bound | Actual value | Bits needed |
| --- | --- | --- | --- |
| toy, codes in [-64, 63] | exact box maximum | 130560 | 17 |
| any int8 codebook, Q = 127 | `D (Q + Z/2)^2 = 8 * 191^2` | 291848 | 19 |

### 4.3 Packed key and the bit budget

```
key_j = (d_j << L) + g_j,   L = ceil(log2 K_pad),   g_j = global codeword index < 2^L
```

`min` over keys is an exact argmin with first-index tie-breaking: equal `d` compares on `g`. It is associative, so
any reduction order gives the same answer. The index is `key & (2^L - 1)`.

Keys are non-negative int32 values compared as signed int32 (`aie::min`, §7.5), so the sign bit is unusable:

```
b_key = ceil( log2( D (Q + Z/2)^2 + 1 ) ) + ceil( log2 K_pad )  <=  31
```

For symmetric operands of `n_bits` bits, `Q + Z/2 = 3*2^(n_bits-2) - 1`, so with int8 operands
`b_key ≈ ceil(log2 D + 15.155) + ceil(log2 K_pad)`. Equivalently, `K_max = 2^(31 - ceil(log2(36481 D + 1)))`.

| D | K | L | Distance bits (int8 worst case) | Key bits | Fits int32? |
| --- | --- | --- | --- | --- | --- |
| 8 | 512 (toy control) | 9 | 19 | 28 | yes (toy codebook: 26) |
| 8 | 2048 (toy split) | 11 | 19 | 30 | yes (toy codebook: 28) |
| 8 | **4096** | 12 | 19 | **31** | **yes, with zero headroom** |
| 8 | **16384** | 14 | 19 | **33** | **no: 2 bits over a non-negative int32** |
| 4 | 8192 | 13 | 18 | 31 | yes (K_max at D = 4) |
| 16 | 4096 | 12 | 20 | 32 | no (K_max = 2048 at D = 16) |

**Where it stops fitting:** at D = 8 with int8 operands, any K above 4096.

Two more constraints:

- **Padded codeword lanes.** When `R * N_slice > K`, the padded lanes carry the bias `2^(31-L) - 1`, so they lose
  every comparison. This needs `d_max <= 2^(31-L) - 2`, a strict margin of one.
- **Unsigned keys.** uint32 keys would buy one bit: K = 16384 would then be 1 bit over instead of 2. `aie::min`
  compares uint32 as unsigned. The implementation passes the element's signedness to the instruction
  (`$AIET/include/aie_api/detail/aie2/max_min.hpp:154`), and probe P0-d confirmed it in x86sim on both parts (§13).
  Building the key in uint32 needs an unsigned shift, which was not probed: the int32 `upshift` saturates at
  `2^31 - 1`.

### 4.4 Options beyond the budget (K = 16384, D = 8)

In order of preference:

1. **The real codebook's range.** A trained codebook rarely spans int8. The toy-like range [-64, 63] needs 17 + 14 = 31 bits, which fits. Decide at compile time from the actual weights.
2. **A range constraint in quantization-aware training.** With `|E_c| <= 63`, `D (63 + 64)^2 = 129032` needs 17 bits, so 31 in all.
3. **(distance, index) pairs instead of packed keys.** The cascade then carries 8 tokens per word instead of 16, and each step uses `lt`/`select` (`aie.hpp:1388`, `:1900`). This is exact with no range limit, but ties must be broken explicitly, by an index comparison or by assigning bases in chain order.
4. **Drop s low bits of d.** This is lossy, but bounded: the regret is at most `2^s`, and the §10 assertion checks it.

---

## 5. Where the argmin runs: on the accumulator, fused

The Dense kernel requantizes on store: `C.to_vector<result_t>(SHIFT)`, a shift-round-saturate
(`src/aie4ml/templates/nnet_utils/dense_bias_relu/dense_bias_relu.cpp:169-178`). An argmin reading the Dense's
output tensor therefore sees `round(d / 2^s)` clipped to the output type. That has two consequences:

- **Rounding merges distances.** Codewords whose distances fall in the same rounded code tie, and the tie goes to
  the lowest index, not the nearest codeword. The regret is at most one step `2^s`, by the round-to-nearest bound
  derived in §10.
- **Saturation removes the bound.** If the true minimum saturates, the choice is arbitrary.

The numpy model (Appendix A) used K = 2048, R = 2 and 4096 random tokens:

| Shift s | Agreement, toy codebook (±64) | Agreement, full-range codebook (±127) | Regret within one step? |
| --- | --- | --- | --- |
| 8 | 0.915 | 0.845 | Yes, except on saturated minima (0.15 % and 12.8 % of tokens), where the maximum regret reaches 8384 and 119830 acc LSBs |
| 10 | 0.688 | 0.866 | Yes |
| 12 | 0.288 | 0.561 | Yes |

The distances span 2^17 to 2^19 acc LSBs. Fitting them into int8 without saturating needs `s >= 10..12`, where
agreement is 29 to 87 %.

**Running on the accumulator before the shift is exact** (§4.1). On both ML generations the conversion involves no
shift-round-saturate: an acc32 to int32 `to_vector` is implemented as a cast, `(v16int32) acc`, that ignores the
shift (`$AIET/include/aie_api/detail/aie2/accum.hpp:958-963` for arch 20; `.../detail/aie2p/accum.hpp:1220-1225` for
arch 21 and 22, selected at `$AIET/include/aie_api/accum.hpp:24-30`). At most it costs a move between register files.

**What that implies:**

1. **Fuse.** The only place the exact acc32 exists is the Dense epilogue, so the argmin becomes a Dense fusion, as
   the pool is (`dense.py:375-409`; `dense_pool.cpp`). The Dense's distance tensor disappears from the graph.
2. **A separate op would be exact only if the Dense wrote int32 at shift 0,** that is with output frac equal to the
   acc frac. That costs 4 bytes per distance: 64 KB per tile per 16-token batch at `N_slice = 1024`, four banks. The
   resolver's output bank check refuses it (`resolver.py:228-240`), and transport would move K/R times more data.
   So it is ruled out except as a debugging aid at tiny sizes.
3. **Fusion also shrinks the hand-over.** Each tile writes B partial keys (64 bytes per batch) instead of
   `B * N_slice` distances.
4. **Semantics for the real model.** If an exported graph puts a QDQ on the distances before ArgMin, its ONNX
   reference *is* the requantized argmin, and the exact AIE result will legitimately disagree on near-ties. The
   fusion should then refuse by default, naming the layer, unless a directive accepts accumulator semantics. Open
   item §12, R6.

---

## 6. Index ↔ lane mapping

Notation (a subset of §1):

| Symbol | Meaning |
| --- | --- |
| c ∈ [0, R) | chain; distance tile on row `anchor + c` (`dense_bias_relu_graph.h:95`) |
| `N_slice` | codewords per tile, `tile_inner_rhs` |
| (M, K_m, N) | the microtile |
| u ∈ [0, N_slice/N) | column tile |
| `band` ∈ [0, B_pad/M) | row band |
| l ∈ [0, M N) | lane of one microtile result |

**Facts.**

1. **Lanes are row-major within a microtile:** `(m, n) = (l div N, l mod N)`. The API docs say "AI Engine matrices are
   usually arranged in row-major order" and "Result C will be arranged in tiles of 2 rows by 4 columns"
   (`APIDOC/group__group__mmul_html.md:87-99`), and that an mmul's data is "initialized from the given accumulator in
   row-major order" (`:780`).
2. **Column tile u reads weight block u and bias block u**, slice-local columns `u N + n`
   (`dense_bias_relu.cpp:99-100`, `:125-126`).
3. **Chain c owns global columns `[c N_slice, (c+1) N_slice)`**, as the packers lay them out (`dense.py:321-323`).
4. **Outputs are stored microtile-major,** by row band, then column tile, then M×N (`dense_bias_relu.cpp:92-100`,
   `:175-178`; staging `src/aie4ml/op_impls/families/matmul/common.py:137-155`). So *neither the lane nor the buffer
   position is the codeword index.*

Therefore

```
g(c, u, l) = c*N_slice + u*N + (l mod N)          token t = band * M + (l div N)
```

**Building the constant index vector.** aie_api has no iota (no `iota`, `make_iota` or `ramp` in `aie.hpp`), so the
lanes come from a ROM:

- Each chain gets a per-chain ROM `LANES_c[l] = c*N_slice + (l mod N)` of `M*N` int32 values: 128 B at (4, 8, 8). It is
  packed host-side and wired like the bias, as a `'1d'` ROM artifact per chain (`base.py:129-143`).
- The kernel loads it once (`aie::load_v`, `aie.hpp:572-574`).
- Column tile u uses `aie::add(LANES_c, u*N)` (`aie.hpp:3752-3754`), or a running vector incremented by N.
- The per-tile base offset `c*N_slice` is folded into `LANES_c`, which makes every key's low bits a **global** index. The
  minimum across tiles then needs no rebasing, and first-index tie-breaking holds across tiles. The numpy model never
  let the cross-tile duplicate win (Appendix A).

**The bug, and the assertions that catch it.** Using `u*N + l`, or dropping `c*N_slice`, yields in-range indices: they
look plausible. In the numpy model that gave 6 to 25 % agreement with every index below K.

| Assertion | Where | What it checks |
| --- | --- | --- |
| **A1 `check_argmin_lanes`** | host side, in the variant's `pack()`, before any build | Pack `np.arange(R*N_slice)` with the **bias packer** (`pack_vector_by_n_slice`). For every c, u and l, assert `LANES_c[l] + u*N == packed[c][u*N + (l mod N)]`. This ties the index to the lane layout the bias already uses, which is bit-exact in today's Dense tests. A lane table that drifts from the weights fails before simulation. |
| **A2 `assert_assigned_distance_is_min`** | test side | For every token t, `d_int[t, idx_aie[t]] == min_j d_int[t, j]`, with `d_int` computed in int64 from the z codes the AIE itself produced. In the model it flagged 75 to 94 % of tokens of the buggy kernel; exact agreement (§10) fails the run outright. |

---

## 7. Kernels and graph for topology B

### 7.1 Roles

- **Distance tile `kk[c]`** (column 0, row c):
  - the existing two-row-block Dense loop (`dense_tile`, `dense_bias_relu.cpp:69-182`) with a new epilogue;
  - writes B partial keys (int32) into its own memory, in the ping and pong banks (0, 3).
- **Reducer `rr[c]`** (column 1, row c):
  - reads `kk[c]`'s keys from its West neighbour's memory;
  - takes the running minima from the North cascade and writes the South cascade;
  - the top reducer `rr[R-1]` has no input cascade; the bottom one `rr[0]` writes indices to its own memory, which
    transport takes out.
- **Control variant:** one tile does both: epilogue, per-token reduction and index extraction.

### 7.2 Distance-tile epilogue (sketch, not compiled)

One row band is shown. `dense_tile` interleaves two row bands and two column tiles per step.

```cpp
// MMUL = aie::mmul<M, K_m, N, int8, int8, acc32>, as dense_bias_relu.cpp:88; accumulators seeded with the bias.
aie::vector<int32, M * N> run = aie::broadcast<int32, M * N>(0x7fffffff);
aie::vector<int32, M * N> g_idx = aie::load_v<M * N>(lanes);                   // LANES_c, per-chain ROM
for (unsigned u = 0; u < N_SLICE / N; u += 2) {
  // C0, C1 = column tiles u and u+1 of this row band, accumulated over D_pad exactly as dense_tile does
  auto k0 = aie::add(aie::upshift(C0.template to_vector<int32>(), KEY_SHIFT), g_idx);
  auto k1 = aie::add(aie::upshift(C1.template to_vector<int32>(), KEY_SHIFT), aie::add(g_idx, N));
  run = aie::min(run, aie::min(k0, k1));
  g_idx = aie::add(g_idx, 2 * N);
}
for (int m = 0; m < M; ++m)                                                      // one partial key per token
  partial[band * M + m] = aie::reduce_min(run.template extract<N>(m));
```

The control variant ends with `index[t] = key & INDEX_MASK` instead.

Per 16 distances the epilogue costs about five operations, not three. On int32, `aie::upshift` is an accumulator
round trip: it loads the vector into an accumulator with the shift, then converts back with a shift-round-saturate
(`$AIET/include/aie_api/detail/aie2/shift.hpp:90-109`, used on arch 20, 21 and 22). The accumulator is 64-bit, the
default tag for int32 (`$AIET/include/aie_api/detail/accum.hpp:330,341-342`). So the count is: the cast (§5), the
round trip's two conversions, the `add` and the `min`.

The MACs cost 16 per distance. Which work bounds a tile depends on how the core issues these operations, and the
sources consulted do not say (§12, R7).

Because the round trip saturates, a key that overflowed would clamp to `INT32_MAX`, and adding the index would then
overflow again. Either way the key is wrong. The bit-budget check of §9.4 is therefore a correctness requirement, not
a tuning one.

The saturation depends on the core's mode register. Probe P0-d (§13) showed that `upshift` saturates with
`saturation_mode::saturate` and wraps with `saturation_mode::none`. The epilogue should set the mode explicitly, as
today's Dense does from its config. Either way, an overflowing key is wrong.

### 7.3 Reducer kernels (sketch, not compiled)

One cascade word carries 16 keys (512 bits of int32).

```cpp
void reduce_top(input_buffer<int32>& part, output_cascade<int32>* south) {
  const int32* p = part.data();
  for (unsigned v = 0; v < B_PAD / 16; ++v) writeincr(south, aie::load_v<16>(p + 16 * v));
}
void reduce_mid(input_buffer<int32>& part, input_cascade<int32>* north, output_cascade<int32>* south) {
  const int32* p = part.data();
  for (unsigned v = 0; v < B_PAD / 16; ++v)
    writeincr(south, aie::min(aie::load_v<16>(p + 16 * v), readincr_v<16>(north)));
}
void reduce_bottom(input_buffer<int32>& part, input_cascade<int32>* north, output_buffer<int32>& index) {
  const int32* p = part.data();
  int32* o = index.data();
  for (unsigned v = 0; v < B_PAD / 16; ++v)
    aie::store_v(o + 16 * v, aie::bit_and(INDEX_MASK, aie::min(aie::load_v<16>(p + 16 * v), readincr_v<16>(north))));
}
```

### 7.4 ADF graph (sketch, not compiled; constructs as in `dense_bias_relu_graph.h`)

```cpp
for (int c = 0; c < R; ++c) {
  adf::location<adf::kernel>(kk[c]) = adf::tile(COL, ROW + c);
  adf::location<adf::kernel>(rr[c]) = adf::tile(COL + 1, ROW + c);
  connect<>(kk[c].out[0], rr[c].in[0]);
  dimensions(kk[c].out[0]) = {B_PAD};
  adf::location<adf::buffer>(kk[c].out[0]) = {adf::bank(COL, ROW + c, 0), adf::bank(COL, ROW + c, 3)};  // reducer reads West
}
for (int c = R - 1; c > 0; --c) connect<cascade>(rr[c].out[0], rr[c - 1].in[1]);                    // North -> South
connect<>(rr[0].out[0], out1[0]);
dimensions(rr[0].out[0]) = {B_PAD};
```

The input stays as today's inner contract: one LHS port multicast to every chain, each kernel's input buffer pinned
in its West neighbour (`base.py:61-68`, `:90-111`). Weights and bias stay pinned as in
`dense_bias_relu_graph.h:103-109`.

### 7.5 Every `aie::` and `adf::` symbol used, with its declaration

All paths are under `$AIET/include/`.

| Symbol | Declaration | Notes |
| --- | --- | --- |
| `aie::mmul<M, K_m, N, TypeA, TypeB, AccumTag>` | `aie_api/aie.hpp:6311-6319` | used as in `dense_bias_relu.cpp:88` |
| `aie::vector<T, Elems>` | `aie_api/aie_types.hpp:127-128` (declaration), `aie_api/vector.hpp:73-74` (definition) | |
| `aie::mmul<...>::to_vector<int32>()` | `aie_api/aie.hpp:6467-6469` | acc32 to int32 is a cast that ignores the shift: `detail/aie2/accum.hpp:958-963` (arch 20), `detail/aie2p/accum.hpp:1220-1225` (arch 21, 22) |
| `aie::upshift(v, shift)` | `aie_api/aie.hpp:4083` | `max_shift = 59` on arch 20/21/22 (`aie_api/detail/shift.hpp:23-25`); 32-bit implementation `detail/aie2/shift.hpp:114`, used for 20/21/22 (`detail/shift.hpp:84-86`). It is a round trip through a 64-bit accumulator, ending in a saturating conversion (`detail/aie2/shift.hpp:90-109`; `detail/accum.hpp:330,341-342`). |
| `aie::add(v1, v2)`, `aie::add(v, a)` | `aie_api/aie.hpp:3646-3648`, `:3752-3754` | |
| `aie::min(v1, v2)` | `aie_api/aie.hpp:2204` | 32-bit implementation `detail/aie2/max_min.hpp:208-209`, used for 20/21/22 (`detail/max_min.hpp:253-258`) |
| `aie::reduce_min(v)` | `aie_api/aie.hpp:2338-2340` | 32-bit implementation `detail/aie2/max_min_reduce.hpp:115` |
| `aie::bit_and(a, v)` | `aie_api/aie.hpp:3465` | |
| `aie::broadcast<T, Elems>(a)` | `aie_api/aie.hpp:1100-1102` | |
| `aie::load_v<Elems>(p)`, `aie::store_v(p, v)` | `aie_api/aie.hpp:572-574`, `:728-731` | |
| `aie::vector::extract<Elems>(idx)` | `aie_api/vector.hpp:438` | |
| `aie::lt`, `aie::select` | `aie_api/aie.hpp:1388`, `:1900` | only for the pair format of §4.4 |
| `readincr_v<Elems>(input_cascade<T>*)` returning a vector | `aie_api/adf/stream.hpp:713` | 512-bit word (`:401`) |
| `writeincr(output_cascade<T>*, const aie::vector<T,Elems>&)` | `aie_api/adf/stream.hpp:690` | |
| `input_cascade<int32>`, `output_cascade<int32>` | `adf/stream/me/structs.h:156,162` / `:190,196` | |
| `input_buffer<T>`, `output_buffer<T>` | `adf/io_buffer/io_buffer_types.h:138`, `:178` | |
| `.data()` on those buffers | `adf/io_buffer/io_buffer_main.h:146` | |
| `adf::connect<>`, `adf::cascade` | `adf/new_frontend/adf.h:413-435`; `types.h:289-291` | |
| `adf::location<adf::kernel>`, `adf::location<adf::buffer>` | `adf/new_frontend/adf.h:627-628`, `:636-640` | ping/pong assignment `:620` |
| `adf::tile(col, row)`, `adf::bank(col, row, id)` | `adf/new_frontend/adf.h:663`, `:672` | |
| `dimensions(port)` | `adf/new_frontend/adf.h:609-610` | |
| `kernel::create_object<T>()` | `adf/new_frontend/adf.h:257` | |

### 7.6 Capacity per tile, and what K = 4096 and 16384 need

Under the current Dense rules a tile holds 1024 codewords (§3.4). The number of chains is capped at
`rows - row_start` (`resolver.py:268-271`): 4 on VEK385 and 8 on VEK280.

| K | Tiles (`D_pad = 16`) | VEK385 (4 rows) | VEK280 (8 rows) | With `D_pad = 8` (2048 per tile) |
| --- | --- | --- | --- | --- |
| 4096 | 4 | one column of 4 | one column of 4 | 2 tiles |
| 16384 | 16 | **4 per row**: a 2-D R×C layout | 2 per row | 8 tiles: one column on VEK280; 2 per row on VEK385 |

A 2-D layout, more than one distance tile per row, needs a row **min-chain** West-to-East. Each distance tile takes
the running keys from the West, combines them with its own, and passes them East. The row's last tile writes them for
the reducer. These are horizontal chains only (§2.4).

Phase 1 does not implement them. Two alternatives reduce the tile count instead:

- drop the `2*microtile_k` padding for the argmin kernel, since D = 8 is one K microtile;
- let a tile's weights span more than one bank, roughly 4096 codewords at 12 bytes each. This lifts aie4ml's
  one-bank rule, and ADF's placement of a 32 KB constant across banks was not verified.

Both are open (§12, R9).

---

## 8. Pipeline skew

**Units.** One reducer step moves one cascade word of 16 keys (§2.3). Reducers are counted from the top: r = 0 is
`rr[R-1]` and the bottom reducer `rr[0]` has r = R-1, so reducer r is `rr[R-1-r]`.

**Skew.** Reducer r consumes word v at step `v + r`: one hop per reducer, with 2+2 words of FIFO per link (§2.5).
All rows run in lockstep, because they read the same multicast input and do identical work. So while reducer r
consumes word v, its row has produced up to word `v + r` and is writing `v + r + 1`.

**Where the r words of skew are held:** in reducer r's input buffer. That buffer is the distance tile's output
`kk[c].out[0]`, pinned in the distance tile's own memory and read in place by the reducer as its West neighbour
(§7.4). It is an ordinary ADF buffer: ping-pong by default (`UG1603:10679-10680`). Locks are taken per kernel
iteration; a kernel starts only when all its buffers are acquired (`UG1603:9037-9040`) and an input is complete
before it starts (`UG1603:8764-8767`).

**Depth constant.** For hand-over synchronized per word, stall-free needs

```
SKEW_DEPTH(r) = r + 2 cascade words = (r + 2) * 16 keys
```

that is, r words of skew, the word being consumed and the word being written. At the bottom it is `(R + 1) * 16`.

**What ADF actually provides.** Hand-over is per batch: ping and pong of B keys each. Skew within a batch costs
nothing, because the whole batch is present when the reducer starts. Across batches the second buffer is the
look-ahead. The distance tile feeding reducer r stalls only if reducer r still holds a batch when the tile finishes the next
one:

```
stall-free  <=>  T_mm(B) >= (B/16 + r + 1) * tau
```

Here `T_mm(B)` is the distance tile's time per batch and tau the reducer step time.

- A rate-independent sufficient condition is `B >= (r + 1) * 16`, since ping-pong then contains `SKEW_DEPTH`.
- **Toy numbers.** B = 16 and R = 2, so r ≤ 1. `T_mm(16)` is at least `16*16*1024 / 256 = 1024` cycles on AIE-ML
  (512 on AIE-MLv2) of MACs alone, before the epilogue. The condition needs `3*tau <= T_mm`. tau is unmeasured (P0),
  but a load, a min and a cascade write should be far below 300 cycles, so the margin is over 10x.

**Conclusion.** No circular buffer beyond the ADF ping-pong pair is needed at these sizes.

- The variant records `SKEW_DEPTH = R + 1` words.
- It accepts `B >= R*16` unconditionally. Otherwise it relies on the rate condition, using the estimate.
- Stage 1c measures stalls from aiesim traces (cascade stalls `CASCADE_STALL_SCD/MCD` and lock stalls) at B = 16
  and 64.

**Deadlock check.**

- Reducer r-1, the one above, blocks on a full FIFO only while reducer r waits for its own batch.
- That batch comes from the distance tile feeding reducer r, which needs only its input (multicast, already
  present) and the output buffer from two batches earlier, which reducer r released already.
- No cycle forms.

The same buffer-plus-cascade pairing on a single kernel pair, which the compiler's lint flags (§2.3), does not occur.

---

## 9. Where it lands in the registry and the pipeline

### 9.1 Frontend

New handler `@onnx_handler('ArgMin')`, registered in the import list of
`src/aie4ml/frontends/onnx/handlers/__init__.py`. Today there is none, nor for ArgMax, ReduceMin or TopK.

- **Refuse**, naming the layer:
  - `select_last_index = 1`. The schema default is the first index; onnx 1.17.0, ArgMin since opset 13.
  - An axis other than the last. Note that ONNX's default axis is 0.
- **Emit** op `argmin` with metadata `{axis, keepdims}`.
- **Index precision** is `QuantIntent(width=32, frac=0, signed=True, ...)`.
  - The ONNX output is int64, which the plumbing cannot store (§9.7), so it is narrowed explicitly. That is safe,
    since K < 2^31.
  - Rounding and saturation are inert: no arithmetic produces the index.

### 9.2 Fusion

| What | Where | Change |
| --- | --- | --- |
| Fusion vocabulary | `src/aie4ml/op_impls/family_registry.py:16-18` | Add `'argmin'` to `FUSIONS`; `register_variant` checks declared fusions against it (`registry.py:37-39`). |
| Attribute | `src/aie4ml/ir/attributes.py` | `FusedArgmin(axis: int)`: frozen and self-checking, like `FusedPool` (`:26-43`). |
| Pass | `src/aie4ml/passes/fuse_ops.py` | `FuseOps` gains a branch for `argmin` modelled on `_fuse_pool` (`:71-103`), described below. |

The `_fuse_argmin` branch:

- requires `fuses(producer, 'argmin')`, a sole consumer, and no directives on the argmin node;
- refuses a producer with a fused ReLU, pool or output view;
- ignores an `output_scale`: it is a positive power of two (`precision.py:204-219`) and does not change an argmin;
- **refuses if the distance tensor carries a QuantIntent**, unless a directive accepts accumulator semantics (§5,
  point 4);
- sets the attribute and contracts the node (`ir/graph.py:128-149`), so the Dense writes the index tensor.

No new pass is needed. `FuseOps` already runs before `Resolve` (`src/aie4ml/pipeline.py:30-34`). That matters:
until it runs, the Gemm output has no precision (`handlers/matmul.py:51`), and resolution would refuse it
(`precision.py:159-160`).

### 9.3 The shared GEMM plumbing

These must learn about a fused argmin:

| Function | Today | Change |
| --- | --- | --- |
| `matmul_dims` (`resolver.py:76-85`) | The GEMM's output width comes from the output's last axis | Take it from the weight's columns when `fused_argmin` is set, because the output now has one column. `macs` (`:513-516`) follows. |
| `_tile_bank_usage` / `_parallelism_candidate` (`:92-117`, `:192-253`) | output bytes = rows × `N_slice` × width | Parameterize the bytes per output row: 4 for keys or indices. |
| `_build_matmul_io_views` (`:374-446`) | microtiled output view | Build the index tensor's view as linear, inner 1, rows padded to whole steps, no microtile. |
| `DenseFamilyResolver.validate_structure` (`:537-539`) | rank and pool checks | Add `_validate_dense_argmin`: last axis only; no pool, ReLU or output view; output `(rows, 1)` or `(rows,)`. |

### 9.4 Variants

Both variants live in the `dense` family, in `src/aie4ml/op_impls/families/matmul/`.

| | `dense.b.argmin.tile.v1` (control) | `dense.b.argmin.column.v1` (topology B) |
| --- | --- | --- |
| `matches` | `fused_argmin`; contract `inner`; `cas_num == 1`; `cas_length == 1`; lhs and rhs int8 (`bitwidths_supported`, `common.py:75-87`); the part has a vertical cascade (§9.6) | same, but `cas_num >= 2` |
| `plevel` | 21 | 20 |
| `supported_fusions` | `{bias, argmin, output_scale}` | same |
| `supported_directives` | `{parallelism, microtiling}` | same |
| `build_ports` | in: `PortBinding('in1', 1, buffer, (('kk[0].in[0]',),))`; out: `('out1', 1, buffer, (('kk[0].out[0]',),))` | in: one port multicast, `(tuple(f'kk[{c}].in[0]' for c in range(R)),)`, as Dense's inner contract (`dense.py:293-296`); out: `('out1', 1, buffer, (('rr[0].out[0]',),))` |
| `describe_input_staging` | `describe_inner_lhs_staging` (`common.py:115-134`) | same |
| `describe_output_staging` | `describe_partition_staging(view, port, 'write', 'outer')` (`tensor_view.py:386`) on the linear index view: microtile None selects the linear branch (`:418-422`) | same |
| `output_staging_contract` | `'outer'` | `'outer'` |
| `buffer_locations` | in at (-1, 0), read by (0, 0); out at (0, 0); banks (0, 3) | in at (-1, c), read by (0, c) for each c; out at (1, 0), the bottom reducer's tile. Distance-to-reducer buffers are internal and pinned in the graph header. |
| `work()` | `B_pad * D_pad * N_slice` | same per distance tile |
| footprint | 1 × 1 | `(cas_length + 1) × R` |

Why `plevel`: the two variants never match together, since `cas_num` separates them. Capability filtering already
drops every plain Dense variant, because none declares `argmin` (`family_registry.py:120-121`). The values only
document precedence. A tie between matching variants would raise (`family_registry.py:134-138`).

Why override `work()`: the base version multiplies by the output's last axis (`dense.py:77-79`), which is 1 for an
index. It would under-report K/R-fold. `work()` counts MACs only; the epilogue term is to be added once Stage 1
measures it (§12, R7).

Other members:

- **`resolve`.** Reuse `_resolve_tile_cfg` and `_resolve_parallelism` with the changes in §9.3. Default the
  microtile to (4, 8, 8) when no `microtiling` directive is given; `fewest_rows` would pick (2, 8, 8) on AIE-ML (§3.4). Do not derive a requantization shift from the index precision: frac 0 would give
  `shift = frac(lhs) + frac(rhs)` (`precision.py:129-137`), which is meaningless here. The epilogue runs at shift 0.
- **`validate_config`.** Refuse, naming the layer, when any of these fail:
  - the bit budget of §4.3, computed from the actual codebook and the input's range;
  - exactness: the bias must be exactly representable at the accumulator frac, never rounded;
  - the index must have frac 0 and width 16 or 32;
  - `cas_length == 1` (Phase 1).
- **`pack` / `get_artifacts`.** Weights as Dense inner (`dense.py:329-340`). Bias with pad lanes at `2^(31-L) - 1`.
  `LANES_c` per chain. Assertion A1. ROM artifacts: weights `'2d'`, bias and lanes `'1d'` (`base.py:129-143`).
- **Templates.** `templates/firmware/variants/dense_argmin/parameters.h.jinja` must exist before registration
  (`registry.py:40-46`). Kernels go in `templates/nnet_utils/dense_argmin/`.

### 9.5 Placement, transport, estimate

- **Footprint.** Add `OpImplVariant.footprint(node, config)`, defaulting to `(cas_length, cas_num)`, and use it in
  `instance_rect`, which hard-codes those today (`src/aie4ml/passes/placement.py:425-436`). Inputs arrive on the
  west column and outputs leave the east one (`placement.py:29-30`), which topology B satisfies.
- **Estimate.** `kernel_cycles` adds `(cas_length - 1) * CASCADE_HOP_CYCLES` (`estimate.py:39`). Add the reducer
  chain's `R - 1` hops through a variant hook. The constant 30 comes from a conv (`estimate.py:19`); P0 measures the
  reducer hop.
- **Transport.** Only `in1` and `out1` are visible to transport. The internal hand-over is pinned in the graph and
  never planned. Stage 2 must confirm that `VerifyPhysicalPlan` and `MaterializeMemoryPlan` leave it alone (R11).

### 9.6 Device catalog

Add a key `CascadeVertical`, read with `require()` like every other key (`ir/context.py:91-94`), so a missing key
fails at configuration time.

- `true` for AIE-ML and AIE-MLV2 (§2.2).
- `false` for AIE: no admissible source covers first-generation vertical cascades, because the first-generation
  documents are excluded. So refuse there rather than assume.

The variants test the key, not the generation string. Today `REGISTER_TRANSPOSE` tests the generation
(`common.py:52,57`); either pattern exists in the code.

### 9.7 Does the IR and precision plumbing accept an int32 index with no real quantization? **Yes, with two caveats.**

| Question | Evidence | Answer |
| --- | --- | --- |
| Can a tensor carry it? | `TensorVar.precision: Optional[PrecisionIntent]` (`ir/graph.py:28`); `QuantIntent(width, frac, signed, rounding, saturation)` (`aie_types.py:26-32`); formats include int16, uint16, int32, uint32 (`aie_types.py:41-56`) | Yes: width 32, frac 0. "No meaningful quantization" is frac 0, a scale of 1. |
| Does storage resolution accept it? | `resolve_exact_storage_dtype` allows widths 4, 8, 16, 32 (`precision.py:65-72`); larger widths raise (`precision.py:39-46`) | int32 and int16 yes. **ONNX's int64 no**, so the handler narrows it (§9.1). |
| Is "int8 in and out" a framework rule? | `RowWiseVariantBase` has no `matches` (`op_impls/row_wise.py:13-39`). LayerNorm's requires signed 8-bit in **and** out (`families/layernorm/layer_norm.py:77-85`). Softmax's requires int8 in only (`families/softmax/softmax.py:82-91`). Dispatch filters by ports, fusions and `matches` only (`family_registry.py:103-138`). | No: per variant. The argmin lands in the Dense family, whose `matches` constrains lhs and rhs only. |
| Does Dense resolution trip on it? | Requires output precision (`precision.py:159-160`); the shift formula (`precision.py:129-137`) | It resolves; the shift is meaningless and the variant ignores it (§9.4). |
| Simulation I/O? | Port dtype from the plan (`simulation.py:84-110`); inputs written at `plio_width / width` values per line (`:164-176`); outputs parsed as integers (`:306-316`) and dequantized by `ldexp(x, -frac)` (`:213-217`) | Generic: an int32 index of frac 0 round-trips unchanged. PLIOs carry no element type (`templates/firmware/app.cpp.jinja:44-46`, `:73-75`). |
| The test helper? | Casts every output to int8 and compares code differences (`tests/helpers.py:256-265`) | **No:** indices above 127 wrap. A dedicated helper is needed (§10). |

### 9.8 Side finding, not acted on

The acc32-to-int32 conversion ignores its shift on both ML generations (§5). So a Dense whose output resolves to
int32 at a nonzero shift would store the unshifted accumulator, through `C.to_vector<result_t>(SHIFT)` with
`result_t = int32` (`dense_bias_relu.cpp:175-178`). Nothing rejects an int32 Dense output today: `bitwidths_supported`
checks only lhs and rhs (`common.py:75-87`).

Probe P0-d reproduced the API behaviour in x86sim on both parts (§13). `to_vector<int32>(4)` returned the
unshifted value, from a plain `aie::accum<acc32>` and from an `aie::mmul` result alike. It has not been run on the
hardware model. It is worth a guard in `validate_config`, or a test, outside this work.

---

## 10. Validation plan

**References.**

1. **Exact integer reference.** `d_int[t, j] = ||E_c[j]||^2 - z_c[t] . E_c[j] + C_c`, in int64, from the z codes the
   **AIE produced** (z is a graph output). Its argmin with first-index ties is `idx_ref`. This separates the
   quantizer from any rounding difference in the encoder.
2. **ONNX cross-check.** `z` against ORT with `max_code_diff = 0`, using the existing helper. Every Dense in the
   toy is QDQ with round-half-even, which existing tests already check bit-exact. ORT's ArgMin must also equal
   `idx_ref`: its float32 Gemm is exact on these magnitudes, below 2^24 LSBs, and the numpy model agreed on 100 %.

**Metrics and assertions**, a new helper beside `tests/helpers.py`:

- **M1, index agreement rate:** `mean(idx_aie == idx_ref)`.
  - The exact path requires **1.0**. Ties are deterministic (first index) on both sides.
- **M2, regret bound (assertion):** for every token,
  `0 <= d_int[t, idx_aie[t]] - min_j d_int[t, j] <= delta`.
  - `delta = 0` on the exact path, which is A2.
  - `delta = 2^s` on a path that compares distances quantized with step `2^s` and rounded to nearest. With
    `d_aie = d_int[t, idx_aie[t]]`, `d_ref = min_j d_int[t, j]` and `q` the rounding to step `2^s`: where
    `q(d_aie) <= q(d_ref)`, `d_aie - d_ref <= 2^s`. The bound is strict (`< 2^s`) under
    truncation.
  - Tokens whose minimum saturated are counted and reported. They void the bound, as Appendix A shows.
  - This is the brief's condition that any disagreement involves codewords whose true distances differ by less than
    one output quantization step.
- **M3, ties:** the engineered duplicates resolve to the lower index, within a tile and across tiles.
- **A3, coverage:** `cas_num` as configured, the column variant selected, and at least 5 % of reference winners in
  every tile.

**Why `max_code_diff = 0` is the wrong metric.**

- An index has no metric: codeword 5 is not "near" codeword 6.
- The helper's int8 cast wraps any index above 127.
- On a lossy path, a legitimate near-tie flip produces an arbitrarily large "code difference".

**Environment.** On 2026-11-18, `~/miniconda3/envs/aie4ml_env`, the editable install of this repo, had neither
`onnx` nor `onnxruntime`. `pquant` has onnx 1.17.0 and onnxruntime 1.23.2 but imports a non-editable aie4ml copy
from site-packages. Install onnx and onnxruntime into `aie4ml_env` before Stage 2.

---

## 11. Staged validation

Machine limits: one Vitis job at a time. A hw compile takes about 4 to 5 minutes and 3.7 GB, and aiesim about
65 seconds. Use x86sim first wherever it is a valid oracle. x86sim checks numerics and dataflow but not the physical
cascade configuration, which only the hw compile and aiesim exercise.

- **The x86 compile does not place or route.** It accepted a South-to-North cascade, which no tile can do (§13,
  `p0c_up`). An x86 pass therefore says nothing about cascade direction or placement.
- **Limit ELF parallelism on this machine.** aiecompiler runs the per-tile ELF builds as `make -j8`. On 2026-11-20 the
  machine crashed during that step of an 8-tile probe. Pass `--aie.Xelfgen=-j2` or similar.

The probes are in `docs/design/vq_argmin_probes/`. Their README lists them, and `run_probe.sh` builds them out of tree.

### Stage 0: hand-written ADF probes, no aie4ml

Run on `vek385_base` with Vitis 2026.1.1, and on VEK280.

| Probe | What is built | Pass criteria |
| --- | --- | --- |
| **P0-a vertical chain** | Three kernels pinned at (COL, ROW+2), (COL, ROW+1), (COL, ROW), joined by `connect<cascade>`, passing `aie::vector<int32,16>` words. | Compiles for `--target=hw`. The generated `gen_cdo.cpp` (locate under `Work/`) contains `XAie_CoreConfigAccumulatorControl(&DevInst, XAie_TileLoc(COL, ROW+1), NORTH, SOUTH)`: this becomes the [M] evidence that closes Gate 0. aiesim output is correct. A profile of the cycles per kernel iteration against words per iteration (1, 4, 16) gives the read+min+write cost per word (slope) and the per-call cost (intercept). |
| **P0-b reducer pattern** | A kernel at (COL+1, ROW) reading a buffer pinned in (COL, ROW), written by a kernel at (COL, ROW), plus North cascade in and South cascade out. | No DMA is allocated for the hand-over (shared memory, by the mapping and DMA reports); no deadlock lint. |
| P0-c (only if needed) | A West-to-East chain whose last tile outputs South. | Accepted or not: this decides the merged variant only. |

### Stage 1: hand edits in an aie4ml-emitted project

1. Emit the toy model **without** the ArgMin. Its quantizer Gemm ends in an int8 QDQ so today's compiler accepts
   it, with the directive of each configuration. Use the split configuration with `N_slice = 1024`: the int8 output
   is 16 × 1024 = 16 KB per tile, which passes the bank check.
2. Hand-edit the emitted project:
   - Add the epilogue kernel and the reducer kernels next to the copied `src/kernels/dense_bias_relu/`.
   - Change the quantizer's `ConfigT` in `src/parameters.h`: result type int32, `KEY_SHIFT`, `INDEX_MASK`, `B_PAD`.
   - Replace the quantizer's subgraph in `src/top_graph.h` and `src/graph_plan.h` with §7.4.
   - Keep the output PLIO width.
   - Verify the exact file names against the emitted project before editing.
3. Run `make x86sim`, then `make aiesim`. Parse the output files directly, because `aie_pipeline.json` still
   describes the int8 tensor. Check them with the §10 helper against references from the run's own `z`.
4. Order:
   - **1a** control (R = 1);
   - **1b** split (R = 2): also confirm NORTH/SOUTH in `gen_cdo.cpp`;
   - **1c** deep (R = 4, VEK385 only), at B = 16 and 64, with an aiesim trace for cascade and lock stalls.
   - Also run the stress model of §3.6 through 1a.

### Stage 2: automate through the compiler

- Implement §9.
- Regenerate the Stage 1 projects from the full ONNX toy model, ArgMin included, and diff the emitted kernels and
  graphs against the hand-written ones.
- Unit tests (`aie_ir`, no Vitis):
  - fusion and refusals (QDQ on distances, ReLU, `select_last_index`);
  - the variant chosen for each `cas_num`;
  - the bit-budget refusal message;
  - A1 firing on a deliberately broken lane table;
  - the footprint;
  - the index output staging.

### Stage 3: the suite

`tests/ops/test_dense_argmin.py`:

- x86 tests of the control and split configurations on both parts;
- aiesim tests under `requires_vitis`, run serially;
- the per-iteration stimulus and the engineered ties.

When the feature lands, update `docs/support.md`.

---

## 12. Risks and open questions

| # | Item | Why it matters | What resolves it |
| --- | --- | --- | --- |
| R1 | aiecompiler 2026.1.1 accepting a pinned vertical chain on VEK385 and VEK280 | Gate 0's one residual: documented (§2.2) but not observed | P0-a; fall back to F1 if it fails. **Stage 0:** the VEK385 hw compile passed mapping and routing, then the machine crashed in ELF generation; `gen_cdo.cpp` still missing. VEK280 not yet compiled for hw |
| R2 | Cycle cost of a cascade read plus write | Not stated anywhere consulted (§2.5) | P0-a profile. **Open:** needs aiesim, which is on hold |
| R3 | A chain that changes direction mid-way | Unverified either way; topology B does not use it | P0-c, only if the merged variant is wanted. **Stage 0:** correct values in x86sim, which does not check direction (§13); the hw compile is still needed |
| R4 | K = 16384 at D = 8: 33-bit worst-case keys | Does not fit int32 (§4.3) | The real codebook's range at compile time; else a range constraint in training, the pair format, or bounded truncation (§4.4) |
| R5 | Exactness needs `fz ≥ fe + 1` and codes not -128 | The real model may not be quantized that way | Inspect the real export; else int16 z (§4.1) |
| R6 | A QDQ on the distances in a real export | The ONNX reference would then be the requantized argmin (§5) | Inspect the export; decide the semantics; refuse by default with a directive to accept |
| R7 | Epilogue throughput: about 5 operations per 16 distances (§7.2) against 16 MACs per distance | May bound the tile, not the MACs; `work()` does not model it | Stage 1 profiling, then an epilogue term in `work()`; alternatives: a min-only first pass, the pair format. **Stage 0:** P0-d computes exact keys at (4, 8, 8) and (8, 8, 8); its cycle counts need aiesim |
| R8 | Register pressure at (8, 8, 8) on AIE-MLv2 | The running vector would be 64 lanes per row band, two bands plus accumulators. The 4x2 kernel already fills the register file with 8 int32 accumulators (`dense.py:62-65`). | Default to (4, 8, 8) (§3.4); check stack and spill reports in Stage 1. **Stage 0:** (8, 8, 8) is functionally correct in x86sim; spills need the hw compile of P0-d |
| R9 | Capacity: D padded to 16 halves codewords per tile; K = 16384 needs 16 tiles | VEK385 has 4 rows (`aie_devices.json:129`) | A capacity study: unpadded D for argmin, multi-bank weights (ADF placement of a 32 KB constant unverified), or the 2-D layout of §7.6. **Stage 0:** probe P0-e is written but needs the hw mapper; x86 cannot answer it |
| R10 | Stalls from skew when B is small or the distance tile is fast | §8 rate condition | Stage 1c traces at B = 16 and 64. **Open:** needs aiesim |
| R11 | Internal hand-over buffers and the physical-plan passes | Placement and verification know only transport-visible buffers | Stage 2 checks of `MaterializeMemoryPlan` and `VerifyPhysicalPlan` |
| R12 | int32 Dense outputs with a nonzero shift silently unshifted (§9.8) | A latent wrong-numerics path elsewhere | A guard or a test, outside this work. **Stage 0:** reproduced in x86sim on both parts (§13) |
| R13 | Test environment | `aie4ml_env` lacks onnx and onnxruntime (§10) | Install them before Stage 2 |
| R14 | ONNX ArgMin variants: `keepdims=0` (rank-1 output), non-last axes, `select_last_index=1` | Frontend coverage | Refuse in Phase 2; extend if a real model needs it |
| R15 | First-generation AIE (VCK190) | No admissible evidence of a vertical cascade | `CascadeVertical: false`; the variants refuse |
| R16 | The real model is unknown: D, K, quantization, possibly cosine-similarity VQ | The design must not depend on it | The design handles any Dense followed by ArgMin. Cosine VQ is Dense(`W = -Eᵀ`) with no norm bias. Revisit when the model arrives. |
| R17 | Alternative B′: chain the distance tiles themselves North-to-South when `cas_length = 1` | Saves R tiles. The skew buffer then lives inside each distance tile, which is the brief's per-tile circular buffer. It loses the decoupling from a West-to-East partial-sum cascade when D needs `cas_length > 1`. | Evaluate after Stage 1 measures the epilogue and reducer costs |

---

## 13. Stage 0 results (2026-11-20)

**What ran.** The probes in `docs/design/vq_argmin_probes/`, all through Vitis 2026.1.1, ran with the x86 compile and
x86simulator on VEK385 (`xc2ve3858`, arch 22) and VEK280 (`xilinx_vek280_base_202610_1`, arch 20). One hardware
compile of P0-a on VEK385 reached ELF generation, then the machine crashed. Its build folder was wiped by a relaunch,
so its evidence is the log seen at the time and no saved file. aiesim is on hold at the user's request, so no cycle
count was measured.

**What x86sim can and cannot show.** It runs the AIE API's C++ in place of the core, so it checks numerics, API
semantics and the dataflow. It does not place, route or schedule: it accepted `p0c_up`, a South-to-North cascade that
no tile can implement. Placement, direction, `gen_cdo.cpp`, spills and cycles all need the hardware compile and
aiesim.

| Probe | Result (x86sim, both parts unless noted) | Settles |
| --- | --- | --- |
| `p0a_chain` | Three reducers, pinned North to South, read their West neighbours' buffers and combine 1024 keys exactly. The two-tile cascade pair delivers 8 words intact. | The §7.3 reducers and §7.4 graph are functionally right. The pinned graph is accepted by the front end. |
| `p0a_chain`, hw compile, VEK385 | Mapping and routing finished with the pinned layout: producers at column 10, rows 0–2; reducers at column 11; the cascade pair at column 13, rows 0–1. The log reached ELF generation (`make -j8` over 8 tiles), then the machine crashed. | Partial R1: aiecompiler did not refuse the vertical chain at mapping, where its "Invalid mapping of cascade stream" diagnostic lives. `gen_cdo.cpp` was never written. |
| `p0c_turn` | West→East, North→South, West→East: values correct (+3 over three hops). VEK385 only. | Nothing about the hardware: x86 does not check direction. |
| `p0c_up` | South→North **accepted** by the x86 compile. VEK385 only. | The x86 compile is no evidence of placement or direction. |
| `p0d_epilogue` | Fused-argmin partial keys and indices exact at (4, 8, 8) and (8, 8, 8). The plain Dense store is exact against round-half-even plus saturation. | The §7.2 epilogue arithmetic, inside the real two-band, two-column-tile loop. |
| `p0d_epilogue`, API rows | `to_vector<int32>(4)` ignores the shift, on `aie::accum<acc32>` and on `aie::mmul`. `upshift` saturates under `saturate` and wraps under `none`. `aie::min<uint32>` compares unsigned. `to_vector<int16>(4)` shifts with round-half-even; with saturation off it wraps. | §9.8 (R12) at the API level; the §7.2 saturation note; §4.3 unsigned keys. |
| `p0f_topology_b` | Topology B end to end, R = 2, `N_slice` = 512, K = 1000 real codewords plus 24 pad lanes, (4, 8, 8). 128 tokens per run, agreement **1.0** with the exact reference, A2 holds, every index < K. Winners per tile 72/56 (toy codebook) and 69/59 (full range). The duplicate of codeword 5 in the other tile (515) never wins; the within-tile duplicate resolves to 9. The largest key distance is 92982 (toy) and 184755 (full), so 27 and 28 key bits. | The design's index mapping, per-chain lane ROM, cross-tile tie-breaking, pad-lane bias and reducer chain, numerically. |
| `p0f_topology_b`, lane bug | `LANES_c` without the base `c * N_slice`: agreement 0.55, every index in range. A2 flags 44.5 % of tokens. | The validation harness catches the bug §6 warns about. |
| `p0e_bigweights` | Not run: only the hardware mapper can answer it. | — |

In the full-range run, the token placed "on" codeword 600 went to 397. That is expected: `2 * E_c[600]` overflows int8
and is clipped, so the token is not on codeword 600, and 397 is its exact nearest codeword.

**Still open, all needing the hardware compile or aiesim:**

- R1: `gen_cdo.cpp` with North/South accumulator control.
- R2: the reducer step and cascade hop cost.
- The cascade buffering depth, which `p0a_chain`'s FIFO pair measures from its time stamps.
- R3: direction change.
- R7 and R8: the epilogue cycles and spills.
- R9: the 32 KB weight placement.
- R10: stalls.

Run them one at a time, with ELF parallelism limited (§11).

---

## Appendix A: numerical check of the design

This is a throwaway numpy model, run in the session scratchpad and not in the repository. It emulates:

- the fused epilogue on the exact accumulator;
- packed keys with `L = ceil(log2 K_pad)` (K_pad = K in every configuration run);
- row-major microtile lanes, per-chain bases and column tiles;
- the per-token reduction, the reducer chain from top to bottom, and index extraction.

It ran with 4096 tokens per configuration, z codes uniform on [-128, 127] plus corner vectors, and microtiles
(4, 8, 8) and (8, 8, 8).

| Configuration | Agreement with float argmin | Agreement with float32 Gemm + ArgMin | Winners per tile | Largest key distance |
| --- | --- | --- | --- | --- |
| K = 512, R = 1, codes ±64 | 1.0000 | 1.0000 | 4096 | 89487 (< 2^17) |
| K = 2048, R = 2, codes ±64 | 1.0000 | 1.0000 | 2100 / 1996 | 94971 (< 2^17) |
| K = 2048, R = 2, codes ±127 | 1.0000 | 1.0000 | 2358 / 1738 | 211017 (< 2^18) |

Other results:

- **Ties.** The cross-tile duplicate of codeword 5 never won.
- **Lane bug.** Taking `u*N + l` as the index gave in-range indices with 6.4 to 25 % agreement. A2 flagged 75 to
  94 % of tokens.
- **Requantized argmin.** See §5. The regret stayed within `2^s` on every unsaturated token.
- **Stimulus pitfall.** A first draft fed `z_c = 2*E_c[j]` for a full-range codebook. That overflows int8 and breaks the
  non-negativity bound, which is why the toy codebook is drawn in [-64, 63] (§3.2).

## Appendix B: AGENTS.md (branch `sparse_dense_notes`) against `main`

| Topic | AGENTS.md | `main` |
| --- | --- | --- |
| Documentation mirror | `/eos/.../docs/aie-ml/2025.6/` (unreadable from here) | `docs/vendor/aie-ml/2025.2/` (untracked) |
| Pipeline | 15 passes, including `fuse` = `FuseActivationCasts` | 18 passes, including `FuseOps`, `FuseAttention`, `ChooseParallelism`, `VerifyPhysicalPlan` (`pipeline.py:25-44`) |
| Device catalog | platform-keyed with flat keys | `generations` / `parts` / `platforms` (`aie_devices.json`) |
| Families | matmul, elementwise, layernorm, softmax | also conv2d and attention |
