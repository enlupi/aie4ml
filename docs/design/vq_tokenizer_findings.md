# The real ORBIT tokenizer versus the topology-B design, and whether its encoder fits a VEK385

**Dates:** 2026-12-09 to 2026-12-10. **Companion to:** [`vq_argmin_topology_b.md`](vq_argmin_topology_b.md)
(the design) and [`vq_argmin_probes/`](vq_argmin_probes/) (Stage 0 probes, x86 only).
**Scripts and logs:** [`encoder_fit/`](encoder_fit/).

The tokenizer's source is the training repository `enhancing-ntp4jets`. Its paths below are relative to that
repository's root. aie4ml paths are relative to this repository's root. No aiesim was run; the encoder numbers
come from aie4ml's planner alone, which needs no Vitis.

## 0. At a glance

- **The production quantizer is the design's control configuration:** one Euclidean codebook, D = 8, K = 512.
  It fits on one tile (R = 1). Probe p0d already ran the fused argmin at exactly this shape, and it was exact in
  x86 on both parts.
- **The reducer column, the N→S cascade and cross-tile ties are not needed for ORBIT** while K ≤ 1024. Two hw items
  still apply to the single tile: R7 (epilogue cycles) and R8 (register spills).
- **The real gaps are upstream:** the training repo is float-only, with no int8 or ONNX export, and no trained
  checkpoint was found.
- **The encoder has 795,784 parameters:** 4 pre-LN transformer blocks of width 128, 8 heads, MLP 128→512→128.
- **The encoder doesn't fit a VEK385 under aie4ml today.** One block fits (57 tiles), but four need at least 218
  kernel tiles out of 140. HCCS softmax makes this worse in aie4ml, not better. The hardware has room; the limit is
  how finely aie4ml maps ops to tiles.

## 1. The vector quantizer

### 1.1 What it is

| Config | Mode | Quantizer | D | K |
|---|---|---|---|---|
| `configs/model/model_vqvae_transformer.yaml` (all three ORBIT experiments use it) | single | vqtorch `VectorQuant`, with a learned affine on the codebook (`affine_lr: 2.0`) | 8 | 512 |
| README parameter sweep | single | same | 8 | 256 / 512 / 1024 |
| `..._split.yaml` as checked in | split | FSQ mu `[15,15,15]` + FSQ alpha `[1024]` | 3 + 1 | 3375 × 1024 |
| `..._split.yaml`, VQ option | split | VQ mu + VQ alpha | 8 + 1 | 512 + 1024 |
| `example_experiment_tokenization_transformer.yaml` (upstream example, not ORBIT) | single | VQ with affine | 8 | 8192 |

- **Index:** `torch.cdist` followed by `topk(k=1, largest=False)` (`vqtorch/vqtorch/dists.py:107-108`).
- **Distance:** always Euclidean (`vqtorch/vqtorch/nn/vq.py:46`), with no normalization, one group and no residual VQ.
- **Training-only settings don't change which index is picked:** commitment weight, sync loss, dead-code
  replacement, k-means init and straight-through.
- **The repo's bundled `vqtorch/`** matches the installed copy except for line endings.

### 1.2 Against the design

| Aspect | Real tokenizer | Design and tests | Consequence |
|---|---|---|---|
| Distance | Squared Euclidean, not normalized | Same | No change. Above 25 codes, `cdist` itself uses the expansion ‖z‖² − 2z·e + ‖e‖², the same algebra as `W = −2Eᵀ` plus bias. |
| Codebook | `(1 + 2·scale)·E + 2·bias` per dimension (`vqtorch/vqtorch/nn/affine.py:91-92`) | Plain E | Fold it in at export with `get_codebook()` (`vqtorch/vqtorch/nn/vq.py:134`), at no hardware cost. Exporting `codebook.weight` would give wrong tokens. The repo's decode path already applies it (`gabbro/models/vqvae.py:916-922`). |
| Size | K = 512, D = 8 (sweep up to 1024) | Control K = 512 (R = 1); p0f K = 1000 (R = 2) | Fits one tile, which holds up to 1024 codewords. The worst-case key is 28 bits at K = 512 and 29 at K = 1024. Only K = 8192 breaks the budget (19 + 13 = 32 bits) and needs the 8-tile layout of design §7.6. |
| Numerics | float32; on GPU the distances run in **fp16** (`vqtorch/vqtorch/nn/vq.py:112`) | int8 z and E, `fz = fe + 1`, exact int32 keys | There is no int8, quantization-aware training or ONNX export in the repo. A post-training quantization step must pick `fe` from the codebook after the affine, then check that z fits ±128 at `fz = fe + 1`. If z and E cover the same range, the codebook uses only ±64, as in the toy: about 7 effective bits. |
| Reference tokens | Depend on the device | Exact integer argmin | On synthetic N(0,1) data at D = 8 and K = 512, fp16 `cdist` matched an fp64 argmin on 99.75 % of tokens (emulated on CPU). The repo's GPU tokens can't be the reference. The design's §10 plan (exact integer argmin on the z codes the AIE produced) still holds. Agreement with the float model is a separate metric. |
| Ties | `topk`, order not documented | First index | On CPU, exact duplicates went to the lower index in a quick check. CUDA order isn't guaranteed. This only matters once int8 makes ties possible. |
| Input | `Linear(128→8)` times the padding mask, no normalization | Toy Gemm into int8 z | Padded particles get z = 0 and a real code that is masked later, so they can be skipped or discarded. B is up to 128 tokens per event. Merging the Linear into the argmin Dense would make it bigger (inner dimension 128 instead of 8). |

### 1.3 Split mode

- **FSQ (as checked in):** there is no argmin. FSQ is tanh, scale, round and pack, all per element, which maps to
  lookup tables on the AIE. Topology B doesn't apply.
- **VQ mu (D = 8, K = 512):** identical to the single-VQ control case.
- **VQ alpha (D = 1, K = 1024):** a scalar quantizer. A Dense would pad D = 1 to 16 and waste 15 of every 16
  multiplies; a sorted threshold search or a lookup table fits better.
- **Alpha input width:** an int8 input can reach at most 256 of 1024 codes. The same applies to FSQ alpha
  `[1024]`. Either way the alpha branch needs an input of at least 10 bits.
- **Phi before each branch:** a NormFormer block, with attention across particles plus an MLP. It can't be folded
  into anything; it is really encoder-side compute.
- **Combined token:** `mu + K_mu·alpha` is simple integer arithmetic.

### 1.4 Side finding: FSQ with an even number of levels

For an even level count, the stored token doesn't decode back to the value the decoder saw in training.
`(z_rounded + half_width).long()` (`gabbro/models/quantizers.py:35`) truncates the .5, so `decode_tokens` comes
back half a step off, and the two lowest rounded values share code 0. Reproduced:

- levels `[1024]`: offset 0.00098; code 0 is shared by −1.000978 and −0.999022;
- levels `[4]`: offset 0.333;
- odd levels, such as `[15]`: consistent.

The checked-in alpha `[1024]` is only slightly affected; the commented-out `[5,4,4,3,3,3,2,2]` would be badly
affected. Worth reporting to the repo's authors.

## 2. Why the multi-tile machinery isn't needed for ORBIT

Everything multi-tile in the design exists because a codebook split across R tiles makes each tile find only the
best codeword in its own slice:

- **reducer column:** combines the R per-tile winners;
- **cascade chain:** passes the running minimum from reducer to reducer;
- **cross-tile ties:** equal distances from two tiles, where the lower global index must win;
- **chain-only hw items:** R1 (`gen_cdo.cpp` accepts a vertical chain), R2 (hop cost), R3 (a chain that turns),
  R10 (skew stalls), FIFO depth between reducers.

ORBIT doesn't split. D = 8 pads to 16, so an int8 codeword takes 16 bytes. A tile's weights must fit one 16 KB
bank, so one tile holds at most 1024 codewords (design §3.4). K = 512 is 8 KB, half a bank. One tile computes all
512 distances, the fused epilogue's per-row `reduce_min` over packed keys gives the global winner, and
`index = key & INDEX_MASK` finishes it (design §7, the control variant). Ties inside the tile are settled by the
packed key.

| Item | Needed at K = 512? |
|---|---|
| R1, R2, R3, R10, FIFO depth | No; chain only. |
| R7: epilogue throughput (about 5 extra operations per 16 distances) | **Yes.** p0d is correct in x86; its cycle cost needs aiesim. |
| R8: register spills at microtile (8, 8, 8) | **Yes.** Needs the hw compile of p0d. The (4, 8, 8) default avoids most of the risk. |
| R5, R6: how the real model is quantized and exported | **Yes,** and more urgent now that the real model is known. |
| R9: capacity beyond 1024 codewords | No. |

**When topology B comes back:**

1. **K above 1024.** The README sweep's top value, 1024, is exactly one full bank.
2. **One tile is too slow.** The MACs alone take at least 16·16·512 / 256 = 512 cycles per 16-token batch on
   AIE-ML (256 on AIE-MLv2), so at least 4096 cycles for a 128-particle event on AIE-ML, before the epilogue.
   ORBIT's latency budget is not known here. Splitting the codewords across tiles brings topology B back.
   Splitting the tokens across tiles that each hold the whole 8 KB codebook needs no reduction at all; whether
   aie4ml's Dense can split that way today is unchecked.

## 3. The encoder

### 3.1 Structure

Model class `VQVAETransformer` (`gabbro/models/vqvae.py:149`); blocks in `gabbro/models/transformer.py`. The input
is one event of up to 128 particles (tokens), each with 4 features: η, cos φ, sin φ, pT
(`L1T_PUPPIPart_{Eta, Phi_cos, Phi_sin, PT}`).

```
x (128 tokens × 4)
 └─ input_projection      Linear 4 → 128
 └─ 4 × EncoderBlock (width 128):
      ├─ attention sub-block:  x + gate ⊙ MHA(LayerNorm(x))                    8 heads × 16 dims, padded tokens masked
      └─ MLP sub-block:        x + gate ⊙ fc2(GELU(fc1(LayerNorm(x))))         128 → 512 → 128
 └─ latent_projection_in  Linear 128 → 8      (no final LayerNorm), times the padding mask
 → z (128 tokens × 8) → vector quantizer (512 × 8 codebook)
```

- Attention is the only layer that mixes tokens; every other layer works on each token separately.
- `nn.MultiheadAttention`, batch-first, with `key_padding_mask`. LayerNorm eps 1e-5. Dropout 0.
- GELU is the exact (erf) form.
- Each `gate` is a learned per-channel scale (128 values, initialised to 1.0) applied to the sub-block's output
  before the residual add, so at inference it folds into `out_proj` and `fc2`.

### 3.2 Parameters

Counted by instantiating the model from the repo's own code ([`encoder_fit/count_params.py`](encoder_fit/count_params.py)).

| Part | Parameters |
|---|---|
| input_projection (4 → 128, with bias) | 640 |
| 4 encoder blocks | 794,112 (198,528 each) |
| latent_projection_in (128 → 8, with bias) | 1,032 |
| **Encoder total** | **795,784** |
| Vector quantizer (512 × 8 codebook + 8 + 8 affine) | 4,112 |
| Decoder side | 795,780 |
| **Whole model** | **1,595,676** |

One block:

| Layer | Shape | Parameters |
|---|---|---|
| LayerNorm before attention | 128 + 128 | 256 |
| MHA `in_proj` (Q, K, V packed) | 384 × 128 + 384 | 49,536 |
| MHA `out_proj` | 128 × 128 + 128 | 16,512 |
| Attention gate | 128 | 128 |
| LayerNorm before MLP | 128 + 128 | 256 |
| MLP fc1 | 512 × 128 + 512 | 66,048 |
| MLP fc2 | 128 × 512 + 128 | 65,664 |
| MLP gate | 128 | 128 |
| **Block** | | **198,528** |

In hardware terms: the int8 weight matrices take about 770 KB, and an event costs about 118 M multiply-accumulates:
57 % in the MLPs, 29 % in the Q/K/V/output projections and 14 % in Q·Kᵀ and ·V.

Other configs: the split-quantizer config uses latent size 16 and 3 blocks; the smoke-test config uses hidden 16
and 1 block.

## 4. Does the encoder fit a VEK385 with the tokenizer?

### 4.1 Method

[`encoder_fit/build_encoder.py`](encoder_fit/build_encoder.py) builds a QDQ ONNX copy of the encoder above with
random int8 weights and 128 tokens. [`encoder_fit/breakdown.py`](encoder_fit/breakdown.py) runs it through
aie4ml's planner (`choose_parallelism`, CP-SAT) on part `xc2ve3858-ssva2112-2MP-e-S`: 36 × 4 = 144 AIE-MLv2
tiles, of which aie4ml places on 140. The planner ran in its fewest-tiles mode (`'resource'`).

Simplifications:

- **GELU became ReLU,** because aie4ml has no GELU.
- **No padding mask:** all 128 tokens are valid.
- **Residual gates folded** into the preceding Linear.
- **HCCS directive** (where used): `{'approximation': 'hccs', 'hccs': {'param_sets': 1, 'B': [255], 'S': [2],
  'Dmax': [127], 'inv_shift': 15, 'use_clb': False}}` on each Softmax.

### 4.2 Results

| Model | Softmax | Kernel tiles | Result | Log |
|---|---|---|---|---|
| 1 block | aie4ml's fused attention | 57 | fits | [`breakdown_1_exp.log`](encoder_fit/logs/breakdown_1_exp.log) (re-run 2026-12-10) |
| 1 block | HCCS | 73 | fits | not kept (run 2026-12-09) |
| 2 blocks | fused | ≥ 110 (≥ 182 counting tiles reserved for input buffers) | refused | [`breakdown_2_exp.log`](encoder_fit/logs/breakdown_2_exp.log) |
| 4 blocks (the full encoder) | fused | ≥ 218 (≥ 360 counting reserved tiles) | refused | [`breakdown_4_exp.log`](encoder_fit/logs/breakdown_4_exp.log) |
| 4 blocks | HCCS | about 283, estimated from the 1-block run | not run | |

The vector quantizer adds one tile on top.

Where one block's tiles go, with fused attention:

| Part | Tiles | Why |
|---|---|---|
| Q/K/V projections | 24 | One 128×16 Dense per head per projection, each on its own tile with 2 KB of weights |
| Attention | 8 | One per head |
| Output projection | 8 | Reads the 8 heads' outputs through a chain of 8 tiles |
| MLP | 8 | 4 tiles each for 128→512 and 512→128 (64 KB of weights each) |
| Residual adds | 4 | |
| LayerNorms | 2 | |

That is 54 tiles per block, plus 3 for the input and latent projections.

aie4ml can fold a head's Q/K/V projections into its attention tile (`absorb_projections`), but not at 128 tokens ×
128 features; [`encoder_fit/head_check.py`](encoder_fit/head_check.py) shows 128 × 128 refused, while 64 tokens or
64 features fits.

### 4.3 Why HCCS makes it worse in aie4ml today

- **It blocks the fusion.** aie4ml only fuses Q·Kᵀ → Softmax → ·V into one op when the Softmax carries no setting
  other than parallelism (`src/aie4ml/passes/fuse_attention.py:100`). An HCCS Softmax carries `approximation`, so
  each head stays three ops on three tiles: 16 more tiles per block.
- **It saves nothing.** The fused op already computes the exponential with a 256-entry lookup table
  (`src/aie4ml/op_impls/families/attention/common.py:195`). HCCS would pay off only inside the fused kernel, a
  combination aie4ml doesn't support.

### 4.4 The hardware has room; the mapping doesn't

- **Memory:** 771 KB of int8 encoder weights plus 8 KB for the quantizer is 8.5 % of the array's 9 MB of tile
  memory.
- **Compute:** about 119 M MACs per event, roughly 1,700 cycles on 140 tiles at full rate, or 3,300 at half.

The tile count comes from aie4ml's granularity: one kernel per tile, one op per head, one tile per small
projection, 16 KB per memory bank, and input buffers that reserve neighbouring tiles. Packing more work per tile
would change that, for example all heads' Q in one 16 KB Dense, or several heads per attention tile. That is
compiler work, not a config change.

### 4.5 Other gaps

- **GELU:** needs a new aie4ml op, or retraining with ReLU.
- **HCCS training:** HCCS needs its parameters (B, S, Dmax) trained in the model; the repo trains with a standard
  float softmax.
- **Sequence length:** aie4ml's attention is limited to 128 tokens, exactly ORBIT's maximum.
- **Padding mask with HCCS:** masked keys get exactly zero weight only if S·Dmax = B.

## 5. Open next steps

1. **Post-training quantization of a real model:** power-of-two scales for z and the codebook after the affine,
   then agreement with the float model, saturation rate and tie frequency. Needs a trained checkpoint; none was
   found on the original machine (only a smoke run with K = 16, D = 3).
2. **Single-tile hw items R7 and R8:** a hw compile and aiesim of p0d. aiesim is on hold on the original machine
   after a crash on 2026-11-20; only x86 simulation was used.
3. **Planner runs on reduced encoders** (hidden 64, 64 tokens, or 2 blocks) to find a configuration that fits.
4. **The alpha branch's input width,** if split mode with alpha is used.
5. **Report the FSQ even-level bug** (§1.4) upstream.

## 6. Reproducing

- **Planner scripts** (`build_encoder.py`, `breakdown.py`, `head_check.py`) need a Python with aie4ml importable and
  OR-Tools installed. On the original machine, `aie4ml_env` lacked OR-Tools, so a venv was layered on it:
  `python -m venv --system-site-packages venv && venv/bin/pip install ortools`. Then, from `encoder_fit/`:
  `python breakdown.py <blocks> <exp|hccs>` (about 3 min for 1 block) and `python head_check.py`. Outputs go to
  `$ENCODER_FIT_OUT`, default `<tmp>/encoder_fit`.
- **Parameter count:** `<enhancing-ntp4jets>/.venv/bin/python -I count_params.py <path to enhancing-ntp4jets>`.
