"""P0-f stimulus, per-chain constants and checker. Usage: check.py gen | check <sim_output_dir>.

CODEBOOK=toy (codes in [-64, 63], as the design's toy) or full (codes in [-127, 127], the worst-case key range).
"""

import os
import sys
from pathlib import Path

import numpy as np

R, B, D, D_PAD, NS, M, KM, N, L, ITER = 2, 16, 8, 16, 512, 4, 8, 8, 10, 8
K = 1000  # real codewords; the last 24 lanes of chain 1 are padding
K_PAD = R * NS
C_C = D * 128**2 // 4
PAD_BIAS = 2 ** (31 - L) - 1
FULL = os.environ.get('CODEBOOK', 'toy') == 'full'
LANE_BUG = os.environ.get('LANE_BUG') == '1'  # negative control: lane table without the chain base c * N_slice


def problem():
    rng = np.random.default_rng(20261120 + FULL)
    lo, hi = (-127, 127) if FULL else (-64, 63)
    E = rng.integers(lo, hi + 1, size=(K, D), dtype=np.int64)
    E[NS + 3] = E[5]  # exact duplicate across the tile boundary: 5 must win over 515
    E[17] = E[9]  # exact duplicate within a tile
    E[NS + 7] = E[11]
    E[NS + 7, 0] += 1 if E[11, 0] < hi else -1  # near tie across tiles
    z = rng.integers(-128, 128, size=(ITER, B, D), dtype=np.int64)
    corners = np.array([[-128] * D, [127] * D, [-128, 127] * 4, [0] * D])
    z[0, :4] = corners
    on = [5, 9, 11, NS + 7, 600, K - 1]
    z[1, : len(on)] = np.clip(2 * E[on], -128, 127)  # tokens sitting on codewords
    W = np.zeros((D_PAD, K_PAD), dtype=np.int64)
    W[:D, :K] = -E.T
    bias = np.full(K_PAD, PAD_BIAS, dtype=np.int64)
    bias[:K] = (E * E).sum(1) + C_C
    A = np.zeros((ITER, B, D_PAD), dtype=np.int64)
    A[:, :, :D] = z
    return E, z, W, bias, A


def a_layout(a):  # [band][kstep][m][k]
    return a.reshape(B // M, M, D_PAD // KM, KM).transpose(0, 2, 1, 3).reshape(-1)


def w_layout(W):  # [kstep][u][k][n]
    return W.reshape(D_PAD // KM, KM, NS // N, N).transpose(0, 2, 1, 3).reshape(-1)


def c_array(name, ctype, vals):
    return f'alignas(64) static const {ctype} {name}[{len(vals)}] = {{{", ".join(str(int(v)) for v in vals)}}};\n'


def read_plio(path):
    vals = []
    for line in Path(path).read_text().split('\n'):
        line = line.strip()
        if line and not line.startswith('T'):
            vals.extend(int(x) for x in line.split())
    return np.array(vals, dtype=np.int64)


def main():
    E, z, W, bias, A = problem()
    if sys.argv[1] == 'gen':
        Path('data').mkdir(exist_ok=True)
        flat = np.concatenate([a_layout(A[i]) for i in range(ITER)]).astype(np.int8)
        Path('data/in.txt').write_text(
            '\n'.join(' '.join(str(v) for v in flat[i : i + 4]) for i in range(0, flat.size, 4)) + '\n'
        )
        text = '#pragma once\n'
        for c in range(R):
            lanes = (0 if LANE_BUG else c * NS) + np.tile(np.arange(N), M)  # LANES_c[l] = c * N_slice + (l mod N)
            text += c_array(f'W_DATA_{c}', 'int8', w_layout(W[:, c * NS : (c + 1) * NS]))
            text += c_array(f'BIAS_{c}', 'int32', bias[c * NS : (c + 1) * NS])
            text += c_array(f'LANES_{c}', 'int32', lanes)
        Path('probe_data.h').write_text(text)
        return

    d = bias[None, None, :] + np.einsum('ibk,kj->ibj', A, W)  # exact distance keys, (ITER, B, K_PAD)
    d_real = d[:, :, :K]
    assert d_real.min() >= 0 and d_real.max() <= PAD_BIAS - 1
    ref = d_real.argmin(-1)  # first index on ties
    got = read_plio(Path(sys.argv[2]) / 'out_idx.txt').reshape(ITER, B)
    agree = (got == ref).mean()
    in_range = bool((got < K).all())
    assigned = np.take_along_axis(d, got[..., None].clip(0, K_PAD - 1), -1)[..., 0]
    a2 = bool((assigned == d_real.min(-1)).all())
    per_tile = np.bincount((ref // NS).reshape(-1), minlength=R).tolist()
    d_bits = int(np.ceil(np.log2(d_real.max() + 1)))
    print(f'codebook={"full" if FULL else "toy"} d_max={int(d_real.max())} (< 2^{d_bits}), key bits={d_bits + L}')
    print(
        f'M1 agreement={agree:.4f}  A2 assigned-distance-is-min={a2}  indices<K={in_range}  winners per tile={per_tile}'
    )
    print(
        f'ties: token on codeword 5 -> {int(got[1, 0])} (want 5, duplicate at {NS + 3}); '
        f'on 9 -> {int(got[1, 1])} (duplicate at 17); on 11 -> {int(got[1, 2])}; on {NS + 7} -> {int(got[1, 3])}; '
        f'on 600 -> {int(got[1, 4])}; on {K - 1} -> {int(got[1, 5])}'
    )
    if LANE_BUG:
        print(f'lane-bug control: A2 flags {(assigned != d_real.min(-1)).mean():.2%} of tokens')
    sys.exit(0 if agree == 1.0 and a2 and in_range else 1)


if __name__ == '__main__':
    main()
