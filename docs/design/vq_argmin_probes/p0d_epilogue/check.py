"""P0-d stimulus, constants and checker. Usage: check.py gen | check <sim_output_dir>."""

import sys
from pathlib import Path

import numpy as np

B, D, D_PAD, NS, KM, N, L, SHIFT, ITER = 16, 8, 16, 512, 8, 8, 9, 10, 4
C_C = D * 128**2 // 4


def read_plio(path, bits=32, elem_bits=32):
    vals = []
    for line in Path(path).read_text().split('\n'):
        line = line.strip()
        if line and not line.startswith('T'):
            vals.extend(int(x) for x in line.split())
    return np.array(vals, dtype=np.int64)


def problem():
    rng = np.random.default_rng(20261120)
    E = rng.integers(-64, 64, size=(NS, D), dtype=np.int64)
    E[300] = E[5]  # exact duplicate: the lower index must win
    E[301] = E[6]
    E[301, 0] += 1  # near tie
    z = rng.integers(-128, 128, size=(ITER, B, D), dtype=np.int64)
    z[:, 0] = 2 * E[5].clip(-64, 63)  # a token sitting on codeword 5 (and 300)
    W = np.zeros((D_PAD, NS), dtype=np.int64)
    W[:D] = -E.T
    bias = (E * E).sum(1) + C_C
    A = np.zeros((ITER, B, D_PAD), dtype=np.int64)
    A[:, :, :D] = z
    return E, z, W, bias, A


def a_layout(a, M):  # [z][kstep][m][k]
    return a.reshape(B // M, M, D_PAD // KM, KM).transpose(0, 2, 1, 3).reshape(-1)


def w_layout(W):  # [kstep][j][k][n]
    return W.reshape(D_PAD // KM, KM, NS // N, N).transpose(0, 2, 1, 3).reshape(-1)


def c_unlayout(c, M):  # [z][j][m][n] -> (B, NS)
    return c.reshape(B // M, NS // N, M, N).transpose(0, 2, 1, 3).reshape(B, NS)


def rhe_shift(x, s):
    q, r = np.divmod(x, 1 << s)
    half = 1 << (s - 1)
    return q + ((r > half) | ((r == half) & (q % 2 == 1)))


def c_array(name, ctype, vals):
    body = ', '.join(str(int(v)) for v in vals)
    return f'alignas(64) static const {ctype} {name}[{len(vals)}] = {{{body}}};\n'


def gen():
    E, z, W, bias, A = problem()
    Path('data').mkdir(exist_ok=True)
    rows = [np.concatenate([a_layout(A[i], 4), a_layout(A[i], 8)]) for i in range(ITER)]
    flat = np.concatenate(rows).astype(np.int8)
    Path('data/in.txt').write_text(
        '\n'.join(' '.join(str(v) for v in flat[i : i + 4]) for i in range(0, flat.size, 4)) + '\n'
    )
    Path('probe_data.h').write_text(
        '#pragma once\n' + c_array('W_DATA', 'int8', w_layout(W)) + c_array('BIAS_DATA', 'int32', bias)
    )


X = np.array([0x12345, -0x12345, 100, -100, 24, -24, 8, -8, 40, -40, 0x7FFFFFF0, -0x7FFFFFF0, 1, -1, 0, 31])
Y = np.array(
    [
        0x1FFFFFFF,
        0x20000000,
        0x40000000,
        -0x20000000,
        -0x20000001,
        1,
        -1,
        0,
        0x0FFFFFFF,
        0x10000000,
        7,
        -7,
        0x7FFFFFFF,
        -0x80000000,
        3,
        -3,
    ]
)
U = np.array(
    [0x80000000, 1, 0xFFFFFFFF, 5, 0, 0x7FFFFFFF, 6, 0x80000001, 9, 9, 0xFFFFFFF0, 0x10, 2, 3, 0x90000000, 0x8FFFFFFF]
)
V = np.array(
    [1, 0x80000000, 0, 6, 0xFFFFFFFF, 0x80000000, 5, 0x80000000, 9, 8, 0x10, 0xFFFFFFF0, 3, 2, 0x8FFFFFFF, 0x90000000]
)


def wrap32(x):
    return ((np.asarray(x) + 2**31) % 2**32) - 2**31


def check(outdir):
    E, z, W, bias, A = problem()
    ok_all = True
    acc = bias[None, None, :] + np.einsum('ibk,kj->ibj', A, W)  # (ITER, B, NS), exact
    keys = (acc << L) + np.arange(NS)[None, None, :]
    want_part = keys.min(-1)
    want_idx = acc.argmin(-1)
    plain_want = np.clip(rhe_shift(acc, SHIFT), -128, 127)
    for M in (4, 8):
        got = read_plio(outdir / f'out_argmin_m{M}.txt').reshape(ITER, B)
        ok = np.array_equal(got, want_part)
        idx_ok = np.array_equal(got & ((1 << L) - 1), want_idx)
        print(f'argmin_m{M}: partial keys match={ok}, indices match={idx_ok}, token-0 index={int(got[0, 0] & 511)}')
        ok_all &= ok
        p = read_plio(outdir / f'out_plain_m{M}.txt').reshape(ITER, -1)
        got_p = np.stack([c_unlayout(p[i], M) for i in range(ITER)])
        okp = np.array_equal(got_p, plain_want)
        print(
            f'plain_m{M}: int8 outputs match={okp}' + ('' if okp else f' (max diff {np.abs(got_p - plain_want).max()})')
        )
        ok_all &= okp

    chk = read_plio(outdir / 'out_api_check.txt').reshape(ITER, 6, 16)[0]
    shifted = rhe_shift(X, 4)
    print(
        'row0 acc32 to_vector<int32>(4):',
        'shift IGNORED'
        if np.array_equal(chk[0], X)
        else 'shift APPLIED'
        if np.array_equal(chk[0], shifted)
        else f'neither: {chk[0].tolist()}',
    )
    print(
        'row1 acc32 to_vector<int16>(4):',
        'shift applied, saturated'
        if np.array_equal(chk[1], np.clip(shifted, -32768, 32767))
        else f'other: {chk[1].tolist()}',
    )
    sat = np.clip(Y * 4, -(2**31), 2**31 - 1)
    print(
        'row2 upshift(y,2) saturate on:',
        'SATURATES'
        if np.array_equal(chk[2], sat)
        else 'WRAPS'
        if np.array_equal(chk[2], wrap32(Y * 4))
        else f'other: {chk[2].tolist()}',
    )
    print(
        'row3 upshift(y,2) saturate off:',
        'SATURATES'
        if np.array_equal(chk[3], sat)
        else 'WRAPS'
        if np.array_equal(chk[3], wrap32(Y * 4))
        else f'other: {chk[3].tolist()}',
    )
    umin = wrap32(np.minimum(U, V))
    smin = np.minimum(wrap32(U), wrap32(V))
    print(
        'row4 aie::min<uint32>:',
        'UNSIGNED'
        if np.array_equal(chk[4], umin)
        else 'SIGNED'
        if np.array_equal(chk[4], smin)
        else f'other: {chk[4].tolist()}',
    )
    a0 = a_layout(A[0], 4)[:32].reshape(4, 8)
    c = (100 * a0.sum(1))[:, None].repeat(8, 1).reshape(-1)[:16]
    print(
        'row5 mmul acc32 to_vector<int32>(4):',
        'shift IGNORED'
        if np.array_equal(chk[5], c)
        else 'shift APPLIED'
        if np.array_equal(chk[5], rhe_shift(c, 4))
        else f'neither: {chk[5].tolist()} vs {c.tolist()}',
    )
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    if sys.argv[1] == 'gen':
        gen()
    else:
        check(Path(sys.argv[2]))
