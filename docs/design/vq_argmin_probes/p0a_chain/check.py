"""P0-a / P0-b stimulus and checker. Usage: check.py gen | check <sim_output_dir> [B R ITER FIFO_WORDS]."""

import sys
from pathlib import Path

import numpy as np

B, R, ITER, FIFO_WORDS = 256, 3, 4, 8


def read_plio(path):
    vals = []
    for line in Path(path).read_text().split('\n'):
        line = line.strip()
        if not line or line.startswith('T') or line.startswith('TLAST'):
            continue
        vals.extend(int(x) for x in line.split())
    return np.array(vals, dtype=np.int64)


def stimulus():
    rng = np.random.default_rng(20261120)
    x = rng.integers(0, 2**30, size=(ITER, R, B), dtype=np.int64)
    x[:, 1, 5] = x[:, 0, 5]  # equal keys across rows
    x[:, 2, 7] = 0  # the top row wins
    x[:, 0, 9] = 2**31 - 1  # largest key, never the min
    return x


def main():
    global B, R, ITER, FIFO_WORDS
    if len(sys.argv) > 3:
        B, R, ITER, FIFO_WORDS = (int(v) for v in sys.argv[3:7])
    x = stimulus()
    if sys.argv[1] == 'gen':
        Path('data').mkdir(exist_ok=True)
        Path('data/in.txt').write_text('\n'.join(str(v) for v in x.reshape(-1)) + '\n')
        return
    out = Path(sys.argv[2])
    got = read_plio(out / 'out_idx.txt')
    want = x.min(axis=1).reshape(-1)
    ok = got.shape == want.shape and np.array_equal(got, want)
    print(f'chain: {got.size} keys, expected {want.size}, match={ok}')
    if not ok and got.shape == want.shape:
        bad = np.nonzero(got != want)[0]
        print('  first mismatches:', [(int(i), int(got[i]), int(want[i])) for i in bad[:8]])
    fifo = read_plio(out / 'out_fifo.txt').reshape(ITER, FIFO_WORDS, 16)
    trig = x.reshape(ITER, R * B)[:, :16]
    want_f = trig[:, None, :] + np.arange(FIFO_WORDS)[None, :, None] - trig[:, None, :1]
    print(f'fifo: match={np.array_equal(fifo, want_f)}')
    sys.exit(0 if ok and np.array_equal(fifo, want_f) else 1)


if __name__ == '__main__':
    main()
