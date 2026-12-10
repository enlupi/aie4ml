"""P0-c stimulus and checker: three cascade hops each add 1. Usage: check.py gen | check <sim_output_dir>."""

import sys
from pathlib import Path

import numpy as np

WORDS, ITER, HOPS = 4, 2, 3


def read_plio(path):
    vals = []
    for line in Path(path).read_text().split('\n'):
        line = line.strip()
        if line and not line.startswith('T'):
            vals.extend(int(x) for x in line.split())
    return np.array(vals, dtype=np.int64)


x = np.arange(ITER * WORDS * 16, dtype=np.int64) * 7 - 300
if sys.argv[1] == 'gen':
    Path('data').mkdir(exist_ok=True)
    Path('data/in.txt').write_text('\n'.join(str(v) for v in x) + '\n')
else:
    got = read_plio(Path(sys.argv[2]) / 'out.txt')
    ok = np.array_equal(got, x + HOPS)  # t_first passes the data unchanged; t_mid, t_mid and t_last add 1 each
    print(f'turn: {got.size} values, match={ok}')
    sys.exit(0 if ok else 1)
