"""P0-e stimulus and checker. Usage: check.py gen | check <sim_output_dir>."""

import sys
from pathlib import Path

import numpy as np

W = ((np.arange(32768) * 7 + 3) % 251 - 125).astype(np.int64)
trig = [11, 22]
if sys.argv[1] == 'gen':
    Path('data').mkdir(exist_ok=True)
    Path('data/in.txt').write_text(''.join(f'{t}\n' + '0\n' * 15 for t in trig))
else:
    vals = [
        int(x)
        for line in (Path(sys.argv[2]) / 'out.txt').read_text().split('\n')
        if line.strip() and not line.startswith('T')
        for x in line.split()
    ]
    got = np.array(vals).reshape(2, 16)[:, :5]
    want = np.array([[t + W.sum(), W[0], W[16383], W[16384], W[-1]] for t in trig])
    ok = np.array_equal(got, want)
    print(f'big_sum: match={ok} got={got.tolist()} want={want.tolist()}')
    sys.exit(0 if ok else 1)
