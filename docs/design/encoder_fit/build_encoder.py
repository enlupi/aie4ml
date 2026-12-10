"""QDQ ONNX of the ORBIT tokenizer encoder (production config) for aie4ml's planner: resource fit only, random weights.

Shapes follow enhancing-ntp4jets configs/model/model_vqvae_transformer.yaml with the default transformer_cfg:
input_dim 4 -> Linear 128 -> 4 x [LN -> MHA(8 heads, d=16) -> out -> +res ; LN -> 128->512 -> act -> 512->128 -> +res]
-> Linear 128 -> 8. 128 tokens (max_sequence_len). GELU is replaced by a fused ReLU (aie4ml has no GELU).
Residual gates fold into the preceding Linear; the padding mask is left out (all 128 tokens valid).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tests'))
from helpers import dq, make_model, qdq, qparams  # noqa: E402

T, IN, D, H, LAT, EXP = 128, 4, 128, 8, 8, 4
HD = D // H
ACT, WF = 4, 6  # activation and weight fractional bits
# HCCS for 128 keys: S*Dmax <= B (zero floor), B + (n-1)(B - S*Dmax) >= 256, n*B <= 32767
HCCS = {'param_sets': 1, 'B': [255], 'S': [2], 'Dmax': [127], 'inv_shift': 15, 'use_clb': False}


class G:
    def __init__(self, seed=0):
        self.nodes, self.inits, self.rng, self.directives = [], [], np.random.default_rng(seed), {}

    def gemm(self, src, k, n, name, relu=False):
        w = self.rng.integers(-8, 8, size=(k, n), dtype=np.int8)
        b = self.rng.integers(-256, 256, size=(n,), dtype=np.int32)
        self.inits += [numpy_helper.from_array(w, f'{name}_wq'), *qparams(f'{name}_w', frac=WF)]
        self.inits += [numpy_helper.from_array(b, f'{name}_bq')]
        self.inits += [
            helper.make_tensor(f'{name}_b_scale', TensorProto.FLOAT, [], [float(2.0 ** -(ACT + WF))]),
            helper.make_tensor(f'{name}_b_zp', TensorProto.INT32, [], [0]),
        ]
        self.inits += qparams(f'{name}o', frac=ACT)
        dq(self.nodes, f'{name}_wq', f'{name}_w', f'{name}_w')
        dq(self.nodes, f'{name}_bq', f'{name}_b', f'{name}_b')
        self.nodes.append(helper.make_node('Gemm', [src, f'{name}_w', f'{name}_b'], [f'{name}_mm'], name=name))
        pre = f'{name}_mm'
        if relu:
            self.nodes.append(helper.make_node('Relu', [pre], [f'{name}_relu'], name=f'{name}_relu'))
            pre = f'{name}_relu'
        qdq(self.nodes, pre, f'{name}_out', f'{name}o')
        return f'{name}_out'

    def layernorm(self, src, name):
        self.inits += [
            numpy_helper.from_array(np.ones(D, np.float32), f'{name}_g'),
            numpy_helper.from_array(np.zeros(D, np.float32), f'{name}_b'),
            *qparams(f'{name}o', frac=ACT),
        ]
        self.nodes.append(
            helper.make_node(
                'LayerNormalization', [src, f'{name}_g', f'{name}_b'], [f'{name}_ln'], name=name, epsilon=2.0**-8
            )
        )
        qdq(self.nodes, f'{name}_ln', f'{name}_out', f'{name}o')
        return f'{name}_out'

    def add(self, a, b, name):
        self.inits += qparams(f'{name}o', frac=ACT)
        self.nodes.append(helper.make_node('Add', [a, b], [f'{name}_sum'], name=name))
        qdq(self.nodes, f'{name}_sum', f'{name}_out', f'{name}o')
        return f'{name}_out'

    def head(self, h, name, softmax):
        q = self.gemm(h, D, HD, f'{name}_q')
        k = self.gemm(h, D, HD, f'{name}_k')
        v = self.gemm(h, D, HD, f'{name}_v')
        self.inits += [*qparams(f'{name}_so', frac=3), *qparams(f'{name}_po', frac=8, unsigned=True)]
        self.inits += qparams(f'{name}_co', frac=ACT)
        self.nodes.append(helper.make_node('Transpose', [k], [f'{name}_kt'], perm=[1, 0], name=f'{name}_kt'))
        self.nodes.append(helper.make_node('MatMul', [q, f'{name}_kt'], [f'{name}_smm'], name=f'{name}_scores'))
        qdq(self.nodes, f'{name}_smm', f'{name}_s', f'{name}_so')
        sm = f'{name}_attn'
        self.nodes.append(helper.make_node('Softmax', [f'{name}_s'], [f'{name}_psm'], name=sm, axis=-1))
        if softmax == 'hccs':
            self.directives[sm] = {'approximation': 'hccs', 'hccs': dict(HCCS)}
        qdq(self.nodes, f'{name}_psm', f'{name}_p', f'{name}_po')
        self.nodes.append(helper.make_node('MatMul', [f'{name}_p', v], [f'{name}_cmm'], name=f'{name}_ctx'))
        qdq(self.nodes, f'{name}_cmm', f'{name}_c', f'{name}_co')
        return f'{name}_c'

    def block(self, x, i, softmax):
        h = self.layernorm(x, f'b{i}_ln1')
        heads = [self.head(h, f'b{i}_h{j}', softmax) for j in range(H)]
        self.nodes.append(helper.make_node('Concat', heads, [f'b{i}_cat'], axis=-1, name=f'b{i}_cat'))
        o = self.gemm(f'b{i}_cat', D, D, f'b{i}_out')
        x1 = self.add(x, o, f'b{i}_res1')
        h2 = self.layernorm(x1, f'b{i}_ln2')
        f1 = self.gemm(h2, D, EXP * D, f'b{i}_fc1', relu=True)
        f2 = self.gemm(f1, EXP * D, D, f'b{i}_fc2')
        return self.add(x1, f2, f'b{i}_res2')


def encoder(blocks: int, softmax: str = 'exp'):
    g = G()
    g.inits += qparams('x', frac=ACT)
    dq(g.nodes, 'x_q', 'x', 'x')
    t = g.gemm('x', IN, D, 'inproj')
    for i in range(blocks):
        t = g.block(t, i, softmax)
    z = g.gemm(t, D, LAT, 'latent')
    model = make_model(
        'orbit_encoder',
        nodes=g.nodes,
        inputs=[('x_q', TensorProto.INT8, [T, IN])],
        outputs=[(z, TensorProto.FLOAT, [T, LAT])],
        initializers=g.inits,
    )
    return model, g.directives
