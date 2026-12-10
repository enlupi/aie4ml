"""Plan an encoder on VEK385; print tiles per op kind, and whether the Q/K/V projections can fold into the attention."""

import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_encoder import encoder  # noqa: E402

from aie4ml import from_onnx  # noqa: E402
from aie4ml.ir.graph import has_input_role  # noqa: E402
from aie4ml.op_impls.registry import get_op_impl_registry  # noqa: E402
from aie4ml.passes.fuse_attention import ATTENTION, _head_node, _projections  # noqa: E402

OUT = Path(os.environ.get('ENCODER_FIT_OUT', Path(tempfile.gettempdir()) / 'encoder_fit'))
blocks, softmax = int(sys.argv[1]), sys.argv[2]
model, directives = encoder(blocks, softmax)
cfg = {'Part': 'xc2ve3858-ssva2112-2MP-e-S', 'AIEConfig': {'Iterations': 1}, 'LayerDirectives': directives}
m = from_onnx(model, cfg, output_dir=OUT / f'o_{blocks}_{softmax}', project_name='enc')
t0 = time.time()
try:
    m.run_pipeline()
except Exception as e:
    print('REFUSED/FAILED:', type(e).__name__, str(e)[:2000])
    sys.exit(1)
ctx = m.context
print(
    f'planned in {time.time() - t0:.0f}s; optimizer:',
    {k: v for k, v in ctx.ir.optimizer.items() if k in ('tiles', 'memtile_legs', 'designs_tried')},
)
by = defaultdict(lambda: [0, 0, set()])
for node in ctx.ir.logical.nodes:
    inst = ctx.ir.execution.get(f'{node.name}_aie') or ctx.ir.execution.get(node.name)
    if inst is None or getattr(inst.config, 'parallelism', None) is None:
        by[f'{node.op_type} (no kernel)'][0] += 1
        continue
    par = inst.config.parallelism
    kind = node.op_type
    if kind == 'dense':
        w = node.name.split('_')[-1] if '_h' in node.name else node.name.split('_', 1)[-1]
        kind = f'dense:{w}'
    by[kind][0] += 1
    by[kind][1] += par.tiles
    by[kind][2].add((par.cas_num, par.cas_length))
for k, (n, t, splits) in sorted(by.items(), key=lambda kv: -kv[1][1]):
    print(f'  {k:14s} ops={n:3d} tiles={t:3d} (cas_num, cas_length)={sorted(splits)}')
# can the projections fold into each attention?
reg = get_op_impl_registry()
for att in [n for n in ctx.ir.logical.nodes if n.op_type == ATTENTION][:1]:
    d = _projections(ctx.ir.logical, att) if has_input_role(att, 'q') else None
    print('projections found for', att.name, ':', None if d is None else sorted(d))
    if d:
        head = _head_node(att, d)
        print('  head node built:', head is not None)
        if head is not None:
            for v in reg.candidates(ATTENTION):
                try:
                    ok = v.matches(head, ctx.device, {})
                except Exception as e:
                    ok = f'{type(e).__name__}: {e}'
                print('  variant', type(v).__name__, 'matches:', ok)
