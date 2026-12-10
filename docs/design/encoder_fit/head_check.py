"""Why a 128-token, 128-feature, head-dim-16 head cannot take its own Q/K/V projections on VEK385."""

import copy
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tests'))
sys.path.insert(0, str(Path(__file__).parent))
from ops.test_fused_attention import _head  # noqa: E402

from aie4ml import from_onnx  # noqa: E402
from aie4ml.errors import ConfigRefused  # noqa: E402
from aie4ml.op_impls.families.attention import head as H  # noqa: E402
from aie4ml.passes.fuse_attention import ATTENTION, absorb_projections  # noqa: E402

OUT = Path(os.environ.get('ENCODER_FIT_OUT', Path(tempfile.gettempdir()) / 'encoder_fit'))

for tokens, feats in [(128, 128), (64, 128), (128, 64), (32, 128)]:
    model = _head(tokens, 16, features=feats)
    m = from_onnx(
        model,
        {'Part': 'xc2ve3858-ssva2112-2MP-e-S', 'AIEConfig': {'Iterations': 1}},
        output_dir=OUT / 'o_head',
        project_name='h',
    )
    m.run_pipeline()
    ctx = m.context
    kinds = [n.op_type for n in ctx.ir.logical.nodes]
    trial = copy.deepcopy(m.context)
    trial.ir.logical = copy.deepcopy(getattr(ctx.ir, 'plain', None) or ctx.ir.logical)
    absorbed = absorb_projections(trial)
    msg = ''
    head = next((n for n in trial.ir.logical.nodes if n.op_type == ATTENTION), None)
    if head is not None and H.has_input_role(head, 'x'):
        dev = trial.device
        rows = int(dev.rows) - int(dev.row_start)
        cas_num = max(n for n in range(1, rows + 1) if (H.tokens_of(head) // 8) % n == 0)
        try:
            H._check_fits(head, dev, cas_num, 2, *H._geometry(head, H._out_microtile(head, dev, {})))
            msg = 'fits'
        except ConfigRefused as e:
            msg = str(e)[:400]
    print(f'tokens={tokens} features={feats}: planned ops={kinds}; absorb rewrite applies={absorbed}; check: {msg}')
