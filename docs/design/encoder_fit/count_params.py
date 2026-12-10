"""Count the parameters of the production ORBIT tokenizer (VQVAETransformer), per module and per encoder block.

Run with the enhancing-ntp4jets environment, from anywhere:
    <enhancing-ntp4jets>/.venv/bin/python -I count_params.py <path to enhancing-ntp4jets>
Shapes follow configs/model/model_vqvae_transformer.yaml (hidden 128, latent 8, 4 blocks, 8 heads, K = 512).
"""

import sys

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '.')
from gabbro.models.vqvae import VQVAETransformer  # noqa: E402

m = VQVAETransformer(
    input_dim=4,
    hidden_dim=128,
    latent_dim=8,
    num_blocks=4,
    num_heads=8,
    causal_decoder=False,
    old_transformer_implementation=False,
    vq_kwargs=dict(
        num_codes=512,
        beta=0.9,
        kmeans_init=False,
        norm=None,
        cb_norm=None,
        affine_lr=2.0,
        sync_nu=1,
        replace_freq=500,
        dim=-1,
    ),
)


def n(mod):
    return sum(p.numel() for p in mod.parameters())


enc = [
    ('input_projection', m.input_projection),
    ('encoder (4 blocks)', m.encoder),
    ('latent_projection_in', m.latent_projection_in),
]
for name, mod in enc:
    print(f'{name:24s} {n(mod):>9,d}')
print(f'{"ENCODER TOTAL":24s} {sum(n(x) for _, x in enc):>9,d}')
print(f'{"vqlayer":24s} {n(m.vqlayer):>9,d}  (codebook {m.vqlayer.codebook.weight.numel():,d})')
dec = [m.latent_projection_out, m.decoder, m.output_projection]
print(f'{"decoder side":24s} {sum(n(x) for x in dec):>9,d}')
print(f'{"WHOLE MODEL":24s} {n(m):>9,d}')
print('\none block:')
b = m.encoder.blocks[0]
for name, p in b.named_parameters():
    print(f'  {name:42s} {tuple(p.shape)!s:12s} {p.numel():>7,d}')
print(f'  {"block total":42s} {"":12s} {n(b):>7,d}')
print('final_norm:', m.encoder.final_norm, '| mlp activation:', b.mlp.module.layers[1])
