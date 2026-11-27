# Original U-Net

`unetG.py`, `nn.py` and `fp16_util.py` are copied without changes from the workflow audited in the paper:
A. Jastrzębska (2025), thesis-fictitious-country-maps, commit 4e84bcab,
https://github.com/aljastrz/thesis-fictitious-country-maps (MIT License).

They are imported by `experiments/EXP-GEN-01/gen.py`, so all diffusion arms use the same architecture
as the original workflow (919,043 parameters).
