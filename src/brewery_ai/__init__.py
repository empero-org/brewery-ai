"""Brewery by Empero: brew your own language model.

The package is split in two halves that must stay independent:

* the *control plane* (agent, UI, backends, data prep, packaging) runs on the
  user's laptop and never imports torch;
* the *worker* (``brewery_ai.train``) runs wherever the GPU is and only needs
  torch/transformers/peft plus a few light dependencies.

Keep this module free of heavy imports (no torch or transformers) so both halves load cheaply.
"""

import os

__version__ = "2.0.0"

# transformers 5.27 enables hub kernels (fused layers downloaded from huggingface.co) by default,
# which makes every run network-dependent and silently swaps the stock kernels. Brewery opts into
# fused kernels explicitly with --liger, so default to off; set USE_HUB_KERNELS=YES to opt back in.
os.environ.setdefault('USE_HUB_KERNELS', 'NO')
