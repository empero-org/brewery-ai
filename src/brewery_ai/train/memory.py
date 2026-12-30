"""Memory helpers: activation offloading to the CPU for the backward pass."""

from __future__ import annotations

import contextlib
from typing import Any


def offload_to_cpu(tensor: Any) -> Any:
    """Pack a tensor saved for backward onto the CPU (the saved_tensors_hooks pack step)."""
    return tensor.detach().to("cpu")


def reload_to_device(tensor: Any) -> Any:
    """Bring an offloaded activation back to the device for the backward pass."""
    import torch

    return tensor.to("cuda" if torch.cuda.is_available() else "cpu")


@contextlib.contextmanager
def saved_tensor_offload():
    """Run a forward pass with the activations autograd keeps for backward parked on the CPU.

    Every tensor saved for backward is moved to the CPU as it is saved and copied back when
    backward reads it: less GPU memory for activations, at the cost of the PCIe round trip.
    """
    import torch

    with torch.autograd.graph.saved_tensors_hooks(offload_to_cpu, reload_to_device):
        yield
