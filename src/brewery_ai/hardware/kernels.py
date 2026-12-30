"""What the installed kernel stack can actually do on this GPU.

These checks exist because every one of them fails silently: a torch wheel without
kernels for the card, a Triton too old for the architecture, or a library whose C++
extensions were skipped all still *run* - just far slower, or with a confusing crash at
the first kernel. Nothing in the normal output says so.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from typing import Any

# Triton's own guidance (printed at import): Hopper and Blackwell want 3.9.0 or newer.
TRITON_MIN_MODERN = (3, 9, 0)
MODERN_CAP_MAJOR = 9  # Hopper, Blackwell and later

# fla builds its C++ extensions only against torch 2.11 and newer; below that it silently
# falls back to the Python path.
FLA_CPP_MIN_TORCH = (2, 11)


def version_tuple(text: Any) -> tuple[int, ...]:
    """'3.7.1+git' -> (3, 7, 1). Takes the leading digits of each part and stops there."""
    parts: list[int] = []
    for chunk in str(text).split("."):
        digits = ""
        for char in chunk:
            if not char.isdigit():
                break
            digits += char
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def parse_capability(value: Any) -> tuple[int, int] | None:
    """'12.0', '12', (12, 0) or 12.0 -> (12, 0)."""
    if value is None:
        return None
    if isinstance(value, tuple) and len(value) == 2:
        return int(value[0]), int(value[1])
    major, _, minor = str(value).strip().partition(".")
    try:
        return int(major), int(minor or 0)
    except ValueError:
        return None


def arch_supported(capability: Any, arch_list: list[str] | None) -> bool | None:
    """Does this torch build contain code for the GPU's compute capability?

    A SASS entry (``sm_120``) is an exact match. A PTX entry (``compute_90``) can still
    JIT, but only for a GPU at least as new as the PTX target.
    """
    cap = parse_capability(capability)
    if cap is None or not arch_list:
        return None
    if f"sm_{cap[0]}{cap[1]}" in arch_list:
        return True
    # SASS is binary compatible within a major architecture: sm_120 kernels run on sm_121 (GB10),
    # so a build that ships sm_120 but no sm_121 still works on a Spark.
    for entry in arch_list:
        text = str(entry).strip().rstrip("af")
        if not text.startswith("sm_"):
            continue
        digits = text[3:]
        if not digits.isdigit() or len(digits) < 2:
            continue
        if (int(digits[:-1]), int(digits[-1]))[0] == cap[0] and (int(digits[:-1]), int(digits[-1]))[1] <= cap[1]:
            return True
    for entry in arch_list:
        if not str(entry).startswith("compute_"):
            continue
        digits = str(entry).split("_", 1)[1]
        try:
            ptx = (int(digits[:-1]), int(digits[-1]))
        except (ValueError, IndexError):
            continue
        if ptx <= cap:
            return True
    return False


def triton_min_version(capability: Any) -> tuple[int, ...] | None:
    """The Triton version this GPU generation wants, if there is a known floor."""
    cap = parse_capability(capability)
    if cap is not None and cap[0] >= MODERN_CAP_MAJOR:
        return TRITON_MIN_MODERN
    return None


def kernel_warnings(
    capability: Any = None,
    arch_list: list[str] | None = None,
    torch_version: str | None = None,
    triton_version: str | None = None,
    fla_installed: bool | None = None,
) -> list[str]:
    """Human-readable warnings about the kernel stack. Empty means nothing to report.

    Every argument defaults to a live probe so callers can just call ``kernel_warnings()``;
    tests pass values explicitly.
    """
    # Probe only when the caller supplied no hardware facts at all. Probing per-field would
    # mix a caller's capability with this machine's arch list and produce a bogus verdict.
    if capability is None and arch_list is None:
        try:
            import torch

            if torch.cuda.is_available():
                capability = torch.cuda.get_device_capability(0)
            arch_list = list(torch.cuda.get_arch_list())
        except Exception:
            pass
    if torch_version is None:
        try:
            import torch

            torch_version = torch.__version__
        except Exception:
            pass
    if triton_version is None:
        try:
            import triton

            triton_version = getattr(triton, "__version__", None)
        except Exception:
            triton_version = None
    if fla_installed is None:
        fla_installed = importlib.util.find_spec("fla") is not None

    out: list[str] = []
    cap = parse_capability(capability)
    if cap is not None and arch_supported(capability, arch_list) is False:
        out.append(
            f"this PyTorch build has no kernels for sm_{cap[0]}{cap[1]} "
            f"(it ships {', '.join(arch_list or []) or 'none'}): install a newer torch wheel"
        )

    floor = triton_min_version(capability)
    if floor is not None and triton_version:
        have = version_tuple(triton_version)
        if have and have < floor:
            wanted = ".".join(str(p) for p in floor)
            out.append(f"Triton {triton_version} is older than {wanted}, which this GPU generation wants: compiled kernels will be weaker than they could be")

    if fla_installed and torch_version:
        have = version_tuple(torch_version)
        if have and have < FLA_CPP_MIN_TORCH:
            wanted = ".".join(str(p) for p in FLA_CPP_MIN_TORCH)
            out.append(f"fla is installed but its C++ extensions need torch >= {wanted} (found {torch_version}): it is running the slow Python path")
    return out
 
 
# Low-precision training formats and the compute capability each one needs. fp8 runs the  
# matmuls in float8 through torchao (Ada, Hopper, Blackwell); mxfp8 and nvfp4 are  
# Blackwell block-scaled formats, trained with torchao quantisation-aware training  
# (fake-quantised weights and activations, bf16 compute).  
LOW_PRECISION_CAPS: dict[str, tuple[int, int]] = {  
    'fp8': (8, 9),  
    'mxfp8': (10, 0),  
    'nvfp4': (10, 0),  
}  
LOW_PRECISION = tuple(LOW_PRECISION_CAPS)  
 
 
def low_precision_support(precision: str, capability: Any = None, has_torchao: bool | None = None, has_qat: bool | None = None) -> tuple[bool, str]:
    '''Can ``precision`` (fp8 / mxfp8 / nvfp4) train on this GPU with the installed libraries?

    Returns ``(ok, reason)``; ``reason`` is empty when ok. ``capability``, ``has_torchao``
    and ``has_qat`` default to a live probe so callers can just call this. Everything fails
    loudly instead of silently running slower or crashing on the first kernel.
    '''
    need = LOW_PRECISION_CAPS.get(precision)  
    if need is None:  
        return False, f'{precision} is not a low-precision training format'  
    if capability is None:  
        try:  
            import torch
 
            if torch.cuda.is_available():  
                capability = torch.cuda.get_device_capability(0)  
        except Exception:  
            pass  
    cap = parse_capability(capability)  
    if cap is None:  
        return False, f'{precision} training needs a CUDA GPU'  
    if cap.__lt__(need):  
        return False, f'{precision} training needs compute capability {need[0]}.{need[1]} or newer (this GPU is sm_{cap[0]}{cap[1]})'  
    if has_torchao is None:  
        has_torchao = importlib.util.find_spec('torchao') is not None  
    if not has_torchao:  
        return False, f'{precision} training needs torchao (pip install torchao)'  
    if precision != 'fp8':
        # QAT support is a property of the installed torchao, so only probe when the
        # caller did not state the fact explicitly (tests run without torchao installed).
        if has_qat is None:
            try:
                has_qat = importlib.util.find_spec('torchao.quantization.qat') is not None and importlib.util.find_spec('torchao.prototype.mx_formats') is not None
            except ModuleNotFoundError:
                has_qat = False
        if not has_qat:
            return False, f'{precision} training needs torchao quantisation-aware training (torchao.quantization.qat + torchao.prototype.mx_formats)'
    return True, ''



def float8_recipe(capability: Any) -> str:
    '''torchao float8 recipe for this GPU: rowwise on Hopper and datacenter Blackwell, else tensorwise.

    Rowwise (axiswise) scaled_mm kernels exist only for sm_90 and sm_100; Ada (sm_89) and
    consumer Blackwell (sm_120) only run the tensorwise recipe.
    '''
    cap = parse_capability(capability)
    if cap in ((9, 0), (10, 0)):
        return "rowwise"
    return "tensorwise"



# Attention kernels: what each one needs and how it is probed. eager and sdpa ship with
# transformers/torch; the FlashAttention variants need a package and the right GPU
# generation (FA2 Ampere+, FA3 Hopper, FA4 Blackwell); FlexAttention needs Triton.
ATTENTION_IMPLS = ("eager", "sdpa", "flex_attention", "flash_attention_2", "flash_attention_3", "flash_attention_4")
ATTENTION_MIN_CAP: dict[str, tuple[int, int] | None] = {
    "eager": None,
    "sdpa": None,
    "flex_attention": (7, 5),
    "flash_attention_2": (8, 0),
    "flash_attention_3": (9, 0),
    "flash_attention_4": (10, 0),
}


def _attention_installed(attn: str) -> bool:
    if attn == "flex_attention":
        return importlib.util.find_spec("triton") is not None
    if attn == "flash_attention_2":
        return importlib.util.find_spec("flash_attn") is not None
    if attn == "flash_attention_3":
        return importlib.util.find_spec("flash_attn_interface") is not None
    if attn == "flash_attention_4":
        try:
            importlib.metadata.distribution("flash-attn-4")
        except importlib.metadata.PackageNotFoundError:
            return False
        return True
    return False


def _torch_at_least(major: int, minor: int) -> bool:
    """Whether the installed torch is at least major.minor (False when torch is missing)."""
    try:
        import torch

        parts = torch.__version__.split('+')[0].split('.')
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except Exception:
        return False


def attention_support(attn: str, capability: Any = None, installed: bool | None = None) -> tuple[bool, str]:
    '''Can ``attn`` run on this GPU with the packages installed here? Returns ``(ok, reason)``.

    ``installed`` overrides the package probe (used by the tests). The reason is what the
    user sees when they asked for a kernel this machine cannot run.
    '''
    if attn not in ATTENTION_IMPLS:
        return False, f"'{attn}' is not a known attention implementation (use one of: {', '.join(ATTENTION_IMPLS)})"
    if attn in ("eager", "sdpa"):
        return True, ""
    need = ATTENTION_MIN_CAP[attn]
    if capability is None:
        try:
            import torch

            if torch.cuda.is_available():
                capability = torch.cuda.get_device_capability(0)
        except Exception:
            pass
    cap = parse_capability(capability)
    if cap is None:
        return False, f"{attn} needs a CUDA GPU"
    if need is not None and cap.__lt__(need):
        return False, f"{attn} needs compute capability {need[0]}.{need[1]} or newer (this GPU is sm_{cap[0]}{cap[1]})"
    if installed is None:
        installed = _attention_installed(attn)
    if not installed:
        if attn == "flash_attention_2":
            return False, "flash_attention_2 needs the flash-attn package, which is not installed here. Use sdpa."
        if attn == "flash_attention_3":
            return False, "flash_attention_3 needs the flash-attn-3 package (flash_attn_interface), which is not installed here. Use sdpa."
        if attn == "flash_attention_4":
            return False, "flash_attention_4 needs the flash-attn 4 package (flash-attn-4), which is not installed here. Use sdpa."
        return False, f"{attn} needs Triton for torch.compile, which is not installed here. Use sdpa."
    if attn == "flex_attention" and cap in ((12, 0), (12, 1)) and _torch_at_least(2, 14):
        return False, "flex_attention fails at the first step on consumer Blackwell (sm_120/sm_121) with torch 2.14+ (Inductor FlexAttention decode kernel); use sdpa"
    return True, ""


def choose_attention(capability: Any = None, installed: dict[str, bool] | None = None) -> str:
    '''Best attention kernel available on this GPU: FA4, FA3, FA2, else sdpa.'''
    for attn in ("flash_attention_4", "flash_attention_3", "flash_attention_2"):
        ok, _ = attention_support(attn, capability, None if installed is None else installed.get(attn, False))
        if ok:
            return attn
    return "sdpa"



def allocator_env(cuda: bool) -> dict[str, str]:
    '''Environment defaults for the CUDA allocator: expandable segments cut fragmentation.'''
    if not cuda:
        return {}
    return {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}



def interconnect_type(num_gpus: int = 2) -> str:
    '''How the GPUs talk to each other: single, nvlink or pcie.

    Parses nvidia-smi topo -m when it is available (an NV12/NV18 link in the matrix means
    an NVLink bridge); without it, or on ROCm, assume PCIe - the conservative choice.
    '''
    if num_gpus < 2:
        return "single"
    try:
        import subprocess

        out = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return "pcie"
    for line in out.splitlines():
        if line.startswith("GPU0") and "NV" in line:
            return "nvlink"
    return "pcie"



def mps_support() -> dict[str, Any]:
    '''What PyTorch MPS backend can do here: available, bf16 and torch.compile.

    bf16 is probed with a real tensor op (needs macOS 14+ and torch 2.3+); torch.compile
    is reported when torch is new enough (2.5+) for the MPS inductor.
    '''
    info: dict[str, Any] = {"available": False, "bf16": False, "compile": False}
    try:
        import torch

        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            return info
        info["available"] = True
        try:
            t = torch.ones(2, device="mps", dtype=torch.bfloat16)
            info["bf16"] = bool((t + t).sum().item() == 4.0)
        except Exception:
            info["bf16"] = False
        parts = torch.__version__.split(".")
        info["compile"] = (int(parts[0]), int(parts[1])).__ge__((2, 5))
    except Exception:
        pass
    return info
