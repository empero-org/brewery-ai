"""GPU catalog: memory, speed and approximate rental prices.

Prices are on-demand $/hour for one GPU, checked on 2026-10-04 (Runpod pricing
page; Vast.ai live offers API). Markets move — Brewery always labels these as
estimates and tells users to check the live price before renting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PRICES_CHECKED = "2026-12-14"


@dataclass(frozen=True)
class GPU:
    key: str
    name: str
    vram_gb: float
    tflops: float  # dense bf16 tensor TFLOPS (fp16 for GPUs without bf16; fp32-accumulate rate on GeForce)
    bf16: bool
    arch: str
    match: tuple[str, ...]  # lowercase substrings that identify it in nvidia-smi names
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)  # provider -> (low, typical)
    consumer: bool = False
    notes: str = ""

    @property
    def fp8(self) -> bool:
        """Whether the card has fp8 tensor cores (Ada, Hopper, Blackwell, CDNA3)."""
        return self.arch in ("Ada", "Hopper", "Blackwell", "CDNA3")

    @property
    def fp4(self) -> bool:
        """Whether the card has fp4 / NVFP4 tensor cores (Blackwell)."""
        return self.arch == "Blackwell"

    def price(self, provider: str | None = None) -> float | None:
        options = [self.prices[provider]] if provider and provider in self.prices else list(self.prices.values())
        typical = [p[1] for p in options]
        return min(typical) if typical else None


CATALOG: tuple[GPU, ...] = (
    GPU("t4", "NVIDIA T4", 16, 65, False, "Turing", ("t4",), {"vast": (0.12, 0.16)},
        notes="No bf16; free on Google Colab and Kaggle. Fine for tiny models only."),
    GPU("v100", "NVIDIA V100", 16, 125, False, "Volta", ("v100",), {"vast": (0.10, 0.13)},
        notes="No bf16 and dropped by CUDA 13 (needs cu126 PyTorch wheels)."),
    GPU("rtx3060", "RTX 3060 12GB", 12, 25.5, True, "Ampere", ("3060",), consumer=True),
    GPU("rtx4060_laptop", "RTX 4060 Laptop", 8, 15, True, "Ada", ("4060 laptop",), consumer=True,
        notes="8 GB laptop Ada part; the memory wall arrives long before the compute wall."),
    GPU("rtx3090", "RTX 3090", 24, 71, True, "Ampere", ("3090",), {"runpod": (0.22, 0.22), "vast": (0.11, 0.18)}, consumer=True,
        notes="Cheapest 24 GB card to rent."),
    GPU("rtx4090", "RTX 4090", 24, 165, True, "Ada", ("4090",), {"runpod": (0.34, 0.34), "vast": (0.27, 0.42)}, consumer=True,
        notes="Great value for LoRA/QLoRA up to ~14B."),
    GPU("rtx5090", "RTX 5090", 32, 209, True, "Blackwell", ("5090",), {"runpod": (0.69, 0.69), "vast": (0.28, 0.54)}, consumer=True),
    GPU("rtx5070ti", "RTX 5070 Ti", 16, 88, True, "Blackwell", ("5070 ti",), consumer=True),
    GPU("rtx5070ti_laptop", "RTX 5070 Ti Laptop", 12, 32, True, "Blackwell", ("5070 ti laptop",), consumer=True,
        notes="12 GB Blackwell laptop part (~140 W): about a third of the desktop card's dense bf16."),
    GPU("a10g", "NVIDIA A10G", 24, 70, True, "Ampere", ("a10g", "a10 "), {}),
    GPU("l4", "NVIDIA L4", 24, 121, True, "Ada", ("l4",), {"runpod": (0.44, 0.44), "vast": (0.33, 0.33)}),
    GPU("a6000", "RTX A6000", 48, 155, True, "Ampere", ("a6000",), {"runpod": (0.33, 0.33), "vast": (0.36, 0.40)},
        notes="48 GB for little money; slower than newer cards."),
    GPU("rtx6000ada", "RTX 6000 Ada", 48, 364, True, "Ada", ("6000 ada",), {"runpod": (0.74, 0.74), "vast": (0.52, 0.76)}),
    GPU("l40s", "NVIDIA L40S", 48, 362, True, "Ada", ("l40s",), {"runpod": (0.79, 0.79), "vast": (0.47, 0.80)}),
    GPU("a100_40", "A100 40GB", 40, 312, True, "Ampere", ("a100-sxm4-40", "a100-pcie-40", "a100 40")),
    GPU("a100_80", "A100 80GB", 80, 312, True, "Ampere", ("a100-sxm4-80", "a100 80", "a100-pcie-80", "a100 80gb"),
        {"runpod": (1.19, 1.19), "vast": (0.66, 0.95)}),
    GPU("rtxpro5000", "RTX PRO 5000 Blackwell (48GB)", 48, 250, True, "Blackwell", ("rtx pro 5000",), {},
        notes="48 GB Blackwell workstation card; plenty for small-model SFT and image LoRAs."),
    GPU("rtxpro6000", "RTX PRO 6000 (96GB)", 96, 470, True, "Blackwell", ("rtx pro 6000",), {"runpod": (1.69, 1.69), "vast": (1.00, 1.45)},
        notes="96 GB of memory at a fraction of H100 prices; good for MoE LoRA."),
    GPU("h100_pcie", "H100 PCIe", 80, 756, True, "Hopper", ("h100 pcie",), {"runpod": (1.99, 1.99), "vast": (2.13, 2.35)}),
    GPU("h100", "H100 SXM", 80, 989, True, "Hopper", ("h100 80gb hbm3", "h100 sxm", "h100"), {"runpod": (2.69, 2.69), "vast": (2.02, 3.07)}),
    GPU("h100_nvl", "H100 NVL", 94, 835, True, "Hopper", ("h100 nvl",), {"runpod": (2.59, 2.59), "vast": (2.54, 2.82)}),
    GPU("h200", "H200", 141, 989, True, "Hopper", ("h200",), {"runpod": (3.59, 3.59), "vast": (2.63, 4.50)}),
    GPU("b200", "B200", 180, 2250, True, "Blackwell", ("b200",), {"runpod": (5.98, 5.98), "vast": (6.25, 7.66)}),
    GPU("mi300x", "AMD MI300X", 192, 1307, True, "CDNA3", ("mi300x",), {},
        notes="ROCm: works with PyTorch, but bitsandbytes/QLoRA support is limited."),
    GPU("mi325x", "AMD MI325X", 256, 1307, True, "CDNA3", ("mi325x",), {},
        notes="256 GB HBM3e; fp8 tensor cores, same bf16 rate as the MI300X."),
    GPU("h20", "H20", 96, 148, True, "Hopper", ("h20",), {"vast": (0.90, 1.20)},
        notes="Export-controlled Hopper part: lots of HBM3, little compute (bf16 about a seventh of the H100)."),
    GPU("b300", "B300", 288, 2600, True, "Blackwell", ("b300",), {"runpod": (8.99, 8.99)},
        notes="Blackwell Ultra (GB300): 288 GB HBM3e and fp4 tensor cores; the biggest single card in the catalog."),
    GPU("rtx5090_laptop", "RTX 5090 Laptop", 24, 120, True, "Blackwell", ("5090 laptop",), {}, consumer=True,
        notes="24 GB GDDR7 laptop Blackwell part: about 60% of the desktop 5090 bf16, with fp4 tensor cores."),
)

BY_KEY = {g.key: g for g in CATALOG}


def identify(name: str) -> GPU | None:
    """Match an nvidia-smi / rocm-smi product name to a catalog entry."""
    lowered = name.lower()
    best: tuple[int, GPU] | None = None
    for gpu in CATALOG:
        for needle in gpu.match:
            if needle in lowered and (best is None or len(needle) > best[0]):
                best = (len(needle), gpu)
    return best[1] if best else None


def rentable(provider: str | None = None) -> list[GPU]:
    """GPUs with a known rental price, cheapest first."""
    gpus = [g for g in CATALOG if g.price(provider) is not None]
    return sorted(gpus, key=lambda g: g.price(provider) or 0)


# Unknown cards are sized from VRAM rather than assumed to be laptops: a flat value is
# pessimistic for a workstation and optimistic for a 6 GB part. Still conservative - each
# band sits under the real card of that size - but it no longer mis-sizes a whole class of
# machine. (vram_gb upper bound, dense bf16 TFLOPS)
_UNKNOWN_TFLOPS_BANDS: tuple[tuple[float, float], ...] = (
    (8, 8.0),
    (12, 18.0),
    (16, 30.0),
    (24, 50.0),
    (40, 80.0),
    (80, 130.0),
    (float("inf"), 170.0),
)
# Datacenter parts start around 40 GB; below that the consumer MFU branch is the right one.
_DATACENTER_VRAM_GB = 40.0


def generic(vram_gb: float, bf16: bool = True, tflops: float | None = None, name: str = "GPU", consumer: bool | None = None) -> GPU:
    """Stand-in for an unknown GPU so estimates still work.

    TFLOPS and the consumer/datacenter split are inferred from ``vram_gb``, because an
    unrecognised card is as likely to be a workstation part as a laptop one. Pass
    ``tflops`` or ``consumer`` to override when the caller knows better.
    """
    if tflops is None:
        bf16_tflops = next(t for limit, t in _UNKNOWN_TFLOPS_BANDS if vram_gb < limit)
        tflops = bf16_tflops if bf16 else bf16_tflops / 3
    if consumer is None:
        consumer = vram_gb < _DATACENTER_VRAM_GB
    return GPU("unknown", name, vram_gb, tflops, bf16, "unknown", (), consumer=consumer)
