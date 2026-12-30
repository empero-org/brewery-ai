"""Hardware/kernel-stack checks and the GPU catalog entries they depend on."""

from brewery_ai.hardware import gpus
from brewery_ai.hardware.kernels import (
    arch_supported,
    kernel_warnings,
    parse_capability,
    triton_min_version,
    version_tuple,
)


def test_parse_capability_accepts_every_shape():
    assert parse_capability("12.0") == (12, 0)
    assert parse_capability("8") == (8, 0)
    assert parse_capability((12, 0)) == (12, 0)
    assert parse_capability(8.9) == (8, 9)
    assert parse_capability(None) is None
    assert parse_capability("nonsense") is None


def test_version_tuple_stops_at_the_first_non_numeric_part():
    assert version_tuple("3.7.1") == (3, 7, 1)
    assert version_tuple("2.10.0+cu128") == (2, 10, 0)
    assert version_tuple("3.9") == (3, 9)


def test_arch_supported_exact_sass_match():
    assert arch_supported("12.0", ["sm_90", "sm_120"]) is True


def test_arch_supported_missing_arch():
    assert arch_supported("12.0", ["sm_70", "sm_90"]) is False


def test_arch_supported_ptx_fallback_only_goes_forward():
    # compute_90 PTX can JIT on a newer card ...
    assert arch_supported("12.0", ["compute_90"]) is True
    # ... but compute_120 cannot run on an older one
    assert arch_supported("9.0", ["compute_120"]) is False


def test_arch_supported_unknown_without_data():
    assert arch_supported(None, ["sm_90"]) is None
    assert arch_supported("12.0", None) is None


def test_triton_floor_only_for_modern_generations():
    assert triton_min_version("12.0") == (3, 9, 0)
    assert triton_min_version("9.0") == (3, 9, 0)
    assert triton_min_version("8.6") is None


def test_warnings_are_silent_when_everything_is_current():
    assert kernel_warnings(
        capability="12.0", arch_list=["sm_120"], torch_version="2.11.0", triton_version="3.9.0", fla_installed=False
    ) == []


def test_warns_when_the_wheel_has_no_kernels_for_the_card():
    out = kernel_warnings(capability="12.0", arch_list=["sm_90"], torch_version="2.9.0", triton_version="3.9.0", fla_installed=False)
    assert len(out) == 1 and "sm_120" in out[0]


def test_warns_when_triton_is_too_old_for_the_gpu():
    out = kernel_warnings(capability="12.0", arch_list=["sm_120"], torch_version="2.11.0", triton_version="3.7.1", fla_installed=False)
    assert len(out) == 1 and "Triton 3.7.1" in out[0]


def test_warns_when_fla_cpp_extensions_are_skipped():
    out = kernel_warnings(capability="12.0", arch_list=["sm_120"], torch_version="2.10.0+cu128", triton_version="3.9.0", fla_installed=True)
    assert len(out) == 1 and "fla" in out[0]


def test_no_fla_warning_when_it_is_not_installed():
    out = kernel_warnings(capability="12.0", arch_list=["sm_120"], torch_version="2.10.0", triton_version="3.9.0", fla_installed=False)
    assert out == []


def test_laptop_5070_ti_is_identified_not_fallen_back():
    hit = gpus.identify("NVIDIA GeForce RTX 5070 Ti Laptop GPU")
    assert hit is not None and hit.key == "rtx5070ti_laptop"
    assert hit.consumer is True


def test_desktop_and_laptop_5070_ti_stay_distinct():
    assert gpus.identify("NVIDIA GeForce RTX 5070 Ti").key == "rtx5070ti"
    assert gpus.identify("NVIDIA GeForce RTX 5070 Ti Laptop GPU").key == "rtx5070ti_laptop"


def test_generic_gpu_is_conservative():
    g = gpus.generic(12)
    assert g.tflops == 30.0 and g.consumer is True


def test_train_flags_parse():
    from brewery_ai.cli import _parser

    ns = _parser().parse_args(["train", "job.yaml", "--compile", "--compile-mode", "max-autotune", "--attn", "sdpa", "--workers", "4"])
    assert ns.compile is True
    assert ns.compile_mode == "max-autotune"
    assert ns.attn == "sdpa"
    assert ns.workers == 4


def test_runtime_settings_carry_the_new_knobs():
    from brewery_ai.train.config import RuntimeSettings

    r = RuntimeSettings()
    assert r.num_workers == 0 and r.compile_mode is None
    assert RuntimeSettings(num_workers=4, compile_mode="max-autotune").num_workers == 4