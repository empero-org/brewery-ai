"""GPU catalog: new parts, fp8/fp4 flags, name matching and catalog consistency."""

from brewery_ai.hardware.gpus import BY_KEY, CATALOG, GPU, identify


def test_new_parts_are_in_the_catalog():
    for key in ("rtx5090_laptop", "b300", "mi325x", "h20"):
        assert key in BY_KEY
    assert BY_KEY["b300"].vram_gb == 288
    assert BY_KEY["mi325x"].vram_gb == 256
    assert BY_KEY["h20"].vram_gb == 96
    assert BY_KEY["rtx5090_laptop"].vram_gb == 24


def test_fp8_and_fp4_flags_follow_the_architecture():
    assert BY_KEY["b200"].fp8 and BY_KEY["b200"].fp4
    assert BY_KEY["b300"].fp8 and BY_KEY["b300"].fp4
    assert BY_KEY["h100"].fp8 and not BY_KEY["h100"].fp4
    assert BY_KEY["rtx4090"].fp8 and not BY_KEY["rtx4090"].fp4
    assert BY_KEY["mi325x"].fp8 and not BY_KEY["mi325x"].fp4
    assert not BY_KEY["a100_80"].fp8 and not BY_KEY["a100_80"].fp4
    assert not BY_KEY["t4"].fp8


def test_new_parts_are_identified_by_name():
    assert identify("NVIDIA B300").key == "b300"
    assert identify("NVIDIA H20").key == "h20"
    assert identify("AMD Instinct MI325X").key == "mi325x"
    assert identify("NVIDIA GeForce RTX 5090 Laptop GPU").key == "rtx5090_laptop"


def test_catalog_entries_are_consistent():
    assert len(CATALOG) == len({g.key for g in CATALOG})
    for g in CATALOG:
        assert isinstance(g, GPU)
        assert g.vram_gb > 0 and g.tflops > 0
        assert g.match
