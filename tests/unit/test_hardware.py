from krigagem.hardware import GIB, HardwareSnapshot, select_hardware_profile


def test_hardware_profiles_scale_workers_and_blocks() -> None:
    basic = select_hardware_profile(
        10_000,
        16,
        8,
        snapshot=HardwareSnapshot(2, 4, 3 * GIB),
    )
    intermediate = select_hardware_profile(
        10_000,
        16,
        8,
        snapshot=HardwareSnapshot(4, 8, 12 * GIB),
    )
    advanced = select_hardware_profile(
        10_000,
        16,
        8,
        snapshot=HardwareSnapshot(16, 32, 32 * GIB),
    )

    assert (basic.name, basic.workers, basic.block_size) == ("basico", 1, 10_000)
    assert (intermediate.name, intermediate.workers, intermediate.block_size) == (
        "intermediario",
        4,
        20_000,
    )
    assert (advanced.name, advanced.workers, advanced.block_size) == ("avancado", 8, 40_000)


def test_hardware_profile_respects_memory_and_worker_limits() -> None:
    constrained = select_hardware_profile(
        50_000,
        32,
        2,
        snapshot=HardwareSnapshot(8, 16, 5 * GIB),
    )

    assert constrained.name == "intermediario"
    assert constrained.workers == 2
    assert 100 <= constrained.block_size < 50_000


def test_disabled_adaptation_preserves_configured_execution() -> None:
    profile = select_hardware_profile(
        321,
        16,
        8,
        adaptive=False,
        snapshot=HardwareSnapshot(16, 32, 32 * GIB),
    )

    assert profile.name == "avancado"
    assert profile.adaptive is False
    assert profile.workers == 1
    assert profile.block_size == 321
