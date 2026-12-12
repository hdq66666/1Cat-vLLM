# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SimpleCPUOffloadConnector options, transfer statistics and host memory
checks (CPU only)."""

from __future__ import annotations

import io
from pathlib import Path

import msgspec
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.v1.simple_kv_offload import host_mem
from vllm.v1.simple_kv_offload import options as kv_options
from vllm.v1.simple_kv_offload import stats as kv_stats
from vllm.v1.simple_kv_offload.options import (
    DEFAULT_CPU_CAPACITY_BYTES,
    SimpleCPUOffloadOptions,
    check_test_switches,
    parse_options,
)
from vllm.v1.simple_kv_offload.stats import SimpleCPUOffloadStats, build_stats

GiB = 1024**3


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def test_parse_options_defaults_and_production_config() -> None:
    assert parse_options(None) == SimpleCPUOffloadOptions()
    assert parse_options({}).cpu_bytes_to_use == DEFAULT_CPU_CAPACITY_BYTES

    options = parse_options(
        {
            "cpu_bytes_to_use": 32 * GiB,
            "lazy_offload": True,
            "copy_backend": "auto",
            "max_store_blocks_per_step": 16,
            "store_reserve_free_blocks": 25,
            "allow_restore": False,
            "min_host_mem_available_gib": 15,
            "host_mem_warn_gib": 12,
            "transfer_timeout_s": 60,
            "unknown_key": "ignored",
        }
    )
    assert options == SimpleCPUOffloadOptions(
        cpu_bytes_to_use=32 * GiB,
        lazy_offload=True,
        store_reserve_free_blocks=25,
    )
    assert options.cpu_bytes_per_rank(4) == 8 * GiB
    assert options.cpu_bytes_total(4) == 32 * GiB

    per_rank = parse_options(
        {"cpu_bytes_to_use": 32 * GiB, "cpu_bytes_to_use_per_rank": 6 * GiB}
    )
    assert per_rank.cpu_bytes_per_rank(4) == 6 * GiB
    assert per_rank.cpu_bytes_total(4) == 24 * GiB
    # --kv-offloading-size hands the size over as a float.
    assert parse_options({"cpu_bytes_to_use": 2.0 * GiB}).cpu_bytes_to_use == 2 * GiB
    no_reserve = parse_options({"store_reserve_free_blocks": None})
    assert no_reserve.store_reserve_free_blocks is None


@pytest.mark.parametrize(
    "extra_config",
    [
        {"lazy_offload": "yes"},
        {"lazy_offload": 2},
        {"allow_restore": None},
        {"cpu_bytes_to_use": True},
        {"cpu_bytes_to_use": 0},
        {"cpu_bytes_to_use": [1]},
        {"copy_backend": "cuda"},
        {"max_store_blocks_per_step": 0},
        {"store_reserve_free_blocks": -1},
        {"min_host_mem_available_gib": -1},
        {"transfer_timeout_s": 0.5},
        {"host_mem_warn_gib": False},
    ],
)
def test_parse_options_rejects(extra_config: dict) -> None:
    with pytest.raises(ValueError):
        parse_options(extra_config)


@pytest.mark.parametrize(
    "value,expected",
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ("True", True),
        (" false ", False),
    ],
)
def test_parse_options_boolean_spellings(value, expected) -> None:
    # bool("false") would be True; only unambiguous spellings are accepted.
    assert parse_options({"lazy_offload": value}).lazy_offload is expected
    assert parse_options({"allow_restore": value}).allow_restore is expected


def test_parse_cpu_hit_admission_options() -> None:
    options = parse_options(
        {"cpu_hit_admission_wait_s": 0, "cpu_hit_admission_margin_blocks": 3}
    )
    assert options.cpu_hit_admission_wait_s == 0.0
    assert options.cpu_hit_admission_margin_blocks == 3
    assert parse_options({}).cpu_hit_admission_wait_s == 10.0
    assert parse_options({}).cpu_hit_admission_max_wait_s == 60.0
    options = parse_options({"cpu_hit_admission_max_wait_s": 5})
    assert options.cpu_hit_admission_max_wait_s == 5.0
    assert parse_options({}).cpu_hit_admission_margin_blocks is None
    assert (
        parse_options(
            {"cpu_hit_admission_margin_blocks": None}
        ).cpu_hit_admission_margin_blocks
        is None
    )
    diag = parse_options(
        {"freed_block_quarantine_steps": 4, "log_transfer_blocks": True}
    )
    assert diag.freed_block_quarantine_steps == 4 and diag.log_transfer_blocks
    assert parse_options({}).freed_block_quarantine_steps == 0
    timing = parse_options(
        {"debug_host_sleep_ms": 1.5, "debug_gpu_sleep_cycles": 2000000}
    )
    assert timing.debug_host_sleep_ms == 1.5
    assert timing.debug_gpu_sleep_cycles == 2000000
    assert parse_options({}).debug_host_sleep_ms == 0.0
    assert parse_options({}).debug_gpu_sleep_cycles == 0
    assert parse_options({}).probe_every == 1
    assert parse_options({"probe_every": 100}).probe_every == 100
    with pytest.raises(ValueError, match="probe_every"):
        parse_options({"probe_every": 0})
    with pytest.raises(ValueError, match="cpu_hit_admission_wait_s"):
        parse_options({"cpu_hit_admission_wait_s": -1})
    with pytest.raises(ValueError, match="cpu_hit_admission_margin_blocks"):
        parse_options({"cpu_hit_admission_margin_blocks": -1})


def test_test_switches_need_test_mode(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_SIMPLE_KV_OFFLOAD_TEST_MODE", raising=False)
    check_test_switches()
    monkeypatch.setenv("VLLM_SIMPLE_KV_OFFLOAD_TEST_UNORDERED_LOAD", "1")
    monkeypatch.setenv("VLLM_SIMPLE_KV_OFFLOAD_DEBUG_ZERO_DELAY_CYCLES", "1000")
    with pytest.raises(ValueError, match="TEST_MODE"):
        check_test_switches()
    # Outside test mode the switches read as their off value.
    assert kv_options.test_switch("VLLM_SIMPLE_KV_OFFLOAD_TEST_UNORDERED_LOAD") is False
    assert kv_options.test_switch("VLLM_SIMPLE_KV_OFFLOAD_DEBUG_ZERO_DELAY_CYCLES") == 0

    monkeypatch.setenv("VLLM_SIMPLE_KV_OFFLOAD_TEST_MODE", "1")
    check_test_switches()
    assert kv_options.test_switch("VLLM_SIMPLE_KV_OFFLOAD_TEST_UNORDERED_LOAD") is True
    delay = kv_options.test_switch("VLLM_SIMPLE_KV_OFFLOAD_DEBUG_ZERO_DELAY_CYCLES")
    assert delay == 1000
    with pytest.raises(AssertionError):
        kv_options.test_switch("VLLM_SIMPLE_KV_OFFLOAD_VERIFY")


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
def _worker_stats(rank: int) -> SimpleCPUOffloadStats:
    stats = SimpleCPUOffloadStats()
    stats.add(kv_stats.LOAD_EVENTS)
    stats.add(kv_stats.LOAD_BLOCKS, 10)
    stats.add(kv_stats.LOAD_BYTES, 10 * 1024**2)
    stats.add(kv_stats.LOAD_DMA_MS_SUM, 2.0)
    stats.add(kv_stats.LOAD_DMA_MS_MAX, 1.0 + rank)
    stats.add(kv_stats.LOAD_READY_MS_SUM, 3.0)
    stats.add(kv_stats.LOAD_READY_MS_MAX, 3.0)
    stats.add(kv_stats.HOST_MEM_AVAILABLE_GIB_MIN, 20.0 - rank)
    stats.add(kv_stats.CPU_USED_BLOCKS_LAST, rank)
    return stats


def test_stats_merge_rules() -> None:
    stats = SimpleCPUOffloadStats()
    assert stats.is_empty()
    for value in (3, 1, 2):
        stats.add(kv_stats.STORE_DMA_MS_MAX, value)
        stats.add(kv_stats.HOST_MEM_AVAILABLE_GIB_MIN, value)
        stats.add(kv_stats.STORE_PINS_LAST, value)
        stats.add(kv_stats.STORE_BLOCKS, value)
    assert stats.data == {
        kv_stats.STORE_DMA_MS_MAX: 3,
        kv_stats.HOST_MEM_AVAILABLE_GIB_MIN: 1,
        kv_stats.STORE_PINS_LAST: 2,
        kv_stats.STORE_BLOCKS: 6,
    }
    snapshot = stats.clone_and_reset()
    assert stats.data == {} and stats.is_empty()
    assert snapshot.data[kv_stats.STORE_BLOCKS] == 6


def test_stats_aggregate_over_ranks_and_reduce() -> None:
    merged = _worker_stats(0)
    for rank in range(1, 4):
        merged = merged.aggregate(_worker_stats(rank))
    assert isinstance(merged, SimpleCPUOffloadStats)
    data = merged.data
    assert data[kv_stats.LOAD_EVENTS] == 4
    assert data[kv_stats.LOAD_BYTES] == 40 * 1024**2
    assert data[kv_stats.LOAD_DMA_MS_SUM] == 8.0
    assert data[kv_stats.LOAD_DMA_MS_MAX] == 4.0
    assert data[kv_stats.HOST_MEM_AVAILABLE_GIB_MIN] == 17.0
    assert data[kv_stats.CPU_USED_BLOCKS_LAST] == 3

    reduced = merged.reduce()
    assert reduced["load_events"] == 4
    assert reduced["load_blocks"] == 40
    assert reduced["load_GiB"] == round(40 / 1024, 3)
    assert reduced["load_GBps"] == round(40 * 1024**2 / 1e6 / 8.0, 2)
    assert reduced["load_dma_ms_avg"] == 2.0
    assert reduced["load_dma_ms_max"] == 4.0
    assert reduced["load_ready_ms_avg"] == 3.0
    assert "store_events" not in reduced
    assert reduced[kv_stats.HOST_MEM_AVAILABLE_GIB_MIN] == 17.0
    assert reduced[kv_stats.CPU_USED_BLOCKS_LAST] == 3


def test_reduce_passes_every_counter_through() -> None:
    stats = SimpleCPUOffloadStats()
    stats.add(kv_stats.CPU_HITS_DEFERRED, 3)
    stats.add(kv_stats.CPU_HIT_WAIT_S_MAX, 1.234)
    stats.add(kv_stats.LOAD_DST_YOUNG, 5)
    stats.add(kv_stats.LOAD_BYTES, 10)  # a raw input of a derived value
    out = stats.reduce()
    assert out[kv_stats.CPU_HITS_DEFERRED] == 3
    assert out[kv_stats.CPU_HIT_WAIT_S_MAX] == 1.23
    assert out[kv_stats.LOAD_DST_YOUNG] == 5
    assert kv_stats.LOAD_BYTES not in out


def test_build_kv_connector_stats_round_trip() -> None:
    stats = _worker_stats(1)
    for payload in (
        dict(stats.data),
        msgspec.msgpack.decode(msgspec.msgpack.encode(stats.data)),
    ):
        rebuilt = SimpleCPUOffloadConnector.build_kv_connector_stats(data=payload)
        assert isinstance(rebuilt, SimpleCPUOffloadStats)
        assert rebuilt.data == stats.data
        assert rebuilt.reduce() == stats.reduce()
    empty = SimpleCPUOffloadConnector.build_kv_connector_stats()
    assert isinstance(empty, SimpleCPUOffloadStats) and empty.is_empty()
    assert build_stats(None).data == {}


# ---------------------------------------------------------------------------
# Host memory
# ---------------------------------------------------------------------------
# The real reader: the fixture below replaces the module attribute.
_read_cgroup_headroom_bytes = host_mem.read_cgroup_headroom_bytes


@pytest.fixture(autouse=True)
def _no_cgroup_limit(monkeypatch) -> None:
    """The checks below set MemAvailable: a cgroup memory limit of the machine
    running the tests must not tighten it."""
    monkeypatch.setattr(host_mem, "read_cgroup_headroom_bytes", lambda: None)


def test_read_mem_available_bytes(monkeypatch) -> None:
    meminfo = "MemTotal:       263842396 kB\nMemAvailable:   69222068 kB\n"
    monkeypatch.setattr(
        host_mem, "open", lambda path: io.StringIO(meminfo), raising=False
    )
    assert host_mem.read_mem_available_bytes() == 69222068 * 1024

    monkeypatch.setattr(
        host_mem, "open", lambda path: io.StringIO("MemTotal: 1 kB\n"), raising=False
    )
    assert host_mem.read_mem_available_bytes() is None

    def missing(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(host_mem, "open", missing, raising=False)
    assert host_mem.read_mem_available_bytes() is None


def test_host_mem_checks(monkeypatch) -> None:
    available: list[int | None] = [50 * GiB]
    monkeypatch.setattr(host_mem, "read_mem_available_bytes", lambda: available[0])

    # 50 - 32 = 18 GiB would remain: above the 15 GiB floor.
    host_mem.check_host_mem_before_pinning(32 * GiB, 15.0, "test")
    available[0] = 46 * GiB
    with pytest.raises(ValueError, match="min_host_mem_available_gib"):
        host_mem.check_host_mem_before_pinning(32 * GiB, 15.0, "test")
    host_mem.check_host_mem_after_pinning(15.0, "test")
    available[0] = 14 * GiB
    with pytest.raises(ValueError, match="after the CPU KV"):
        host_mem.check_host_mem_after_pinning(15.0, "test")

    # Unknown MemAvailable never blocks startup.
    available[0] = None
    host_mem.check_host_mem_before_pinning(32 * GiB, 15.0, "test")
    host_mem.check_host_mem_after_pinning(15.0, "test")


class _FakeTime:
    """Fake clock and sleep for the settle loop."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _readings(monkeypatch, values: list[float | None], fake: _FakeTime) -> None:
    """MemAvailable readings in GiB, one per read; the last one repeats."""
    remaining = list(values)

    def read() -> int | None:
        value = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return None if value is None else int(value * GiB)

    monkeypatch.setattr(host_mem, "read_mem_available_bytes", read)
    monkeypatch.setattr(host_mem.time, "monotonic", fake.clock)
    monkeypatch.setattr(host_mem.time, "sleep", fake.sleep)


def test_after_pinning_waits_out_a_transient_dip(monkeypatch) -> None:
    # Seen on the V100 host: 9.3 GiB right after pinning, 17.5 on another start.
    fake = _FakeTime()
    _readings(monkeypatch, [9.3, 9.6, 12.4], fake)
    host_mem.check_host_mem_after_pinning(10.0, "test", settle_s=60.0)
    assert fake.now == 2 * host_mem.SETTLE_POLL_S


def test_after_pinning_still_refuses_memory_that_stays_short(monkeypatch) -> None:
    fake = _FakeTime()
    _readings(monkeypatch, [9.3, 9.4, 9.2], fake)
    with pytest.raises(ValueError, match=r"after the CPU KV.*waited 60 s"):
        host_mem.check_host_mem_after_pinning(10.0, "test", settle_s=60.0)
    assert fake.now == pytest.approx(60.0)


def test_before_pinning_waits_for_room_for_the_tier(monkeypatch) -> None:
    fake = _FakeTime()
    # 48 GiB tier, 10 GiB floor: needs 58 GiB; 56.3 at first, 59.1 later.
    _readings(monkeypatch, [56.3, 59.1], fake)
    host_mem.check_host_mem_before_pinning(48 * GiB, 10.0, "test", settle_s=60.0)
    assert fake.now == host_mem.SETTLE_POLL_S

    fake = _FakeTime()
    _readings(monkeypatch, [54.1], fake)
    with pytest.raises(ValueError, match=r"would leave 6\.10 GiB.*waited 60 s"):
        host_mem.check_host_mem_before_pinning(48 * GiB, 10.0, "test", settle_s=60.0)


def test_settle_zero_reads_once(monkeypatch) -> None:
    fake = _FakeTime()
    _readings(monkeypatch, [9.3, 50.0], fake)
    with pytest.raises(ValueError, match="after the CPU KV"):
        host_mem.check_host_mem_after_pinning(10.0, "test", settle_s=0.0)
    assert fake.sleeps == []


def test_unknown_mem_available_while_waiting_does_not_block(monkeypatch) -> None:
    fake = _FakeTime()
    _readings(monkeypatch, [9.3, None], fake)
    host_mem.check_host_mem_after_pinning(10.0, "test", settle_s=60.0)


def test_settle_option_parsing() -> None:
    assert parse_options({}).host_mem_settle_s == 60.0
    assert parse_options({"host_mem_settle_s": 0}).host_mem_settle_s == 0.0
    with pytest.raises(ValueError):
        parse_options({"host_mem_settle_s": -1})


# ---------------------------------------------------------------------------
# Host memory below a cgroup memory limit
# ---------------------------------------------------------------------------
def _host_files(
    tmp_path: Path,
    *,
    limit: int | str | None,
    usage: int | None,
    stat: dict[str, int] | None = None,
    v1: bool = False,
) -> tuple[Path, Path]:
    """A /proc/meminfo of a 128 GiB host and a cgroup v2 (or v1) directory."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal:       {128 * GiB // 1024} kB\n"
        f"MemAvailable:   {100 * GiB // 1024} kB\n"
    )
    cgroup = tmp_path / "cgroup"
    base = cgroup / "memory" if v1 else cgroup
    base.mkdir(parents=True)
    limit_name, usage_name = (
        ("memory.limit_in_bytes", "memory.usage_in_bytes")
        if v1
        else ("memory.max", "memory.current")
    )
    if limit is not None:
        (base / limit_name).write_text(f"{limit}\n")
    if usage is not None:
        (base / usage_name).write_text(f"{usage}\n")
    if stat is not None:
        (base / "memory.stat").write_text(
            "".join(f"{key} {value}\n" for key, value in stat.items())
        )
    return meminfo, cgroup


def test_cgroup_headroom_counts_page_cache_as_available(tmp_path) -> None:
    # 64 GiB limit, 40 GiB charged; 12 GiB of that is page cache the kernel
    # drops before the limit is hit (shared memory is not).
    stat = {
        "anon": 26 * GiB,
        "file": 14 * GiB,
        "shmem": 2 * GiB,
        "inactive_anon": 20 * GiB,
        "active_anon": 8 * GiB,
        "inactive_file": 10 * GiB,
        "active_file": 2 * GiB,
    }
    meminfo, cgroup = _host_files(tmp_path, limit=64 * GiB, usage=40 * GiB, stat=stat)
    assert (
        _read_cgroup_headroom_bytes(meminfo_path=meminfo, cgroup_root=cgroup)
        == 36 * GiB
    )


def test_cgroup_headroom_without_memory_stat(tmp_path) -> None:
    meminfo, cgroup = _host_files(tmp_path, limit=64 * GiB, usage=40 * GiB)
    assert (
        _read_cgroup_headroom_bytes(meminfo_path=meminfo, cgroup_root=cgroup)
        == 24 * GiB
    )


def test_cgroup_headroom_never_exceeds_the_limit(tmp_path) -> None:
    stat = {"inactive_file": 50 * GiB, "active_file": 0}
    meminfo, cgroup = _host_files(tmp_path, limit=64 * GiB, usage=40 * GiB, stat=stat)
    assert (
        _read_cgroup_headroom_bytes(meminfo_path=meminfo, cgroup_root=cgroup)
        == 64 * GiB
    )


def test_cgroup_headroom_cgroup_v1(tmp_path) -> None:
    # v1 lists the cgroup's own counters and the hierarchical totals.
    stat = {
        "inactive_file": 1 * GiB,
        "active_file": 1 * GiB,
        "total_inactive_file": 6 * GiB,
        "total_active_file": 2 * GiB,
    }
    meminfo, cgroup = _host_files(
        tmp_path, limit=48 * GiB, usage=40 * GiB, stat=stat, v1=True
    )
    assert (
        _read_cgroup_headroom_bytes(meminfo_path=meminfo, cgroup_root=cgroup)
        == 16 * GiB
    )


@pytest.mark.parametrize(
    ("limit", "usage", "v1"),
    [
        ("max", 40 * GiB, False),  # cgroup v2 without a limit
        (None, None, False),  # no memory controller files at all
        (256 * GiB, 40 * GiB, False),  # a limit above MemTotal does not apply
        (0x7FFFFFFFFFFFF000, 40 * GiB, True),  # cgroup v1 "unlimited"
        (64 * GiB, None, False),  # usage unknown
    ],
    ids=["v2-max", "no-files", "above-memtotal", "v1-unlimited", "no-usage"],
)
def test_cgroup_headroom_is_none_without_an_applicable_limit(
    tmp_path, limit, usage, v1
) -> None:
    meminfo, cgroup = _host_files(tmp_path, limit=limit, usage=usage, v1=v1)
    assert _read_cgroup_headroom_bytes(meminfo_path=meminfo, cgroup_root=cgroup) is None


@pytest.fixture
def host_mem_log(monkeypatch) -> list[str]:
    """Rendered log lines of the host memory checks."""
    lines: list[str] = []

    class _Logger:
        def info(self, msg: str, *args) -> None:
            lines.append(msg % args)

        warning = info

    monkeypatch.setattr(host_mem, "logger", _Logger())
    return lines


def test_floor_checks_take_the_tighter_of_meminfo_and_cgroup(
    monkeypatch, host_mem_log
) -> None:
    headroom: list[int | None] = [60 * GiB]
    monkeypatch.setattr(host_mem, "read_mem_available_bytes", lambda: 100 * GiB)
    monkeypatch.setattr(host_mem, "read_cgroup_headroom_bytes", lambda: headroom[0])

    # 60 GiB below the cgroup limit - 32 GiB tier = 28 GiB: above the floor.
    host_mem.check_host_mem_before_pinning(32 * GiB, 15.0, "test")
    assert host_mem_log == [
        (
            "test: MemAvailable 60.00 GiB, CPU KV tier 32.00 GiB, 28.00 GiB would "
            "remain (minimum 15.00 GiB), source: cgroup memory limit"
        )
    ]
    host_mem.check_host_mem_after_pinning(15.0, "test")
    assert host_mem_log[-1] == (
        "test: MemAvailable 60.00 GiB after pinning, source: cgroup memory limit"
    )

    # The host still has 100 GiB, the cgroup 46: 14 GiB would remain.
    headroom[0] = 46 * GiB
    with pytest.raises(
        ValueError,
        match=r"would leave 14\.00 GiB MemAvailable under the cgroup memory limit, "
        r"below min_host_mem_available_gib=15\.0\.",
    ):
        host_mem.check_host_mem_before_pinning(32 * GiB, 15.0, "test")
    headroom[0] = 14 * GiB
    with pytest.raises(
        ValueError,
        match=r"MemAvailable under the cgroup memory limit is 14\.00 GiB "
        r"after the CPU KV tier was pinned",
    ):
        host_mem.check_host_mem_after_pinning(15.0, "test")

    # A limit that leaves more than MemAvailable, or no limit: /proc/meminfo.
    for looser in (120 * GiB, None):
        headroom[0] = looser
        host_mem_log.clear()
        host_mem.check_host_mem_before_pinning(32 * GiB, 15.0, "test")
        host_mem.check_host_mem_after_pinning(15.0, "test")
        assert host_mem_log == [
            (
                "test: MemAvailable 100.00 GiB, CPU KV tier 32.00 GiB, 68.00 GiB "
                "would remain (minimum 15.00 GiB), source: /proc/meminfo"
            ),
            "test: MemAvailable 100.00 GiB after pinning, source: /proc/meminfo",
        ]


def test_settle_loop_follows_the_cgroup_headroom(monkeypatch, host_mem_log) -> None:
    fake = _FakeTime()
    _readings(monkeypatch, [100.0], fake)
    headroom = [9.3, 9.6, 12.4]
    monkeypatch.setattr(
        host_mem,
        "read_cgroup_headroom_bytes",
        lambda: int((headroom.pop(0) if len(headroom) > 1 else headroom[0]) * GiB),
    )
    host_mem.check_host_mem_after_pinning(10.0, "test", settle_s=60.0)
    assert fake.now == 2 * host_mem.SETTLE_POLL_S
    assert host_mem_log == [
        (
            "test: MemAvailable 12.40 GiB after pinning (lowest 9.30 GiB while "
            "waiting), source: cgroup memory limit"
        )
    ]


def test_unknown_mem_available_does_not_consult_the_cgroup(monkeypatch) -> None:
    def unexpected() -> int | None:
        raise AssertionError("the cgroup reader must not replace MemAvailable")

    monkeypatch.setattr(host_mem, "read_mem_available_bytes", lambda: None)
    monkeypatch.setattr(host_mem, "read_cgroup_headroom_bytes", unexpected)
    host_mem.check_host_mem_before_pinning(32 * GiB, 15.0, "test")
    host_mem.check_host_mem_after_pinning(15.0, "test")
