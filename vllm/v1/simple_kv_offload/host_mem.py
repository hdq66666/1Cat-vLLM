# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory checks for the pinned SimpleCPUOffload tier.

The CPU tier is pinned (cudaHostRegister'd) anonymous memory: it cannot be
swapped or reclaimed, so it has to fit next to everything else on the host
for the lifetime of the server.
"""

import time
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

GiB = 1024**3

# While the server starts, the other processes (model loading, CUDA graph
# capture, warmup) briefly hold extra host memory, so one MemAvailable reading
# can sit several GiB below the steady state. With the same configuration the
# reading after pinning ranged from 9.3 to 18.8 GiB on one host.
SETTLE_POLL_S = 2.0

# Where the number a floor check acts on comes from.
SOURCE_MEMINFO = "/proc/meminfo"
SOURCE_CGROUP = "cgroup memory limit"


def read_mem_available_bytes() -> int | None:
    """MemAvailable from /proc/meminfo, or None where it is not available."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    # "MemAvailable:   69222068 kB"
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _cgroup_file_cache_bytes(cgroup_root: Path) -> int:
    """Page cache charged to the cgroup that the kernel drops under pressure
    (inactive_file + active_file of memory.stat), or 0 when it cannot be read."""
    for stat_file, prefix in (
        (cgroup_root / "memory.stat", ""),  # cgroup v2
        (cgroup_root / "memory" / "memory.stat", "total_"),  # cgroup v1
    ):
        try:
            lines = stat_file.read_text().splitlines()
        except OSError:
            continue
        keys = (prefix + "inactive_file", prefix + "active_file")
        total = 0
        for line in lines:
            fields = line.split()
            if len(fields) == 2 and fields[0] in keys:
                try:
                    total += int(fields[1])
                except ValueError:
                    return 0
        return total
    return 0


def read_cgroup_headroom_bytes(
    *, meminfo_path: Path | None = None, cgroup_root: Path | None = None
) -> int | None:
    """Bytes the cgroup of this process may still charge, or None when no
    memory limit below MemTotal applies or it cannot be read.

    /proc/meminfo describes the whole host: in a container with a memory limit
    MemAvailable can be far above what the cgroup may still charge, and the
    pinned tier is charged to it. The cgroup's usage includes the page cache
    of everything read so far (the checkpoint, by the time the tier is
    pinned), which the kernel drops before the limit is hit; like
    MemAvailable, the headroom counts it as available."""
    try:
        # cgroup v2/v1 reader of the SM70 profiles: standard library only.
        from vllm.sm70_profiles.hardware import read_host_memory

        snapshot = read_host_memory(meminfo_path=meminfo_path, cgroup_root=cgroup_root)
    except (ImportError, OSError, ValueError):
        return None
    limit, usage = snapshot.cgroup_limit_bytes, snapshot.cgroup_usage_bytes
    if limit is None or usage is None:
        return None
    file_cache = _cgroup_file_cache_bytes(cgroup_root or Path("/sys/fs/cgroup"))
    return max(0, limit - max(0, usage - file_cache))


def read_host_available_bytes() -> tuple[int | None, str]:
    """Host memory the pinned tier can still take, and the source of that
    number: MemAvailable, or the cgroup headroom where a cgroup memory limit
    leaves less. (None, ...) when MemAvailable cannot be read."""
    available = read_mem_available_bytes()
    if available is None:
        return None, SOURCE_MEMINFO
    headroom = read_cgroup_headroom_bytes()
    if headroom is not None and headroom < available:
        return headroom, SOURCE_CGROUP
    return available, SOURCE_MEMINFO


def _settled_mem_available(
    needed_bytes: int, settle_s: float
) -> tuple[int | None, int | None, str]:
    """Read the available host memory until it reaches ``needed_bytes`` or
    ``settle_s`` seconds have passed. Returns (last reading, lowest reading,
    source of the last reading); (None, None, ...) when MemAvailable cannot be
    read."""
    available, source = read_host_available_bytes()
    if available is None:
        return None, None, source
    lowest = available
    deadline = time.monotonic() + settle_s
    while available < needed_bytes and time.monotonic() < deadline:
        time.sleep(min(SETTLE_POLL_S, max(0.0, deadline - time.monotonic())))
        reading, source = read_host_available_bytes()
        if reading is None:
            return None, None, source
        available = reading
        lowest = min(lowest, reading)
    return available, lowest, source


def _limit_note(source: str) -> str:
    return " under the cgroup memory limit" if source == SOURCE_CGROUP else ""


def check_host_mem_before_pinning(
    tier_bytes: int, min_available_gib: float, what: str, settle_s: float = 0.0
) -> None:
    """Refuse to pin ``tier_bytes`` if it would leave too little MemAvailable
    (or too little below a tighter cgroup memory limit).

    With ``settle_s`` > 0 a reading below the floor is retried for up to that
    many seconds, so a transient dip does not refuse the start."""
    available, lowest, source = _settled_mem_available(
        tier_bytes + int(min_available_gib * GiB), settle_s
    )
    if available is None or lowest is None:
        logger.warning("%s: MemAvailable unknown; skipping the host memory check", what)
        return
    if lowest < available:
        logger.info(
            "%s: MemAvailable rose from %.2f to %.2f GiB while waiting",
            what,
            lowest / GiB,
            available / GiB,
        )
    remaining = available - tier_bytes
    logger.info(
        "%s: MemAvailable %.2f GiB, CPU KV tier %.2f GiB, %.2f GiB would remain "
        "(minimum %.2f GiB), source: %s",
        what,
        available / GiB,
        tier_bytes / GiB,
        remaining / GiB,
        min_available_gib,
        source,
    )
    if remaining < min_available_gib * GiB:
        raise ValueError(
            f"{what}: pinning a {tier_bytes / GiB:.2f} GiB CPU KV tier would leave "
            f"{remaining / GiB:.2f} GiB MemAvailable{_limit_note(source)}, below "
            f"min_host_mem_available_gib={min_available_gib}"
            + (f" (waited {settle_s:.0f} s)" if settle_s > 0 else "")
            + ". Lower cpu_bytes_to_use or free host memory."
        )


def check_host_mem_after_pinning(
    min_available_gib: float, what: str, settle_s: float = 0.0
) -> None:
    """Refuse to continue if MemAvailable (or the headroom below a tighter
    cgroup memory limit) is below the floor after pinning.

    With ``settle_s`` > 0 a reading below the floor is retried for up to that
    many seconds, so a transient dip does not refuse the start."""
    available, lowest, source = _settled_mem_available(
        int(min_available_gib * GiB), settle_s
    )
    if available is None or lowest is None:
        return
    logger.info(
        "%s: MemAvailable %.2f GiB after pinning%s, source: %s",
        what,
        available / GiB,
        f" (lowest {lowest / GiB:.2f} GiB while waiting)" if lowest < available else "",
        source,
    )
    if available < min_available_gib * GiB:
        raise ValueError(
            f"{what}: MemAvailable{_limit_note(source)} is {available / GiB:.2f} GiB "
            f"after the CPU KV tier was pinned, below min_host_mem_available_gib="
            f"{min_available_gib}"
            + (f" (waited {settle_s:.0f} s)" if settle_s > 0 else "")
            + ". Lower cpu_bytes_to_use or free host memory."
        )
