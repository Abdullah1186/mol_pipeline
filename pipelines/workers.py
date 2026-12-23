"""How many pool workers this machine can actually afford.

`multiprocessing.Pool()` with no argument uses `os.cpu_count()`, which
inside a container reports the **host's** cores — not the container's
CPU quota and not its memory limit. On a small deployed instance that
asks for (say) 32 worker processes, each a fresh interpreter importing
torch, RDKit and PoseBusters. The box runs out of memory or PIDs, and
the symptom surfaces somewhere else entirely: the Streamlit server in
the parent process fails with

    RuntimeError: can't start new thread

which looks like a threading bug and is really a fork bomb one layer
down. Observed on Railway after a geometry run.

So: ask the cgroup, not the kernel, and cap by memory as well as CPU,
because a worker's cost here is mostly RSS. Returning 1 is a normal
answer — callers run serially in-process rather than paying spawn cost
for a single worker.

`MOL_PIPELINE_WORKERS` replaces the default worker ceiling, for when
the operator knows better than this heuristic. It is a ceiling, not a
command: the CPU quota, the memory budget and the task count still
apply on top of it, so setting it high on a small pod does not start
workers that cannot fit. Setting it low is always honoured.
"""

from __future__ import annotations

import os
from pathlib import Path

# Parent process, interpreter, and the molecules it is holding. Workers
# get what is left.
PARENT_RESERVE_MB = 512

# Never fan out further than this regardless of core count: the steps
# here are memory- and import-heavy, and the returns flatten early.
MAX_WORKERS = 8

V2_CPU = Path("/sys/fs/cgroup/cpu.max")
V1_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
V1_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
V2_MEM = Path("/sys/fs/cgroup/memory.max")
V1_MEM = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cgroup_cpus() -> float | None:
    """CPU quota in cores, or None when unlimited/unreadable."""
    v2 = _read(V2_CPU)
    if v2:
        quota, _, period = v2.partition(" ")
        if quota != "max" and period:
            try:
                q, p = int(quota), int(period)
                if q > 0 and p > 0:
                    return q / p
            except ValueError:
                pass

    quota_s, period_s = _read(V1_QUOTA), _read(V1_PERIOD)
    if quota_s and period_s:
        try:
            q, p = int(quota_s), int(period_s)
            if q > 0 and p > 0:
                return q / p
        except ValueError:
            pass
    return None


def cgroup_memory_mb() -> float | None:
    """Memory limit in MB, or None when unlimited/unreadable."""
    for path in (V2_MEM, V1_MEM):
        raw = _read(path)
        if not raw or raw == "max":
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        # cgroup v1 writes a sentinel near 2**63 to mean "no limit".
        if value <= 0 or value >= 1 << 62:
            continue
        return value / (1024 * 1024)
    return None


def available_cpus() -> int:
    """Cores this process may actually use."""
    quota = cgroup_cpus()
    if quota is not None:
        return max(1, int(quota))
    # Respects taskset/affinity, unlike os.cpu_count(). Linux only.
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def pool_size(per_worker_mb: float, n_tasks: int | None = None) -> int:
    """Workers to start for a step whose worker costs `per_worker_mb`.

    1 means "do not pool". `n_tasks` caps it: no point starting more
    workers than there are chunks to hand out.

    `MOL_PIPELINE_WORKERS` raises or lowers the default MAX_WORKERS
    ceiling and nothing else. It deliberately does NOT return early:
    doing so skipped the memory budget and the task cap below, so
    `MOL_PIPELINE_WORKERS=8` on a 2 GB pod started 8 workers that did
    not fit, and started 8 for a job with 3 chunks. Every limit is a
    minimum, so the smallest one wins however the ceiling is set.
    """
    ceiling = MAX_WORKERS
    override = os.environ.get("MOL_PIPELINE_WORKERS")
    if override:
        try:
            ceiling = max(1, int(override))
        except ValueError:
            pass

    size = min(available_cpus(), ceiling)

    limit_mb = cgroup_memory_mb()
    if limit_mb is not None:
        spare = limit_mb - PARENT_RESERVE_MB
        affordable = int(spare // per_worker_mb) if per_worker_mb > 0 else size
        # Below one affordable worker, serial is the only safe answer.
        size = max(1, min(size, affordable))

    if n_tasks is not None:
        size = max(1, min(size, n_tasks))
    return max(1, size)


# ---------------------------------------------------------------------------
# Startup diagnostics
#
# Printed once per process. The point is the gap between os.cpu_count()
# and the real quota: that gap is what a bare Pool() would have spawned
# into, and it is invisible from inside the app any other way.
# ---------------------------------------------------------------------------
_LOGGED = False


def describe() -> str:
    """One line naming every limit this module could detect."""
    quota = cgroup_cpus()
    mem = cgroup_memory_mb()
    host = os.cpu_count() or 1
    try:
        affinity: int | None = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None

    parts = [
        f"host_cpus={host}",
        f"affinity={affinity if affinity is not None else 'n/a'}",
        f"cgroup_cpu_quota={quota if quota is not None else 'none'}",
        f"cgroup_memory={f'{mem:.0f}MB' if mem is not None else 'none'}",
        f"usable_cpus={available_cpus()}",
        f"workers(geometry)={pool_size(600)}",
        f"workers(fingerprint)={pool_size(250)}",
    ]
    override = os.environ.get("MOL_PIPELINE_WORKERS")
    if override:
        parts.append(f"MOL_PIPELINE_WORKERS={override!r}")
    return "[workers] " + "  ".join(parts)


def log_once(where: str = "") -> None:
    """Print `describe()` the first time it is called in this process."""
    global _LOGGED
    if _LOGGED:
        return
    _LOGGED = True
    tag = f" ({where})" if where else ""
    print(f"{describe()}{tag}", flush=True)
