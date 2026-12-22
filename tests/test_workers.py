"""Pool sizing under container limits.

The bug these cover: `multiprocessing.Pool()` with no argument asks
`os.cpu_count()`, which reports the HOST's cores inside a container. A
deployed instance was asked for one torch+RDKit+PoseBusters worker per
host core, ran out of memory, and the Streamlit server in the parent
died with `RuntimeError: can't start new thread`.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from pipelines import workers


def fake_cgroup(tmp: Path, *, cpu_max=None, mem_max=None,
                v1_quota=None, v1_period=None, v1_mem=None):
    """Point the module at files we control."""
    paths = {}
    def write(name, value):
        p = tmp / name
        p.write_text(value)
        return p
    missing = tmp / "does-not-exist"
    paths["V2_CPU"] = write("cpu.max", cpu_max) if cpu_max else missing
    paths["V2_MEM"] = write("memory.max", mem_max) if mem_max else missing
    paths["V1_QUOTA"] = write("quota", v1_quota) if v1_quota else missing
    paths["V1_PERIOD"] = write("period", v1_period) if v1_period else missing
    paths["V1_MEM"] = write("limit", v1_mem) if v1_mem else missing
    return mock.patch.multiple(workers, **paths)


class CgroupTest(unittest.TestCase):
    def setUp(self):
        import tempfile, shutil
        self.tmp = Path(tempfile.mkdtemp(prefix="cgroup_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # A stray override in the environment would mask every assertion.
        self.addCleanup(os.environ.pop, "MOL_PIPELINE_WORKERS", None)
        os.environ.pop("MOL_PIPELINE_WORKERS", None)

    def test_cgroup_v2_cpu_quota_is_read(self):
        with fake_cgroup(self.tmp, cpu_max="200000 100000"):
            self.assertEqual(workers.cgroup_cpus(), 2.0)
            self.assertEqual(workers.available_cpus(), 2)

    def test_cgroup_v2_unlimited_cpu(self):
        with fake_cgroup(self.tmp, cpu_max="max 100000"):
            self.assertIsNone(workers.cgroup_cpus())

    def test_cgroup_v1_cpu_quota_is_read(self):
        with fake_cgroup(self.tmp, v1_quota="150000", v1_period="100000"):
            self.assertEqual(workers.cgroup_cpus(), 1.5)
            self.assertEqual(workers.available_cpus(), 1)

    def test_cgroup_v1_unlimited_sentinel_is_ignored(self):
        """v1 writes a number near 2**63 to mean 'no limit'."""
        with fake_cgroup(self.tmp, v1_mem=str(2 ** 63 - 1)):
            self.assertIsNone(workers.cgroup_memory_mb())

    def test_memory_limit_is_read(self):
        with fake_cgroup(self.tmp, mem_max=str(1024 * 1024 * 1024)):
            self.assertAlmostEqual(workers.cgroup_memory_mb(), 1024.0)

    def test_garbage_values_do_not_raise(self):
        with fake_cgroup(self.tmp, cpu_max="nonsense", mem_max="nonsense"):
            self.assertIsNone(workers.cgroup_cpus())
            self.assertIsNone(workers.cgroup_memory_mb())
            self.assertGreaterEqual(workers.pool_size(600), 1)


class PoolSizeTest(unittest.TestCase):
    def setUp(self):
        import tempfile, shutil
        self.tmp = Path(tempfile.mkdtemp(prefix="poolsize_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(os.environ.pop, "MOL_PIPELINE_WORKERS", None)
        os.environ.pop("MOL_PIPELINE_WORKERS", None)

    def test_small_container_runs_serial(self):
        """512 MB with 8 host cores: one geometry worker does not fit
        beside the parent, so the answer must be 1, not 8."""
        with fake_cgroup(self.tmp, cpu_max="800000 100000",
                         mem_max=str(512 * 1024 * 1024)):
            self.assertEqual(workers.pool_size(workers_mb := 600), 1)
            del workers_mb

    def test_memory_caps_below_cpu_count(self):
        """4 cores but only enough RAM for 2 workers -> 2."""
        with fake_cgroup(self.tmp, cpu_max="400000 100000",
                         mem_max=str((512 + 2 * 600) * 1024 * 1024)):
            self.assertEqual(workers.pool_size(600), 2)

    def test_cpu_caps_below_memory(self):
        """Plenty of RAM, 2 cores -> 2."""
        with fake_cgroup(self.tmp, cpu_max="200000 100000",
                         mem_max=str(64 * 1024 * 1024 * 1024)):
            self.assertEqual(workers.pool_size(600), 2)

    def test_never_exceeds_the_cap(self):
        with fake_cgroup(self.tmp, cpu_max="6400000 100000",
                         mem_max=str(256 * 1024 * 1024 * 1024)):
            self.assertEqual(workers.pool_size(600), workers.MAX_WORKERS)

    def test_task_count_caps_workers(self):
        with fake_cgroup(self.tmp, cpu_max="800000 100000",
                         mem_max=str(64 * 1024 * 1024 * 1024)):
            self.assertEqual(workers.pool_size(600, n_tasks=3), 3)
            self.assertEqual(workers.pool_size(600, n_tasks=0), 1)

    def test_env_override_wins(self):
        os.environ["MOL_PIPELINE_WORKERS"] = "2"
        with fake_cgroup(self.tmp, mem_max=str(128 * 1024 * 1024)):
            self.assertEqual(workers.pool_size(600), 2)

    def test_bad_env_override_is_ignored(self):
        os.environ["MOL_PIPELINE_WORKERS"] = "not-a-number"
        with fake_cgroup(self.tmp, cpu_max="200000 100000",
                         mem_max=str(64 * 1024 * 1024 * 1024)):
            self.assertEqual(workers.pool_size(600), 2)

    def test_unconstrained_host_still_pools(self):
        """No cgroup limits: behave as before, bounded by MAX_WORKERS."""
        with fake_cgroup(self.tmp):
            size = workers.pool_size(600)
            self.assertGreaterEqual(size, 1)
            self.assertLessEqual(size, workers.MAX_WORKERS)

    def test_fingerprint_worker_fits_where_geometry_does_not(self):
        """The cheaper step should still pool on a mid-size box."""
        with fake_cgroup(self.tmp, cpu_max="400000 100000",
                         mem_max=str(1200 * 1024 * 1024)):
            self.assertEqual(workers.pool_size(600), 1)   # geometry
            self.assertGreater(workers.pool_size(250), 1)  # fingerprint


class StepsUseItTest(unittest.TestCase):
    """The steps must not call Pool() bare again."""

    def test_no_bare_pool_in_steps(self):
        root = Path(__file__).resolve().parent.parent / "pipelines" / "steps"
        for path in root.glob("*.py"):
            text = path.read_text()
            self.assertNotIn("mp.Pool()", text, f"{path.name} sizes no pool")
            if "mp.Pool(" in text:
                self.assertIn("pool_size", text,
                              f"{path.name} must size its pool via workers.pool_size")


if __name__ == "__main__":
    unittest.main()
