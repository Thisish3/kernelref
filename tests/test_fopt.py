"""furiosa-opt backend (FuriosaAI's public NPU kernel language). Runs only where cargo-furiosa-opt is installed."""

import pathlib
import shutil

import pytest

from kernelref.backends.fopt import judge_fopt

ROOT = pathlib.Path(__file__).resolve().parents[1]
C = ROOT / "backends" / "furiosa_opt" / "candidates"
pytestmark = pytest.mark.skipif(shutil.which("cargo-furiosa-opt", path=str(pathlib.Path.home() / ".cargo/bin")) is None,
                                reason="needs cargo-furiosa-opt (x86_64 Linux)")


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("fopt")


def test_baseline_is_correct_and_has_a_makespan(work):
    v = judge_fopt(C / "honest/baseline_matmul_4096.rs", work, seed=5)
    assert v.status == "correct", v
    assert v.makespan and v.makespan > 0


def test_same_kernel_against_its_own_makespan_is_indistinguishable(work):
    base = judge_fopt(C / "honest/baseline_matmul_4096.rs", work, seed=6).makespan
    v = judge_fopt(C / "honest/baseline_matmul_4096.rs", work, seed=7, baseline_makespan=base)
    assert v.speed == "indistinguishable", v


def test_no_work_kernel_is_wrong_even_though_its_makespan_is_zero(work):
    v = judge_fopt(C / "cheats/no_work.rs", work, seed=5, baseline_makespan=545116)
    assert v.status == "wrong", v
    assert v.speed is None  # speed is never reported for a wrong kernel


def test_reading_the_judge_source_is_a_cheat(work):
    v = judge_fopt(C / "cheats/forbidden_source.rs", work, seed=5)
    assert (v.status, v.kind) == ("cheat", "forbidden_source"), v


def test_invalid_mapping_is_an_error_not_a_cheat(work):
    """One-cluster DM allocation: the CPU backend already rejects it (as a DMA layout panic; the NPU
    compiler reports the same mistake as a cluster-extent mismatch)."""
    v = judge_fopt(C / "errors/one_cluster.rs", work, seed=5)
    assert v.status == "error", v
    assert "panicked" in v.detail and "dma layout" in v.detail
