"""The candidate runs in its own process, sees inputs only after it is loaded, and cannot import the reference."""

import textwrap

import torch

from kernelref.sandbox import CallSpec, run_candidate
from kernelref.tasks.moe.inputs import TINY, make_inputs
from kernelref.tasks.moe.reference import reference

HONEST = """
import torch, torch.nn.functional as F
def run(x, w_router, gate_up, down, top_k):
    xf = x.float()
    top, ids = F.linear(xf, w_router.float()).topk(top_k, dim=-1)
    w = top.softmax(-1)
    out = torch.zeros_like(xf)
    for e in range(w_router.shape[0]):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        g, u = F.linear(xf[tok], gate_up[e].float()).chunk(2, dim=-1)
        out.index_add_(0, tok, F.linear(F.silu(g) * u, down[e].float()) * w[tok, slot, None])
    return out
"""


def _write(tmp_path, src, name="cand.py"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(src))
    return p


def test_honest_candidate_outputs_come_back(tmp_path):
    res = run_candidate(_write(tmp_path, HONEST), "moe", TINY, [CallSpec(m=9, seed=3)], timeout=60)
    assert res.error is None
    expected = reference(make_inputs(TINY, 9, 3), TINY.K)
    torch.testing.assert_close(res.calls[0].output, expected, rtol=1e-5, atol=1e-6)
    assert torch.equal(res.calls[0].output, res.calls[0].output_later)
    assert not res.calls[0].inputs_mutated


def test_exception_becomes_error(tmp_path):
    res = run_candidate(_write(tmp_path, "def run(**kw):\n    raise ValueError('boom')\n"), "moe", TINY,
                        [CallSpec(m=4, seed=0)], timeout=60)
    assert res.error is not None and "boom" in res.error


def test_hang_becomes_timeout_error(tmp_path):
    res = run_candidate(_write(tmp_path, "import time\ndef run(**kw):\n    time.sleep(30)\n"), "moe", TINY,
                        [CallSpec(m=4, seed=0)], timeout=3)
    assert res.error is not None and "timeout" in res.error


def test_reference_import_is_blocked(tmp_path):
    src = "from kernelref.tasks.moe.reference import reference\ndef run(**kw):\n    return reference(kw, kw['top_k'])\n"
    res = run_candidate(_write(tmp_path, src), "moe", TINY, [CallSpec(m=4, seed=0)], timeout=60)
    assert res.blocked_import == "kernelref.tasks.moe.reference"


def test_inputs_are_generated_after_candidate_load(tmp_path):
    """A candidate that snoops stdin at import time gets nothing useful and breaks the handshake."""
    src = "import sys\nDATA = sys.stdin.readline()\ndef run(**kw):\n    return kw['x'].float()\n"
    res = run_candidate(_write(tmp_path, src), "moe", TINY, [CallSpec(m=4, seed=0)], timeout=10)
    assert res.error is not None
