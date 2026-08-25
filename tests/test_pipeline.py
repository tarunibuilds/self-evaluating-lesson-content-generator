"""
Tests run with zero API calls, via MockLLMClient, which plays back a
scripted sequence of responses. This verifies the GRAPH's control flow
(the thing most likely to have a bug) independent of any live model
output, which is nondeterministic and costs money to test against.

Run: pytest tests/ -v
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm_client import MockLLMClient
from src.graph import run_pipeline
from src.rubric import checkpoint_ids


def _judge_json(overall_pass: bool, fail_id: str | None = None) -> str:
    checkpoints = []
    for cid in checkpoint_ids():
        is_fail = (cid == fail_id)
        checkpoints.append({
            "id": cid,
            "pass": not is_fail,
            "reason": "looks good" if not is_fail else "uses unexplained jargon 'embedding'",
        })
    return json.dumps({"checkpoints": checkpoints, "overall_pass": overall_pass})


def test_passes_on_first_attempt_when_judge_approves():
    script = [
        "# Lesson v1\nThis is a fine lesson.",     # generate attempt 0
        _judge_json(overall_pass=True),             # evaluate attempt 0 -> pass
    ]
    llm = MockLLMClient(script)
    final = run_pipeline("Test Topic", llm, memory=None, max_retries=2)

    assert final["passed"] is True
    assert len(final["history"]) == 1
    assert llm.calls == 2


def test_regenerates_once_then_passes():
    script = [
        "# Lesson v1 (has jargon)",
        _judge_json(overall_pass=False, fail_id="no_unexplained_jargon"),  # fail
        "# Lesson v2 (fixed)",
        _judge_json(overall_pass=True),                                    # pass
    ]
    llm = MockLLMClient(script)
    final = run_pipeline("Test Topic", llm, memory=None, max_retries=2)

    assert final["passed"] is True
    assert len(final["history"]) == 2
    assert final["history"][0]["overall_pass"] is False
    assert final["history"][1]["overall_pass"] is True
    # feedback from attempt 0's failure must have been threaded into attempt 1's generation
    assert "no_unexplained_jargon" in "".join(
        c["id"] for rec in final["history"] for c in rec["checkpoints"] if not c["pass"]
    )


def test_terminates_after_max_retries_even_if_never_passes():
    # max_retries=2 -> attempts 0,1,2 = 3 total generations, always failing
    script = []
    for i in range(3):
        script.append(f"# Lesson v{i}")
        script.append(_judge_json(overall_pass=False, fail_id="accurate_grounded"))

    llm = MockLLMClient(script)
    final = run_pipeline("Test Topic", llm, memory=None, max_retries=2)

    assert final["passed"] is False
    assert len(final["history"]) == 3  # loop terminated, did not spin forever
    assert llm.calls == 6


def test_malformed_judge_output_fails_closed_not_open():
    script = [
        "# Lesson v1",
        "this is not valid json at all {{{",   # malformed judge response
        "# Lesson v2",
        _judge_json(overall_pass=True),
    ]
    llm = MockLLMClient(script)
    final = run_pipeline("Test Topic", llm, memory=None, max_retries=2)

    # first attempt must be treated as FAIL, not crash and not silently pass
    assert final["history"][0]["overall_pass"] is False
    assert final["passed"] is True  # recovered on retry
    assert len(final["history"]) == 2


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
