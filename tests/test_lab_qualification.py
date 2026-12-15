import json
import subprocess
from unittest.mock import patch

import pytest

from aegis_qec.qualification import attempt, summarize


def ok(t):
    return {"status": "ok", "seconds": t}


@pytest.mark.parametrize("ratio,expected", [(0.7, "faster"), (0.96, "inconclusive"), (1.3, "slower")])
def test_counterbalanced_timing(ratio, expected):
    pairs = [[ok(1), ok(2 * ratio)], [ok(2), ok(ratio)]] * 6
    result = summarize(pairs, 0.1, 0)
    assert result["timing"]["verdict"] == expected
    assert result["timing"]["median_time_ratio"] == pytest.approx(ratio)
    assert result["operational_failure"]["verdict"] == "inconclusive"
    assert summarize(pairs[:10], 0.1, 0)["timing"]["verdict"] == "unavailable"


def test_failed_attempts_stay_in_denominator():
    pairs = [[ok(1), {"status": status}] for status in ("failed", "invalid", "timeout")] * 10
    result = summarize(pairs, 0.1, 0.05)
    assert result["counts"][1] == dict(ok=0, failed=10, timeout=10, invalid=10)
    assert result["operational_failure"]["candidate_error_rate"] == 1
    assert result["operational_failure"]["verdict"] == "regression"
    assert result["timing"]["verdict"] == "unavailable"


def test_process_exits(tmp_path):
    with patch("aegis_qec.qualification.subprocess.run") as runner:
        runner.return_value = subprocess.CompletedProcess([], 1)
        assert attempt(tmp_path, 0, 1, "hash")["status"] == "failed"
        for output in (b"junk", json.dumps(dict(decode_seconds=1, prediction_sha256="wrong"))):
            runner.return_value = subprocess.CompletedProcess([], 0, stdout=output)
            assert attempt(tmp_path, 0, 1, "hash")["status"] == "invalid"
        runner.side_effect = subprocess.TimeoutExpired([], 1)
        assert attempt(tmp_path, 0, 1, "hash")["status"] == "timeout"
