import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest

from aegis_qec.paired import compare_files, paired_counts, report_html
from aegis_qec.replay import replay


@pytest.mark.parametrize("k", [0, 1, 16, 100])
def test_interval_reference(k):
    truth = np.zeros((100, 1), dtype=np.uint8)
    candidate = truth.copy()
    candidate[:k] = 1
    result = paired_counts(truth, candidate, truth)
    ci = binomtest(k, 100).proportion_ci(confidence_level=0.975, method="exact")
    zero = binomtest(0, 100).proportion_ci(confidence_level=0.975, method="exact")
    assert result["delta_low"] == pytest.approx(ci.low - zero.high)
    assert result["delta_high"] == pytest.approx(ci.high)
    if k == 100:
        assert result["direction"] == "higher"
        assert paired_counts(candidate, truth, truth)["direction"] == "lower"
    if k == 0:
        assert result["direction"] == "inconclusive"


def fixture_bytes(**changes):
    data = dict(
        decoder="<script>alert(1)</script>",
        batch="a",
        shot_ids=[0, 1, 2],
        truth=["00"] * 3,
        predictions=["11", "01", "00"],
        observable_convention="L0,L1",
        circuit_sha256="a" * 64,
        dem_sha256="b" * 64,
    )
    return json.dumps({**data, **changes}).encode()


def test_both_wrong_can_disagree():
    x = compare_files(fixture_bytes(), fixture_bytes(predictions=["10", "00", "10"]))
    assert x["disagreement_shots"] == 3 and x["both_wrong"] == 1
    assert x["left_only_wrong"] == x["right_only_wrong"] == 1
    assert x["error_delta"] == 0
    assert "<script>" not in report_html(x, x)


@pytest.mark.parametrize(
    "change",
    [
        dict(shot_ids=[1, 0, 2]),
        dict(shot_ids=[1, 1, 2]),
        dict(batch="other"),
        dict(circuit_sha256="c" * 64),
        dict(dem_sha256="c" * 64),
        dict(observable_convention="reverse"),
        dict(truth=["01"] * 3),
        dict(predictions=["00"]),
        dict(predictions=["2"] * 3),
        dict(predictions=["0"] * 3),
    ],
)
def test_bad_files(change):
    with pytest.raises(ValueError):
        compare_files(fixture_bytes(), fixture_bytes(**change))


def test_replay_integrity():
    pytest.importorskip("stim")
    from aegis_qec.comparison import compare_decoders_exact_shots

    result = compare_decoders_exact_shots(shots=128, retain_samples=True, trials=4, include_external_plugins=False)
    assert all(len(row["decode_trials_seconds"]) == 4 for row in result["rows"])
    raw = json.dumps(result).encode()
    digest = hashlib.sha256(raw).hexdigest()
    assert replay(raw, digest)["sample_source"] == "replayed"
    with pytest.raises(ValueError, match="digest"):
        replay(raw + b" ", digest)
    result["rows"][0]["errors"] += 1
    raw = json.dumps(result).encode()
    with pytest.raises(ValueError, match="errors"):
        replay(raw, hashlib.sha256(raw).hexdigest())


def test_lab_guided_run():
    pytest.importorskip("stim")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parents[1] / "gui" / "app.py"), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Compare decoders").run()
    app.button[0].click().run()
    assert not app.exception and len(app.metric) == 3 and "Aegis" in app.info[0].value
    app.number_input[2].set_value(50).run()
    assert "Previous run" in app.warning[0].value


def test_practical_margin():
    left = np.ones((100, 1), dtype=np.uint8)
    right = np.zeros_like(left)
    assert paired_counts(left, right, right, 0.5)["verdict"] == "improvement"
    assert paired_counts(left, right, right, 0.99)["verdict"] == "inconclusive"
    assert paired_counts(right, left, right, 0.5)["verdict"] == "regression"
    with pytest.raises(ValueError):
        paired_counts(left, right, right, -1)
