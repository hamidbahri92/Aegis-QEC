import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("stim")
pytest.importorskip("sinter")


def test_standalone_audit(tmp_path):
    from examples.decoder_audit import verify

    records = tmp_path / "records"
    # Reduce the test budget without changing the shipped reference protocol.
    from aegis_qec.comparison import compare_decoders_exact_shots

    basis, p, seed = spec = verify.CASES["x-low"]
    record = compare_decoders_exact_shots(
        shots=128, basis=basis, physical_error_rate=p, seed=seed, retain_samples=True, include_external_plugins=False
    )
    circuit = verify.circuit_for(basis, p)
    dem = circuit.detector_error_model(decompose_errors=True)
    from unittest.mock import patch

    with patch.object(verify, "SHOTS", 128):
        verify.verify_case(record, circuit, dem, spec, True)
        record["rows"][0]["errors"] += 1
        with pytest.raises(ValueError, match="error totals"):
            verify.verify_case(record, circuit, dem, spec, False)

    records.mkdir()
    raw = json.dumps({}).encode()
    (records / "manifest.json").write_bytes(raw)
    result = subprocess.run(
        [sys.executable, str(Path(verify.__file__)), str(records), hashlib.sha256(raw).hexdigest()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode and "file list" in result.stderr


def test_published_audit_manifest():
    records = Path(__file__).resolve().parents[1] / "examples" / "decoder_audit" / "records"
    raw = (records / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "c699b2da6149b66024bf07c288ea574a9266f8531c10823cab200d255fedc0f4"
    hashes = json.loads(raw)
    assert len(hashes) == 12
    for name, digest in hashes.items():
        assert hashlib.sha256((records / name).read_bytes()).hexdigest() == digest, name
