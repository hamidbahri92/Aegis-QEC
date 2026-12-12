"""Generate new records from a fixed protocol without overwriting existing evidence."""

import argparse
import hashlib
import json
from pathlib import Path

from verify import CASES, SHOTS, circuit_for

from aegis_qec.comparison import compare_decoders_exact_shots


def generate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    digests = {}
    for name, (basis, p, seed) in CASES.items():
        result = compare_decoders_exact_shots(
            distance=5,
            shots=SHOTS,
            physical_error_rate=p,
            basis=basis,
            seed=seed,
            trials=4,
            include_external_plugins=False,
            retain_samples=True,
        )
        circuit = circuit_for(basis, p)
        for suffix, data in (
            ("json", json.dumps(result, indent=2)),
            ("stim", str(circuit)),
            ("dem", str(circuit.detector_error_model(decompose_errors=True))),
        ):
            filename = f"{name}.{suffix}"
            raw = data.encode()
            (folder / filename).write_bytes(raw)
            digests[filename] = hashlib.sha256(raw).hexdigest()
    manifest = json.dumps(digests, sort_keys=True, indent=2).encode()
    (folder / "manifest.json").write_bytes(manifest)
    print("Manifest SHA-256", hashlib.sha256(manifest).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    generate(parser.parse_args().folder)
