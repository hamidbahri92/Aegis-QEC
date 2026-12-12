"""Verify a Lab replay record against an independently supplied SHA-256 digest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .comparison import compare_decoders_exact_shots


def replay(raw: bytes, digest: str):
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("File digest mismatch. Check the original report before rerunning.")
    record = json.loads(raw)
    cfg = record["configuration"]
    shots = cfg["shots"]
    distance = cfg["distance"]
    if (
        type(shots) is not int
        or not 1 <= shots <= 50000
        or type(distance) is not int
        or distance not in (3, 5, 7, 9)
        or cfg["circuit_path"] is not None
        or cfg["rounds"] != "distance"
        or cfg["basis"] not in ("x", "z")
        or cfg["decoders"] != ["aegis-pymatching", "aegis-pymatching-correlated"]
    ):
        raise ValueError("Only bounded, built-in Lab comparisons are supported.")

    def unpack(field):
        return np.frombuffer(bytes.fromhex(record["samples"][field]), dtype=np.uint8).reshape(shots, -1)

    actual = compare_decoders_exact_shots(
        accuracy_margin=cfg["accuracy_margin"],
        distance=distance,
        shots=shots,
        physical_error_rate=cfg["physical_error_rate"],
        basis=cfg["basis"],
        seed=cfg["seed"],
        include_external_plugins=False,
        replay_samples=(unpack("detectors"), unpack("truth")),
    )
    for field in ("configuration", "provenance", "pairwise_disagreements"):
        if actual[field] != record[field]:
            raise ValueError(f"Replay mismatch in {field}. Check versions and input data.")
    for row, expected in zip(actual["rows"], record["rows"], strict=True):
        for key in ("decoder", "shots", "errors", "prediction_sha256", "logical_error_rate", "ci95_low", "ci95_high"):
            if row[key] != expected[key]:
                raise ValueError(f"Replay mismatch in {key}.")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    try:
        with args.file.open("rb") as stream:
            raw = stream.read(16000001)
        if len(raw) > 16000000:
            raise ValueError("Record exceeds 16 MB.")
        result = replay(raw, args.sha256)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, RecursionError, OverflowError) as exc:
        parser.error(str(exc))
    print("Replay matched input hashes, predictions and accuracy. Timing was not verified.")
    print(json.dumps(result["pairwise_disagreements"], indent=2))


if __name__ == "__main__":
    main()
