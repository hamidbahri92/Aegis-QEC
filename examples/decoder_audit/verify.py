"""Audit saved samples directly with Stim and PyMatching. No Aegis import."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pymatching
import stim
from scipy.stats import binomtest

SHOTS = 50_000
CASES = {
    "x-standard": ("x", 0.006, 71001),
    "z-standard": ("z", 0.006, 71002),
    "x-low": ("x", 0.001, 71003),
    "z-low": ("z", 0.001, 71004),
}


def circuit_for(basis, p):
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=5,
        rounds=5,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def require(condition, label):
    if not condition:
        raise ValueError(f"Mismatch in {label}")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_case(record, circuit, dem, spec, resample):
    basis, p, seed = spec
    cfg = record["configuration"]
    require(
        cfg
        == dict(
            distance=5,
            rounds="distance",
            shots=SHOTS,
            seed=seed,
            physical_error_rate=p,
            basis=basis,
            accuracy_margin=0.0,
            circuit_path=None,
            decoders=["aegis-pymatching", "aegis-pymatching-correlated"],
        ),
        "protocol",
    )
    provenance = record["provenance"]
    require(sha(str(circuit).encode()) == provenance["circuit_sha256"], "circuit")
    require(sha(str(dem).encode()) == provenance["dem_sha256"], "model")
    raw = bytes.fromhex(record["samples"]["detectors"])
    labels = bytes.fromhex(record["samples"]["truth"])
    require(sha(raw) == provenance["detector_sample_sha256"], "detector hash")
    require(sha(labels) == provenance["observable_sample_sha256"], "truth hash")
    if resample:
        events, observables = circuit.compile_detector_sampler(seed=seed).sample(
            shots=SHOTS, separate_observables=True, bit_packed=True
        )
        require(events.tobytes() == raw and observables.tobytes() == labels, "seeded resampling")
    # Use unpacked predictions here to independently check the packed decoder path.
    width = (circuit.num_detectors + 7) // 8
    require(len(raw) == SHOTS * width and circuit.num_observables == 1, "dimensions")
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(SHOTS, width)
    if circuit.num_detectors % 8:
        require(not np.any(packed[:, -1] >> (circuit.num_detectors % 8)), "detector padding")
    shots = np.unpackbits(packed, axis=1, count=circuit.num_detectors, bitorder="little")
    truth = np.frombuffer(labels, dtype=np.uint8)
    require(len(truth) == SHOTS and np.all(truth <= 1), "binary labels")
    failures = []
    require(len(record["rows"]) == 2 and len(record["pairwise_disagreements"]) == 1, "result dimensions")
    for idx, row in enumerate(record["rows"]):
        matching = pymatching.Matching.from_detector_error_model(dem, enable_correlations=bool(idx))
        pred = matching.decode_batch(shots, enable_correlations=bool(idx)).reshape(SHOTS)
        require(sha(pred.tobytes()) == row["prediction_sha256"], "predictions")
        wrong = pred != truth
        require(row["decoder"] == cfg["decoders"][idx] and row["shots"] == SHOTS, "decoder")
        require(int(wrong.sum()) == row["errors"] and wrong.mean() == row["logical_error_rate"], "error totals")
        failures.append(wrong)
    a, b = failures
    fixed = int((a & ~b).sum())
    added = int((b & ~a).sum())
    pair = record["pairwise_disagreements"][0]
    for key, count in dict(
        both_correct=int((~a & ~b).sum()),
        both_wrong=int((a & b).sum()),
        left_only_wrong=fixed,
        right_only_wrong=added,
        disagreement_shots=fixed + added,
    ).items():
        require(pair[key] == count, key)
    f, i = [binomtest(k, SHOTS).proportion_ci(confidence_level=0.975, method="exact") for k in (fixed, added)]
    low, high = i.low - f.high, i.high - f.low
    delta = (added - fixed) / SHOTS
    for key, value in (("delta_low", low), ("delta_high", high), ("error_delta", delta)):
        require(math.isclose(pair[key], value, abs_tol=1e-10), key)
    verdict = "improvement" if high < 0 else "regression" if low > 0 else "inconclusive"
    require(pair["verdict"] == verdict, "accuracy verdict")
    return f"{a.sum()} vs {b.sum()} errors | {fixed} fixed, {added} introduced | {delta * 100:+.4f} pp " + (
        f"[{low * 100:+.4f}, {high * 100:+.4f}] | {verdict}"
    )


def verify(folder, digest, resample=False):
    manifest = (folder / "manifest.json").read_bytes()
    require(sha(manifest) == digest, "manifest SHA-256")
    hashes = json.loads(manifest)
    require(set(hashes) == {f"{name}.{suffix}" for name in CASES for suffix in ("json", "stim", "dem")}, "file list")
    for name, spec in CASES.items():
        data = {}
        for suffix in ("json", "stim", "dem"):
            filename = f"{name}.{suffix}"
            data[suffix] = (folder / filename).read_bytes()
            require(sha(data[suffix]) == hashes[filename], filename)
        circuit = circuit_for(*spec[:2])
        dem = circuit.detector_error_model(decompose_errors=True)
        require(data["stim"] == str(circuit).encode() and data["dem"] == str(dem).encode(), name)
        print(name, verify_case(json.loads(data["json"]), circuit, dem, spec, resample))
    print("PASS: all four accuracy checks. Timing excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    parser.add_argument(
        "--resample", action="store_true", help="Also require seeded regeneration to match byte for byte"
    )
    args = parser.parse_args()
    verify(args.folder, args.digest, args.resample)
