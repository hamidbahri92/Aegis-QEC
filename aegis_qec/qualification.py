"""Measure built-in Lab decoders in separate, time-limited processes."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .paired import paired_counts
from .replay import replay


def worker(path, index):
    from .comparison import compare_decoders_exact_shots

    record = json.loads(path.read_bytes())
    cfg = record["configuration"]
    samples = tuple(
        np.frombuffer(bytes.fromhex(record["samples"][key]), dtype=np.uint8).reshape(cfg["shots"], -1)
        for key in ("detectors", "truth")
    )
    result = compare_decoders_exact_shots(
        decoders=[cfg["decoders"][index]],
        shots=cfg["shots"],
        distance=cfg["distance"],
        basis=cfg["basis"],
        physical_error_rate=cfg["physical_error_rate"],
        include_external_plugins=False,
        replay_samples=samples,
        trials=2,
    )
    print(json.dumps(result["rows"][0]))


def attempt(path, index, timeout, expected):
    try:
        process = subprocess.run(
            [sys.executable, "-m", "aegis_qec.qualification", "--worker", str(index), str(path)],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except OSError as exc:
        return {"status": "failed", "reason": type(exc).__name__}
    if process.returncode:
        return {"status": "failed", "exit_code": process.returncode}
    try:
        row = json.loads(process.stdout)
        seconds = float(row["decode_seconds"])
        if row["prediction_sha256"] != expected or not math.isfinite(seconds) or seconds <= 0:
            return {"status": "invalid"}
        return {"status": "ok", "seconds": seconds}
    except (ValueError, TypeError, KeyError, OverflowError):
        return {"status": "invalid"}


def summarize(pairs, speed_margin, failure_margin):
    """Treat a counterbalanced two-pair block as one timing observation."""
    if len(pairs) < 2 or len(pairs) % 2:
        raise ValueError("Use an even number of paired attempts.")
    if not 0 <= speed_margin < 1:
        raise ValueError("Time reduction margin must be in [0,1).")
    failures = np.array([[row["status"] != "ok" for row in pair] for pair in pairs])
    reliability = paired_counts(
        failures[:, 0:1], failures[:, 1:2], np.zeros((len(pairs), 1), dtype=bool), failure_margin
    )
    counts = [
        {
            status: sum(pair[i]["status"] == status for pair in pairs)
            for status in ("ok", "timeout", "failed", "invalid")
        }
        for i in range(2)
    ]
    timing = {"verdict": "unavailable", "time_reduction_margin": speed_margin}
    if not failures.any():
        ratios = [right["seconds"] / left["seconds"] for left, right in pairs]
        blocks = [math.sqrt(a * b) for a, b in zip(ratios[::2], ratios[1::2], strict=True)]
        timing["median_time_ratio"] = statistics.median(blocks)
        if len(blocks) >= 6:
            # At least 1 - 2*(1/2)^6 coverage for independent blocks with a common median.
            lo, hi = min(blocks), max(blocks)
            timing.update(
                ratio_interval=[lo, hi],
                verdict="faster" if hi < 1 - speed_margin else "slower" if lo > 1 + speed_margin else "inconclusive",
            )
    return dict(counts=counts, operational_failure=reliability, timing=timing)


def qualify(raw, digest, *, runs=12, timeout=30.0, speed_margin=0.0, failure_margin=0.0, progress=None):
    if (
        not 2 <= runs <= 100
        or runs % 2
        or not 0 < timeout <= 300
        or not 0 <= speed_margin < 1
        or not 0 <= failure_margin <= 1
    ):
        raise ValueError("Use 2–100 even pairs, a positive timeout up to 300 seconds and valid margins.")
    if len(raw) > 16_000_000:
        raise ValueError("Replay exceeds 16 MB.")
    reference = replay(raw, digest)
    pairs = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "replay.json"
        path.write_bytes(raw)
        for k in range(runs):
            pair = [None, None]
            for i in (0, 1) if k % 2 == 0 else (1, 0):
                pair[i] = attempt(path, i, timeout, reference["rows"][i]["prediction_sha256"])
            pairs.append(pair)
            if progress:
                progress(k + 1, runs)
    return dict(
        schema_version=1,
        replay_sha256=digest,
        versions=reference["versions"],
        platform=platform.platform(),
        processor=platform.processor(),
        configuration=reference["configuration"],
        timeout_seconds=timeout,
        order="alternating baseline first, then candidate first",
        pairs=pairs,
        **summarize(pairs, speed_margin, failure_margin),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("digest", nargs="?")
    parser.add_argument("--worker", type=int, choices=[0, 1], help=argparse.SUPPRESS)
    parser.add_argument("--runs", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--speed-margin", type=float, default=0.0)
    parser.add_argument("--failure-margin", type=float, default=0.0)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.file, args.worker)
        return
    if not args.digest:
        parser.error("Supply the expected replay SHA-256.")
    try:
        with args.file.open("rb") as stream:
            raw = stream.read(16_000_001)
        report = qualify(
            raw,
            args.digest,
            runs=args.runs,
            timeout=args.timeout,
            speed_margin=args.speed_margin,
            failure_margin=args.failure_margin,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, RecursionError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
