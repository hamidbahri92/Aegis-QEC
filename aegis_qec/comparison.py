from __future__ import annotations

import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .decoder_plugins import custom_decoder_registry
from .paired import paired_counts
from .research import wilson_interval


def _require_stim():
    try:
        import stim
    except ImportError as exc:
        raise RuntimeError(
            "Exact-shot comparison requires Stim. Install with: python -m pip install -U 'aegis-qec[full]'"
        ) from exc
    return stim


def _build_comparison_circuit(
    *,
    circuit_path: str | None,
    distance: int,
    physical_error_rate: float,
    basis: str,
    rounds: int | None,
):
    stim = _require_stim()
    if circuit_path:
        return stim.Circuit.from_file(circuit_path)

    basis = str(basis).lower()
    if basis not in {"x", "z"}:
        raise ValueError("basis must be 'x' or 'z'")
    distance = int(distance)
    if distance < 3 or distance % 2 == 0:
        raise ValueError("distance must be an odd integer >= 3")
    p = float(physical_error_rate)
    if not 0.0 <= p < 0.5:
        raise ValueError("physical_error_rate must satisfy 0 <= p < 0.5")
    point_rounds = distance if rounds is None else int(rounds)
    if point_rounds < 1:
        raise ValueError("rounds must be positive")

    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=distance,
        rounds=point_rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def compare_decoders_exact_shots(
    *,
    decoders: Sequence[str] = (
        "aegis-pymatching",
        "aegis-pymatching-correlated",
    ),
    shots: int = 10_000,
    seed: int = 1234,
    circuit_path: str | None = None,
    distance: int = 5,
    physical_error_rate: float = 0.006,
    basis: str = "x",
    rounds: int | None = None,
    include_external_plugins: bool = True,
    accuracy_margin: float = 0.0,
    trials: int = 1,
    replay_samples: tuple[np.ndarray, np.ndarray] | None = None,
    retain_samples: bool = False,
) -> dict[str, Any]:
    """Compare custom decoders on the exact same bit-packed detector shots."""

    if not 0 <= accuracy_margin <= 1:
        raise ValueError("Accuracy margin must be between zero and one.")
    if trials < 1:
        raise ValueError("trials must be positive")
    if shots < 1:
        raise ValueError("shots must be positive")
    if not decoders:
        raise ValueError("at least one decoder is required")

    if len(set(decoders)) != len(decoders):
        raise ValueError("Decoder names must be distinct.")
    circuit = _build_comparison_circuit(
        circuit_path=circuit_path,
        distance=distance,
        physical_error_rate=physical_error_rate,
        basis=basis,
        rounds=rounds,
    )
    if not circuit.num_observables:
        raise ValueError("Add OBSERVABLE_INCLUDE to score logical failures.")
    dem = circuit.detector_error_model(decompose_errors=True)
    circuit_text = str(circuit)
    dem_text = str(dem)

    if replay_samples is None:
        detector_data, actual_observables = circuit.compile_detector_sampler(seed=int(seed)).sample(
            shots=int(shots), separate_observables=True, bit_packed=True
        )
    else:
        detector_data, actual_observables = replay_samples
        for array, width in ((detector_data, circuit.num_detectors), (actual_observables, circuit.num_observables)):
            if array.dtype != np.uint8 or array.shape != (shots, (width + 7) // 8):
                raise ValueError("Replay sample dimensions or type do not match the circuit.")
            if width % 8 and np.any(array[:, -1] >> (width % 8)):
                raise ValueError("Replay samples must have zero padding.")

    registry = custom_decoder_registry(include_external=include_external_plugins)
    unknown = [name for name in decoders if name not in registry]
    if unknown:
        raise ValueError(
            "Unknown exact-shot decoder(s): " + ", ".join(unknown) + ". Available: " + ", ".join(sorted(registry))
        )

    predictions: dict[str, np.ndarray] = {}
    compiled = {name: registry[name].compile_decoder_for_dem(dem=dem) for name in decoders}
    timings: dict[str, list[float]] = {name: [] for name in decoders}
    # A single trial preserves the original one-call workflow. Otherwise warm up once.
    for trial in range(-1 if trials > 1 else 0, trials):
        order = decoders if trial % 2 == 0 else reversed(decoders)
        for name in order:
            batch = detector_data.copy()
            started = time.perf_counter()
            predicted = compiled[name].decode_shots_bit_packed(bit_packed_detection_event_data=batch)
            seconds = time.perf_counter() - started
            if predicted.shape != actual_observables.shape or predicted.dtype != np.uint8:
                raise ValueError(f"Decoder {name!r} must return uint8 with shape {actual_observables.shape}.")
            if circuit.num_observables % 8 and np.any(predicted[:, -1] >> (circuit.num_observables % 8)):
                raise ValueError(f"Decoder {name!r} returned nonzero padding.")
            if name in predictions and not np.array_equal(predicted, predictions[name]):
                raise ValueError(f"Decoder {name!r} changed predictions across timing trials.")
            predictions[name] = predicted.copy()
            if trial >= 0:
                timings[name].append(seconds)

    rows: list[dict[str, Any]] = []
    for name in decoders:
        predicted = predictions[name]
        seconds = float(np.median(timings[name]))
        failures = np.any(
            np.bitwise_xor(predicted, actual_observables) != 0,
            axis=1,
        )
        failure_count = int(np.sum(failures))
        error_rate = float(failure_count / shots)
        ci_low, ci_high = wilson_interval(failure_count, shots)
        rows.append(
            {
                "decoder": name,
                "shots": int(shots),
                "errors": failure_count,
                "logical_error_rate": error_rate,
                "ci95_low": float(ci_low),
                "ci95_high": float(ci_high),
                "decode_seconds": float(seconds),
                "decode_trials_seconds": timings[name],
                "prediction_sha256": hashlib.sha256(predicted.tobytes()).hexdigest(),
                "decode_shots_per_second": float(shots / max(seconds, 1.0e-12)),
            }
        )

    disagreements: list[dict[str, Any]] = []
    names = list(decoders)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            disagree = np.any(
                np.bitwise_xor(predictions[left], predictions[right]) != 0,
                axis=1,
            )
            disagreements.append(
                {
                    "left": left,
                    **paired_counts(predictions[left], predictions[right], actual_observables, accuracy_margin),
                    "right": right,
                    "disagreement_shots": int(np.sum(disagree)),
                    "disagreement_rate": float(np.mean(disagree)),
                }
            )

    return {
        "schema_version": 1,
        "timing": {
            "trials": trials,
            "warmups": int(trials > 1),
            "order": "alternating",
            "scope": "median batch decode only",
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "versions": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("aegis-qec", "stim", "pymatching", "numpy", "scipy")},
        },
        "sample_source": "generated" if replay_samples is None else "replayed",
        **(
            {"samples": {"detectors": detector_data.tobytes().hex(), "truth": actual_observables.tobytes().hex()}}
            if retain_samples
            else {}
        ),
        "comparison_type": "exact_shared_detector_shots",
        "configuration": {
            "accuracy_margin": accuracy_margin,
            "decoders": list(decoders),
            "shots": int(shots),
            "seed": int(seed),
            "circuit_path": circuit_path,
            "distance": int(distance),
            "physical_error_rate": float(physical_error_rate),
            "basis": basis,
            "rounds": rounds if rounds is not None else "distance",
        },
        "provenance": {
            "circuit_sha256": hashlib.sha256(circuit_text.encode("utf-8")).hexdigest(),
            "dem_sha256": hashlib.sha256(dem_text.encode("utf-8")).hexdigest(),
            "detector_sample_sha256": hashlib.sha256(detector_data.tobytes(order="C")).hexdigest(),
            "observable_sample_sha256": hashlib.sha256(actual_observables.tobytes(order="C")).hexdigest(),
            "num_detectors": int(circuit.num_detectors),
            "num_observables": int(circuit.num_observables),
        },
        "rows": rows,
        "pairwise_disagreements": disagreements,
        "interpretation": (
            "Every decoder in this result received the identical detector-shot "
            "matrix. Differences are therefore paired decoder differences rather "
            "than differences caused by independent Monte Carlo samples."
        ),
    }


def write_comparison_json(
    comparison: dict[str, Any],
    path: str = "research_out/comparison.json",
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, sort_keys=True)
        handle.write("\n")
