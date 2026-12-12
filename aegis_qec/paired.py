"""Fixed-budget, shared-shot comparisons for binary observable vectors."""

from __future__ import annotations

import hashlib
import html
import json

import numpy as np


def paired_counts(left, right, truth, margin=0.0):
    """Inputs have one row per shot, with identical packing and zero padding."""
    from scipy.special import betaincinv

    if not 0 <= margin <= 1:
        raise ValueError("Accuracy margin must be between zero and one.")
    if left.shape != truth.shape or right.shape != truth.shape or truth.ndim != 2 or not truth.size:
        raise ValueError("Expected matching, nonempty shot matrices.")
    a = np.any(left != truth, axis=1)
    b = np.any(right != truth, axis=1)
    n = len(a)
    fixed = int(np.sum(a & ~b))
    introduced = int(np.sum(b & ~a))

    def bounds(k):
        # Bonferroni over two marginal Clopper-Pearson intervals, four tails.
        low = 0 if k == 0 else betaincinv(k, n - k + 1, 0.0125)
        high = 1 if k == n else betaincinv(k + 1, n - k, 0.9875)
        return float(low), float(high)

    f, g = bounds(fixed)
    i, j = bounds(introduced)
    low, high = i - g, j - f
    return dict(
        accuracy_margin=margin,
        verdict="improvement" if high < -margin else "regression" if low > margin else "inconclusive",
        baseline_errors=int(a.sum()),
        candidate_errors=int(b.sum()),
        baseline_error_rate=float(a.mean()),
        candidate_error_rate=float(b.mean()),
        both_correct=int(np.sum(~a & ~b)),
        both_wrong=int(np.sum(a & b)),
        left_only_wrong=fixed,
        right_only_wrong=introduced,
        error_delta=(introduced - fixed) / n,
        delta_low=low,
        delta_high=high,
        interval_method="Bonferroni Clopper-Pearson, >=95% per pair for fixed independent shots",
        direction="lower" if high < 0 else "higher" if low > 0 else "inconclusive",
    )


def compare_files(first: bytes, second: bytes, margin=0.0):
    """Analyze two self-contained JSON results without executing uploaded code."""
    docs = []
    arrays = []
    for raw in (first, second):
        if len(raw) > 4_000_000:
            raise ValueError("Export a smaller batch (4 MB maximum per file).")
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise ValueError("Expected a JSON object. Use the example format.")
        for key in ("decoder", "batch", "circuit_sha256", "dem_sha256", "observable_convention"):
            value = doc.get(key)
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError(f"Provide a nonempty {key} string of at most 256 characters.")
            if key.endswith("_sha256") and (len(value) != 64 or set(value) - set("0123456789abcdef")):
                raise ValueError(f"Provide a lowercase SHA-256 digest for {key}.")
        ids = doc.get("shot_ids")
        if not isinstance(ids, list) or not ids or not all(type(x) is int for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("Provide unique integer shot IDs for every row.")
        for key in ("truth", "predictions"):
            rows = doc.get(key)
            if (
                not isinstance(rows, list)
                or len(rows) != len(ids)
                or not all(isinstance(r, str) and r and len(r) == len(rows[0]) and not set(r) - set("01") for r in rows)
            ):
                raise ValueError(f"Check {key}. Supply one equal-width binary string per shot.")
            arrays.append(np.frombuffer("".join(rows).encode(), dtype=np.uint8).reshape(len(ids), -1))
        if arrays[-1].shape != arrays[-2].shape:
            raise ValueError("Match prediction width to the truth observable count.")
        docs.append(doc)
    a, b = docs
    for key in ("batch", "circuit_sha256", "dem_sha256", "observable_convention", "shot_ids", "truth"):
        if a[key] != b[key]:
            raise ValueError(f"Mismatch in {key}. Export both results from the same batch in identical order.")
    truth, left, _, right = arrays
    return dict(
        source="Offline analysis only. File metadata is user supplied. Decoders were not rerun.",
        batch=a["batch"],
        circuit_sha256=a["circuit_sha256"],
        dem_sha256=a["dem_sha256"],
        observable_convention=a["observable_convention"],
        baseline=a["decoder"],
        candidate=b["decoder"],
        shots=len(a["shot_ids"]),
        input_sha256=[hashlib.sha256(x).hexdigest() for x in (first, second)],
        disagreement_shots=int(np.sum(np.any(left != right, axis=1))),
        **paired_counts(left, right, truth, margin),
    )


def summary(pair):
    return (
        f"Baseline {pair['baseline_error_rate']:.3%} vs candidate {pair['candidate_error_rate']:.3%}. "
        f"Candidate minus baseline error rate: {100 * pair['error_delta']:+.3f} percentage points. "
        f"Conservative 95% interval [{100 * pair['delta_low']:+.3f}, {100 * pair['delta_high']:+.3f}]. "
        f"Direction: {pair['direction']}. Lower favors the candidate. "
        f"Fixed {pair['left_only_wrong']} failures and introduced {pair['right_only_wrong']}. "
        f"At a margin of {100 * pair['accuracy_margin']:.3f} percentage points: {pair['verdict']}. "
        "Assumes independent shots and a fixed sample size. Per pair only. No speed verdict."
    )


def report_html(result, pair):
    """Self-contained, script-free report. Escape every user-provided field."""
    rows = result.get("rows", [])
    shots = result["configuration"]["shots"] if rows else result["shots"]
    parts = []
    for index, key in enumerate(("baseline", "candidate")):
        name = rows[index]["decoder"] if rows else result[key]
        time_text = ""
        if rows:
            row = rows[index]
            times = row["decode_trials_seconds"]
            time_text = (
                f"<p>{row['decode_shots_per_second']:,.0f} shots/s<br>"
                f"Median {1000 * row['decode_seconds']:.2f} ms · "
                f"range {1000 * min(times):.2f}–{1000 * max(times):.2f} ms</p>"
            )
        parts.append(
            f"<article>{key.title()} · {html.escape(name)}"
            f"<strong>{pair[key + '_error_rate']:.3%}</strong>"
            f"{pair[key + '_errors']:,} logical failures{time_text}</article>"
        )
    note = (
        f"{result['timing']['trials']} timed batches per decoder. Decode only. "
        "These timings cannot establish a speed advantage on other machines."
        if rows
        else result["source"]
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aegis | Decoder comparison</title><style>
body{{font:17px/1.6 system-ui;max-width:52rem;margin:5% auto;padding:1rem;color:#153342;
background:#f5f8f6;overflow-wrap:anywhere}}header{{font-weight:700;letter-spacing:2px;color:#11685d}}
section{{display:flex;gap:16px;flex-wrap:wrap}}article{{flex:1;min-width:min(100%,230px);
background:white;border-top:4px solid #08786d;padding:20px;box-sizing:border-box}}
strong{{display:block;font-size:2rem}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}}
details{{background:white;padding:16px}}summary{{cursor:pointer;font-weight:bold}}</style>
<header>AEGIS QEC · {shots:,} SHARED SHOTS</header>
<h1>Accuracy · {html.escape(pair["verdict"].capitalize())}</h1>
<section>{"".join(parts)}</section><p>{html.escape(summary(pair))}</p>
<p>Both correct {pair["both_correct"]:,} · Both wrong {pair["both_wrong"]:,} ·
Different predictions {pair["disagreement_shots"]:,}</p><p>{html.escape(note)}</p>
<details><summary>Inspect the run record</summary>
<pre>{html.escape(json.dumps(result, indent=2))}</pre></details></html>"""


def recommendation(pair):
    if not pair["baseline_errors"] and not pair["candidate_errors"]:
        return "The Nobel committee can wait. Zero observed failures do not imply zero risk."
    if pair["verdict"] == "inconclusive":
        return (
            "The interval overlaps your decision boundary. Plan a fresh fixed-size study before claiming a gain. "
            "Repeatedly peeking at these shots won't add evidence."
        )
    if pair["verdict"] == "regression":
        return "The candidate introduced more failures than it fixed. Inspect disagreements before changing defaults."
    return "The candidate cleared the accuracy margin. Check the time cost before switching decoders."
