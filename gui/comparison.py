"""Interactive shared-shot and offline decoder comparisons."""

import hashlib
import json

import streamlit as st

from aegis_qec.comparison import compare_decoders_exact_shots
from aegis_qec.paired import compare_files, recommendation, report_html, summary
from aegis_qec.replay import replay


def replay_panel():
    st.write("Upload replay.json and enter the SHA-256 digest received separately from the author.")
    record = st.file_uploader("Replay record", type="json")
    digest = st.text_input("Expected SHA-256").strip()
    if st.button("Verify and replay", disabled=not record or not digest, type="primary"):
        try:
            if record.size > 16_000_000:
                raise ValueError("Record exceeds 16 MB.")
            verified = replay(record.getvalue(), digest)
        except (ValueError, KeyError, TypeError, RuntimeError, ImportError, OverflowError, RecursionError) as exc:
            st.error("Could not verify the replay. Check the original file, digest and package versions.")
            st.text(str(exc))
            return
        st.session_state["lab_verified"] = (record.file_id, digest, verified)
    saved = st.session_state.get("lab_verified")
    if record and saved and saved[:2] == (record.file_id, digest):
        verified = saved[2]
        st.success("Sample hashes, predictions and accuracy matched. Timing was not verified.")
        st.info(summary(verified["pairwise_disagreements"][0]))
        with st.expander("Inspect verified record"):
            st.json(verified)

    with st.container(border=True):
        st.subheader("Measure speed and reliability on this machine")
        from aegis_qec.qualification import qualify

        st.write(
            "Repeat the same saved batch in fresh processes. Each pair runs the baseline and candidate once. "
            "The order alternates. Timeouts include startup. Decode timing excludes startup."
        )
        runs = st.selectbox("Paired attempts", [12, 24, 36])
        timeout = st.number_input("Seconds allowed per process", 1, 60, 15)
        speed = st.number_input("Required reduction in decode time (%)", 0.0, 99.0, 10.0) / 100
        failure = (
            st.number_input("Meaningful change in process failure rate (percentage points)", 0.0, 100.0, 0.0) / 100
        )
        st.caption(
            f"{2 * runs} processes · up to {2 * runs * timeout} seconds of timeout budget. Keep this machine idle."
        )
        key = (record.file_id if record else None, digest, runs, timeout, speed, failure)
        if st.button("Measure replay", key="start_lab_measurement", disabled=not record or not digest):
            bar = st.progress(0, text="Checking replay…")
            try:
                if record.size > 16_000_000:
                    raise ValueError("Record exceeds 16 MB.")
                result = qualify(
                    record.getvalue(),
                    digest,
                    runs=runs,
                    timeout=timeout,
                    speed_margin=speed,
                    failure_margin=failure,
                    progress=lambda i, n: bar.progress(i / n, text=f"Completed pair {i} of {n}"),
                )
                st.session_state["lab_qualification"] = (key, result)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                ImportError,
                OverflowError,
                RecursionError,
            ) as exc:
                st.error("Measurement stopped. Check the replay record and available resources.")
                st.text(str(exc))
            finally:
                bar.empty()
        if "lab_qualification" in st.session_state:
            old, report = st.session_state["lab_qualification"]
            if old != key:
                st.warning("Previous measurement · inputs changed.")
            timing = report["timing"]
            reliability = report["operational_failure"]
            st.write(f"Decode time · **{timing['verdict']}**")
            if "ratio_interval" in timing:
                low, high = timing["ratio_interval"]
                st.write(
                    f"Candidate / baseline · {timing['median_time_ratio']:.3f}× "
                    f"(conservative median interval {low:.3f}–{high:.3f}×). Below 1 favors the candidate."
                )
            else:
                st.write("A process did not complete successfully. Timing comparisons are withheld.")
            st.write(f"Operational reliability · **{reliability['verdict']}**")
            st.dataframe(
                [
                    dict(decoder=name, **counts)
                    for name, counts in zip(report["configuration"]["decoders"], report["counts"], strict=True)
                ],
                hide_index=True,
            )
            st.caption(
                f"Failure rate difference interval {reliability['delta_low']:+.2%} to "
                f"{reliability['delta_high']:+.2%} · Logical errors are counted separately. "
                "Intervals assume independent repeats under stable conditions. Machine load can violate this."
            )
            st.download_button(
                "Download all attempts", json.dumps(report, indent=2), "qualification.json", "application/json"
            )


def comparison_lab():
    st.header("Compare decoders")
    hints = st.sidebar.toggle("Aegis hints", value=True, help="Show one contextual tip at a time.")
    if hints and "paired_result" not in st.session_state:
        st.caption(
            "Aegis here. Two decoders, one set of shots. I’m keeping score. "
            "Try the defaults or bring your own predictions."
        )
    mode = st.radio("Input", ["Run a simulation", "Compare saved predictions", "Verify a replay"], horizontal=True)
    if mode == "Verify a replay":
        replay_panel()
        return
    live = mode == "Run a simulation"
    margin = (
        st.number_input(
            "Minimum meaningful change in error rate (percentage points)",
            0.0,
            100.0,
            0.0,
            0.05,
            format="%.3f",
            help="Choose before running. For a drop from 3% to 2.5%, enter 0.5.",
        )
        / 100
    )
    if live:
        st.write("Compare PyMatching with its correlated variant on identical rotated surface-code memory shots.")
        a, b, c, d, e = st.columns(5)
        options = dict(
            distance=a.selectbox("Code distance", [3, 5, 7, 9], index=1),
            basis=b.selectbox("Memory basis", ["x", "z"]),
            physical_error_rate=c.number_input("Physical error probability", 0.0, 0.49, 0.006, 0.001, format="%.4f"),
            shots=d.number_input("Shared shots", 1, 50000, 10000),
            seed=e.number_input("Sampling seed", 0, 2147483647, 1234),
        )
        st.caption(
            "Rounds equal distance. Choose your shot budget before looking at results. "
            "Repeatedly testing until an interval excludes zero can mislead."
        )
        options["accuracy_margin"] = margin
        options["trials"] = st.selectbox("Timed batches after one warm-up", [2, 4, 6], index=1)
        retain = st.checkbox("Include simulated detector samples and truth in a separate replay file")
        key = (mode, options, retain)
    else:
        st.write(
            "Analysis only. Upload two JSON files from the same batch, up to 4 MB each. "
            "Metadata is supplied by the files. No decoder code runs."
        )
        files = []
        for label, col, bits in zip(
            ["Baseline", "Candidate"], st.columns(2), [["1", "0", "0"], ["0", "1", "0"]], strict=True
        ):
            example = dict(
                decoder=label,
                batch="example",
                circuit_sha256="a" * 64,
                dem_sha256="b" * 64,
                observable_convention="L0",
                shot_ids=[0, 1, 2],
                truth=["0", "0", "0"],
                predictions=bits,
            )
            col.download_button(f"{label} example", json.dumps(example), f"{label}.json", "application/json")
            files.append(col.file_uploader(f"{label} predictions", type="json"))
        key = (mode, margin, [f.file_id if f else None for f in files])
    if st.button(
        "Run comparison" if live else "Check predictions", type="primary", disabled=not live and not all(files)
    ):
        try:
            if live:
                with st.spinner("Sampling once and timing both decoders on the same shots…"):
                    result = compare_decoders_exact_shots(
                        **options, retain_samples=retain, include_external_plugins=False
                    )
                result["command"] = (
                    f"aegis compare --trials {options['trials']} --distance {options['distance']} "
                    f"--accuracy-margin {margin} --p {options['physical_error_rate']} "
                    f"--basis {options['basis']} --shots {options['shots']} --seed {options['seed']}"
                )
            else:
                result = compare_files(*(f.getvalue() for f in files), margin=margin)
        except (ValueError, RuntimeError, ImportError, RecursionError) as exc:
            st.error("Comparison stopped. Check the inputs below and retry. Any earlier report is unchanged.")
            st.text(str(exc))
        else:
            st.session_state["paired_result"] = (key, result)
    if "paired_result" not in st.session_state:
        return
    old, result = st.session_state["paired_result"]
    if old != key:
        st.warning("Previous run · inputs changed. Run again to update this report.")
    pair = result["pairwise_disagreements"][0] if "rows" in result else result
    st.subheader(f"Accuracy · {pair['verdict'].capitalize()}")
    if "rows" in result:
        st.caption("PyMatching → correlated PyMatching · " + f"{result['configuration']['shots']:,} shared shots")
    else:
        st.text(f"Baseline: {pair['baseline']} · Candidate: {pair['candidate']} · {pair['shots']} shots")
        st.caption(result["source"])
    baseline, candidate, delta = st.columns(3)
    for col, field in ((baseline, "baseline"), (candidate, "candidate")):
        col.metric(f"{field.title()} error rate", f"{pair[field + '_error_rate']:.3%}", border=True)
    delta.metric("Change in percentage points", f"{pair['error_delta'] * 100:+.3f}", border=True)
    st.write(
        f"Candidate minus baseline · **{100 * pair['delta_low']:+.3f} to {100 * pair['delta_high']:+.3f}** "
        f"percentage points (conservative 95% interval). Lower favors the candidate. "
        f"Selected margin **{100 * pair['accuracy_margin']:.3f}** points."
    )
    st.write(
        f"Fixed **{pair['left_only_wrong']}** · Introduced **{pair['right_only_wrong']}** · "
        f"Both correct **{pair['both_correct']}** · Both wrong **{pair['both_wrong']}** · "
        f"Different predictions **{pair['disagreement_shots']}**"
    )
    if hints:
        st.info("Aegis · " + recommendation(pair))
    with st.expander("How to interpret this comparison"):
        st.write(summary(pair))
        st.write(
            "The interval must clear the selected margin to claim improvement or regression. "
            "With multiple observables, two different predictions can both be wrong."
        )
    if "rows" in result:
        st.subheader("Decode time")
        st.dataframe(
            [
                {
                    "Decoder": row["decoder"],
                    "Median ms": round(1000 * row["decode_seconds"], 3),
                    "Min ms": round(min(row["decode_trials_seconds"]) * 1000, 3),
                    "Max ms": round(max(row["decode_trials_seconds"]) * 1000, 3),
                    "Shots/s": round(row["decode_shots_per_second"]),
                }
                for row in result["rows"]
            ],
            hide_index=True,
        )
        st.caption(
            f"{result['timing']['trials']} timed batches per decoder after warm-up. "
            "Sampling and compilation excluded. Descriptive only."
        )
        with st.expander("Repeat from a terminal"):
            st.code(result["command"], language="bash")
            st.caption("Compare sample hashes before treating a seeded rerun as identical.")
    st.subheader("Share this result")
    if "samples" in result:
        raw = json.dumps(result, indent=2).encode()
        digest = hashlib.sha256(raw).hexdigest()
        st.download_button("Download replay with samples", raw, "replay.json", "application/json")
        st.caption("Send this digest separately to the reviewer. Run with Aegis installed.")
        st.code(f"python -m aegis_qec.replay replay.json {digest}", language="bash")
        result = {k: v for k, v in result.items() if k != "samples"}
        result["replay_sha256"] = digest
    with st.expander("Inspect record before sharing"):
        st.json(result)
    a, b = st.columns(2)
    a.download_button("Download offline report", report_html(result, pair), "comparison.html", "text/html")
    b.download_button("Download comparison JSON", json.dumps(result, indent=2), "comparison.json", "application/json")
