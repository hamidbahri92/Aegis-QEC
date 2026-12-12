# Benchmarking Aegis QEC

For the Research Lab milestone, use the [decoder comparison definition of done](DECODER_COMPARISON_DONE.md) to review release evidence.

Aegis QEC exposes several benchmarks that answer different questions. Keeping those questions separate is the easiest way to avoid misleading performance or error-correction claims.

## One rule to remember

A decoder-kernel benchmark, an Aegis end-to-end latency measurement, a structural software stress test, and a circuit-level logical-error experiment are not interchangeable.

Always name the workload and the measurement boundary.

## Aegis end-to-end latency

Use either:

```bash
aegis benchmark --decoder mwpm --distance 5 --rounds 6 --steps 1000
```

or:

```bash
aegis-bench realtime --decoder mwpm --distance 5 --rounds 6 --steps 1000
```

The benchmark generates deterministic synthetic detector-bit inputs, runs the selected Aegis runtime path, and reports p50, p95, and p99 latency.

This is an Aegis end-to-end measurement. Depending on configuration, the timed path can include graph handling, cost transformation, PyMatching decoding, correction reconstruction, optional reweighting, and Python orchestration.

For a result intended for comparison or publication, record the Aegis version, PyMatching version, Python version, operating system, processor, decoder, code distance, number of rounds, sample count, weight policy, optional reweighter or polishing settings, and whether graphs or matchers were reused.

## Upstream PyMatching performance

Aegis QEC uses PyMatching's sparse-blossom implementation for default MWPM. Higgott and Gidney report sub-microsecond-per-round decoding for a distance-17 surface-code workload at 0.1 percent circuit-level depolarizing noise on one CPU core, and the paper reports extremely large improvements over older matching implementations, including a greater-than-one-hundred-thousand-times comparison with a NetworkX implementation at large code distance.

Those are upstream PyMatching results under the paper's workload and hardware. They are not universal Aegis end-to-end speedups.

Reference: Oscar Higgott and Craig Gidney, *Sparse Blossom: correcting a million errors per core second with minimum-weight matching*, Quantum 9, 1600 (2025), DOI 10.22331/q-2025-01-20-1600.

## Circuit-level DEM acceptance

Run:

```bash
aegis-bench circuit-acceptance --distance 3 --rounds 3 --shots 1000 --p 0.01 --seed 1234
```

Aegis generates a noisy rotated surface-code memory circuit with Stim, samples detector events together with logical observables, and decodes the same detector shots in two ways: directly through raw PyMatching and through `PyMatchingMWPMDecoder.decode_dem_batch`.

The command reports adapter mismatches and the logical-error rate of each prediction stream against the sampled logical observables.

A zero adapter-mismatch count is strong evidence for the DEM bridge on the sampled workload because both paths receive the same detector shots and must return the same observable predictions. It does not validate Aegis's custom graph builder because the DEM path delegates graph construction to PyMatching.

## Controlled calibration-advantage experiment

Run:

```bash
aegis-bench calibration-advantage \
  --shots 10000 \
  --seed 20260928 \
  --out-json bench_out/calibration.json \
  --plot bench_out/calibration.png
```

This experiment uses a deliberately small graph where two distinct physical error chains can produce the same detector syndrome but differ by a boundary-to-boundary logical path. That lets the benchmark evaluate the residual chain, physical error XOR correction, against exact logical ground truth for the model.

The uniform decoder receives one global probability on every edge. The calibrated decoder receives the actual non-uniform edge probabilities. Both decode exactly the same sampled physical error chains.

The output includes failure counts, graph-level logical-failure rates, Wilson ninety-five-percent confidence intervals, paired discordant failure counts, an exact paired-binomial p-value, analytically expected rates, relative reduction, and the uniform-to-calibrated failure ratio.

This demonstrates the behavior of Aegis's non-uniform weight plumbing when the supplied probabilities are informative. It is not evidence that arbitrary real-device calibration records are already converted into physically correct surface-code graph weights.

## Structural correction-chain sweep

Run:

```bash
aegis-bench sweep --decoder mwpm --p 0.01 0.02 0.04 --distance 5 --rounds 6 --trials 200
```

The sweep generates synthetic detector-bit patterns and checks whether proposed correction edges annihilate detector defects and whether the correction chain itself has problematic boundary topology.

The check does not receive a sampled physical error chain and cannot form the physical residual error. It therefore is not a circuit-level logical-error-rate measurement and is not a threshold estimator.

The historical `aegis-threshold` command uses related structural machinery. Its name remains for compatibility, but its output should be described as a structural stress result.

## Custom graph-adapter acceptance

The unit suite also cross-checks Aegis's custom graph adapter against PyMatching's independent `decode_to_edges_array` result. It normalizes both outputs into detector-edge pairs, including virtual-boundary edges, and compares them.

This specifically tests the mapping between PyMatching fault identifiers and Aegis `Edge` objects. It catches bugs where the matching result is correct but the reconstructed Aegis correction path is wrong.

## Reproducibility checklist

For any benchmark you plan to share, preserve the command line or API call, random seed, dependency versions, Aegis commit or release, input generation procedure, machine information, graph and weight policy, optional decoder settings, and raw output artifacts.

When comparing two decoders, feed them equivalent inputs and define the timed region before interpreting a speed ratio.

When reporting logical failure, state what supplied the physical errors, detector events, and logical ground truth.

When quoting sparse-blossom speedups, cite the upstream paper rather than presenting those numbers as measurements made by Aegis.

## Paired decoder comparison in the workbench

Install the full and GUI extras, then run `aegis gui`. Select **Compare decoders** in the sidebar. Set the minimum meaningful change before inspecting outcomes. The GUI uses percentage points. The CLI uses an absolute fraction, so 0.5 points in the GUI equals 0.005 here.

```bash
aegis compare --shots 10000 --seed 1234 --distance 5 --basis x --p 0.006 --trials 4 --accuracy-margin 0.005
```

The baseline is the first decoder. A shot fails if any logical prediction differs from truth. Candidate error rate minus baseline error rate equals (failures introduced minus failures fixed) divided by shots. The two discordant counts each have a marginal binomial distribution for fixed independent identically distributed shots. We compute 97.5% two-sided Clopper-Pearson bounds for each probability and subtract opposite endpoints. Bonferroni gives at least 95% coverage for the difference per pair. This conservative interval does not account for searching many pairs, adaptive stopping or correlated shots. Improvement requires its upper bound below the negative margin. Regression requires its lower bound above the positive margin. Otherwise the verdict is inconclusive.

A single trial times a single decode. For more trials we warm up once, alternate decoder order and report median decode duration and raw times. Use an even count for balanced order. Each trial reuses the same samples. Timing repetitions do not increase the scientific sample size. Timing is descriptive and excludes compilation and sampling. Changed predictions abort the comparison.

### Analyze saved predictions

Select **Compare saved predictions** and download both example files. Each JSON object contains a decoder name, shared batch ID, lowercase SHA-256 digests of the circuit and detector error model, an observable convention string, ordered unique integer shot IDs and equal-width binary strings for truth and predictions in that convention. The 4 MB limit applies separately to each input. Example digests are placeholders. Use actual hashes on real data. The checks compare declarations and order, and cannot detect mislabeled predictions where metadata remains unchanged. This path does not execute uploaded code or establish provenance.

### Reproduce a live result

Enable **Include simulated detector samples and truth** before running. Download the replay JSON and share the displayed digest through a separate trusted channel. Review the report before sharing. Only the replay file includes packed samples. The offline HTML and summary JSON include hashes and configuration. Use **Verify a replay** or run the displayed command with the actual SHA-256 in place of DIGEST.

```bash
python -m aegis_qec.replay replay.json DIGEST
```

Replay is limited to the two built-in Lab decoders and generated circuits. It checks the file digest, circuit and sample hashes, predictions and accuracy against the recorded data. It does not authenticate the author, prove how samples were generated or verify timing. Match the recorded software versions if replay differs.

For browser regression testing, start the workbench on loopback port 8501. In a separate shell with Playwright and Chromium installed run `python scripts/check_comparison_browser.py`.

### Measure operational reliability separately

In **Verify a replay**, find **Measure speed and reliability on this machine**. Alternatively use the CLI with the independently supplied digest.

```bash
python -m aegis_qec.qualification replay.json DIGEST --runs 12 --timeout 15 --speed-margin 0.1 --failure-margin 0 > attempts.json
```

This checks completed, replayable Lab results. Initial verification is a prerequisite outside the timed attempts. Each attempt starts a fresh local process with a wall-clock timeout including startup. Each worker warms up once and reports the median of two decode times. A nonzero exit counts as failed, a timeout as timed out, and unusable output or a prediction hash mismatch as invalid. All three count as operational failures, regardless of logical accuracy. A failed preflight produces no measurement. A failed attempt withholds the speed verdict.

The output keeps each pair in baseline, candidate order. Execution alternates which decoder starts first. Each two-pair block yields the geometric mean of the candidate/baseline decode time ratios. With at least six independent blocks sharing a common median, their minimum and maximum bound that median with at least 96.875% coverage. More blocks make this range more conservative. Speed verdicts require the whole range to clear the chosen margin around 1. Operational failure differences use the same paired interval as logical failures, applied to attempts. These are separate, per-metric intervals. Shared load, thermal drift and dependent failures may invalidate the assumptions. This repeated-batch test cannot establish production uptime.

To recompute the recorded summaries from raw pairs, use the original prespecified margins.

```python
import json
from pathlib import Path
from aegis_qec.qualification import summarize

record = json.loads(Path("attempts.json").read_text())
computed = summarize(record["pairs"], speed_margin=0.1, failure_margin=0)
assert all(record[k] == v for k, v in computed.items())
```

Set `AEGIS_TEST_QUALIFICATION=1` when running the browser check to include the 24-process workload.
