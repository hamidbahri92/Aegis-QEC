# Aegis QEC — Quantum Error Correction Toolkit for Surface Codes

[![PyPI](https://img.shields.io/pypi/v/aegis-qec.svg)](https://pypi.org/project/aegis-qec/)
![Python](https://img.shields.io/pypi/pyversions/aegis-qec.svg)
[![CI](https://github.com/hamidbahri92/Aegis-QEC/actions/workflows/ci.yml/badge.svg)](https://github.com/hamidbahri92/Aegis-QEC/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/hamidbahri92/Aegis-QEC/blob/main/LICENSE)
**Aegis QEC is an open-source Python toolkit for quantum error correction and surface-code decoding. It connects Stim detector error models to PyMatching sparse-blossom MWPM, adds calibrated and erasure-aware decoding, reproducible benchmarks, explicit validation, and research workflows for fault-tolerant quantum computing.**

Use Aegis when you want to run complete QEC experiments rather than wire together a decoder, noise model, validation layer, benchmark harness, and reporting pipeline yourself. It provides surface-code graph construction, faithful Stim DEM decoding, calibrated edge costs, correction-edge reconstruction, batch execution, controlled decoder comparisons, a Python API, command-line tools, and an optional Streamlit workbench.

The PyPI distribution is **`aegis-qec`**. The public Python namespace is **`aegis_qec`**. The historical **`a3d`** namespace remains importable for compatibility.

## Reproduce a decoder comparison

[Check 200,000 simulated shots without installing Aegis](examples/decoder_audit/README.md). Compare standard and correlated PyMatching on identical samples. Both low-noise cases were inconclusive. Can you reproduce the counts on your machine? [Share a result or discrepancy](https://github.com/hamidbahri92/Aegis-QEC/issues/new?template=research-result.yml&title=%5BResearch%5D%20Decoder%20audit%20replication).

## Learn and contribute to quantum error correction

New to quantum error correction, studying surface codes, teaching a course, or testing a decoder? Start with [Learn, test, and contribute](docs/START_HERE.md). It offers a runnable first experiment, clearly distinguishes simulation from hardware results, and invites reproducibility reports, questions, teaching improvements, and small pull requests. Join our [community discussions](https://github.com/hamidbahri92/Aegis-QEC/discussions/53) for questions, ideas, and collaboration; see [Contributing](CONTRIBUTING.md) for the development workflow and [Issues](https://github.com/hamidbahri92/Aegis-QEC/issues) for reproducible reports and focused tasks.

## Try Aegis in your browser (free community-hosted demo)

Aegis has a separate, small, read-only Streamlit entry point at [streamlit_app.py](streamlit_app.py) for public hosting. It lets visitors explain one simulated surface-code shot or run a four-point teaching study without accessing the full research workbench's filesystem features. The demonstration restricts code distance, error probability, seed, and shot counts, and lets visitors download reproducibility JSON without writing files on the server.

To put a public demo online, sign in at [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app**, select repository `hamidbahri92/Aegis-QEC`, branch `main`, and entrypoint file `streamlit_app.py`. Select Python 3.12 if the host asks. The repository-root `requirements.txt` installs the existing Aegis engines, Streamlit, and Stim. Once Streamlit confirms a successful deployment, share the **actual** app URL; no permanent live demo URL is claimed here yet. Streamlit's free tier has resource limits and sleeps when unused.

The demonstration executes the real Stim and PyMatching implementations, but its very small studies must **not** be interpreted as physical thresholds or conclusive decoder comparisons. Run `aegis gui` locally for the full research interface.

For students who want to modify Python code rather than use a hosted web form, [open the educational notebook in Google Colab](https://colab.research.google.com/github/hamidbahri92/Aegis-QEC/blob/main/notebooks/educational_demo.ipynb). Its first cell installs the public package into the temporary Colab session; free CPU access depends on Google's capacity and limits.


## Install Aegis QEC

Install the surface-code QEC toolkit from PyPI and verify the decoder stack immediately:

Aegis QEC requires Python 3.10 or newer.

For the validated core:

```bash
python -m pip install -U aegis-qec
aegis doctor
aegis demo
```

For Stim detector-error-model workflows and the full scientific extras:

```bash
python -m pip install -U "aegis-qec[full]"
```

For the optional Streamlit graphical workbench:

```bash
python -m pip install -U "aegis-qec[gui]"
aegis gui
```

For development:

```bash
python -m pip install -e ".[dev,gui]"
```

`aegis doctor` reports the installed versions, platform, active MWPM backend, optional dependencies, and a known-answer sparse-blossom self-test.

## What Aegis QEC does

Aegis sits between low-level decoder libraries and complete quantum-error-correction experiments. Its job is to make the experiment plumbing explicit, inspectable, reproducible, and testable.

A typical Aegis workflow is:

1. define a rotated surface-code layout and experiment configuration;
2. build X-sector and Z-sector decoding graphs;
3. assign uniform, calibrated, erasure-aware, or experimentally reweighted edge costs;
4. decode detector events with the selected decoder;
5. reconstruct concrete correction edges rather than returning only abstract defect pairings;
6. validate correction behavior or logical observables against an independent oracle;
7. record benchmark configuration, seeds, versions, and artifacts for reproducibility.

The strongest validated path uses PyMatching's sparse-blossom implementation of minimum-weight perfect matching. Aegis also exposes experimental decoders and reweighting methods for research.

## Quick Python example

```python
from aegis_qec import AegisConfig, DecoderRuntime, RotatedSurfaceLayout

cfg = AegisConfig(distance=5, rounds=6)
runtime = DecoderRuntime(cfg, RotatedSurfaceLayout(cfg.distance))

n_x = len(runtime.builder.node_order("X"))
n_z = len(runtime.builder.node_order("Z"))

result_x, result_z = runtime.decode_from_syndromes_uniform(
    [0] * n_x,
    [0] * n_z,
)

print(result_x.corrections)
print(result_z.corrections)
```

`AegisConfig()` defaults to `decoder_type="mwpm"`. That path compiles the Aegis graph into `pymatching.Matching`, translates Aegis boundary edges into PyMatching virtual-boundary edges, assigns fault identifiers to graph edges, and reconstructs the returned correction vector as concrete Aegis `Edge` objects.

The backend identifies itself as:

```text
pymatching-sparse-blossom
```

There is no NetworkX fallback in the default MWPM path.

## Surface-code graphs and calibrated costs

Aegis graph nodes carry sector, coordinate, time index, and role metadata. Edges represent spatial, temporal, or boundary relationships and carry weights plus optional erasure probabilities.

The runtime can create uniform weights for controlled experiments or derive effective costs from configuration fields such as data-error probability, measurement-error probability, leakage probability, and time-weight scaling.

This makes it possible to test whether informative non-uniform probabilities actually improve decoding on identical sampled errors instead of comparing different workloads.

Aegis also contains experimental cost-adjustment paths including correlation-aware MWPM, belief-propagation reweighting, Transformer-based reweighting, leakage information, and multi-pass decoding. These are research surfaces and should be reported explicitly when used.

## Stim detector error models

A Stim detector error model describes possible error mechanisms. It does **not** contain the observed detector events for a particular shot. Aegis keeps those objects separate.

For faithful DEM decoding, use `PyMatchingMWPMDecoder`:

```python
from a3d.decoder_mwpm_pm import PyMatchingMWPMDecoder

decoder = PyMatchingMWPMDecoder()
prediction = decoder.decode_from_dem(
    "error(0.01) D0 D1\n",
    syndrome=[1, 1],
)
```

Calling `decode_from_dem` without explicit detector bits raises an error. Batch decoding is available through `decode_dem_batch`, allowing one compiled matcher to process many detector shots.

The historical text-to-`DecodingGraph` helper in `a3d.stim_adapter` is a lossy compatibility projection for a narrow DEM subset. It cannot faithfully encode arbitrary Stim hyperedges, repeat structure, logical observables, or all detector-shift semantics. Use the direct Stim/PyMatching bridge when detector-error-model fidelity matters.

## Decoder families

The default `mwpm` decoder is the best-tested Aegis path and is backed by PyMatching sparse blossom.

Aegis also includes research paths for:

- pipelined or two-pass MWPM;
- correlation-adjusted MWPM;
- union find with erasure handling;
- greedy decoding;
- ordered-statistics decoding and optional OSD polishing;
- belief-propagation graph reweighting;
- Transformer-based edge-cost reweighting.

These experimental paths are useful for decoder research, but they do not all have the same validation status as the default sparse-blossom and direct DEM paths.

See [Algorithms](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/ALGORITHMS.md) for implementation details and trust boundaries.

## Explain one QEC shot

For teaching and decoder debugging, inspect one complete circuit-level shot instead of only aggregate rates:

```bash
aegis explain --distance 5 --p 0.01 --basis x --seed 1234
```

Aegis records the fired detector IDs and space-time coordinates, PyMatching MWPM defect pairings and boundary matches, the correction-path edges, actual and predicted logical observables, the logical outcome, and circuit/DEM/shot provenance hashes. It also writes a visualization of the fired detector geometry and matching pairs.

The same workflow is available in the **Explain one shot** tab of `aegis gui`.

## Reproducible circuit studies

For student projects, theses, decoder integration work, and research prototypes, Aegis can run a complete Stim circuit-level study and preserve the result as reusable artifacts:

```bash
aegis study \
  --distance 3 5 7 \
  --p 0.003 0.006 0.01 \
  --shots 5000 \
  --basis x \
  --seed 1234
```

The command generates rotated surface-code memory circuits with Stim, samples detector events and logical observables, decodes those exact shots through the Aegis direct DEM bridge, reports logical-error rates with 95 percent Wilson confidence intervals, and writes JSON, CSV, and PNG artifacts. The JSON includes the experiment parameters, per-point seeds, dependency versions, environment details, timings, and the exact noise-model mapping used by the study.

The same workflow is available in the **Circuit study** tab of `aegis gui`, including downloadable reproducibility records.

See the [Research Guide](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/RESEARCH_GUIDE.md) for student project ideas, practitioner workflows, interpretation boundaries, and the Python API.

## Research platform and large campaigns

For larger Monte Carlo work, Aegis integrates Sinter instead of reimplementing its multiprocessing collector:

```bash
aegis campaign \
  --distance 3 5 7 \
  --p 0.003 0.006 0.01 \
  --decoder pymatching aegis-pymatching \
  --workers auto \
  --max-shots 1000000 \
  --max-errors 1000 \
  --resume research_out/campaign.csv
```

Campaigns are durable and resumable. Sinter task identities bind the exact circuit, detector error model, decoder, and metadata. Aegis adds circuit and DEM hashes, confidence intervals, environment information, JSON summaries, and plots.

Aegis also accepts existing Stim circuit files:

```bash
aegis campaign --circuit experiment.stim --workers auto
```

When two decoders must be compared on exactly the same detector shots, use the paired comparison path:

```bash
aegis compare \
  --decoder aegis-pymatching aegis-pymatching-correlated \
  --distance 5 --p 0.006 --shots 100000 --seed 1234
```

The comparison artifact hashes the shared detector and observable samples and reports pairwise decoder disagreement.

Aegis can also decode standard external detector-shot data:

```bash
aegis predict --dem experiment.dem --dets shots.b8 --out predictions.b8
```

The prediction provenance record hashes the DEM, detector shots, and output, making this path suitable for data produced outside Aegis.

Campaign artifacts can be analyzed with a first-order finite-size scaling model instead of eyeballing curve crossings:

```bash
aegis scaling \
  --campaign research_out/campaign.json \
  --decoder pymatching \
  --out-json research_out/scaling.json \
  --plot research_out/scaling.png
```

The scaling analysis fits aggregated binomial logical-failure counts, profiles the critical physical-error probability over the scaling exponent, reports a profile-likelihood interval and AIC comparison, and warns when the sampled grid cannot support a stable threshold-like conclusion.

Third-party research decoders can register through the `aegis_qec.decoders` entry-point group and then participate in campaigns, exact-shot comparisons, and detector-file prediction without modifying Aegis itself. A plug-in may implement either Sinter's compiled batch interface or its file interface; Aegis supplies the missing side automatically.

Before publishing a decoder plug-in:

```bash
aegis validate-decoder my-decoder
```

The conformance suite checks bit-packed dtype and shape, a deterministic known-answer decode, file round-trip behavior, and multiprocessing picklability.

See [Decoder Plug-in SDK](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/DECODER_PLUGINS.md) for the extension contract, and [Platform](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/PLATFORM.md) for the plug-in contract, Sinter architecture, hardware provenance rules, and campaign semantics.

## Version-controlled experiments

A PyPI installation includes curated starting points:

```bash
aegis templates
aegis init-experiment first-study --out experiment.json
aegis experiment experiment.json
```

The catalog covers a first surface-code study, one-shot explanation, exact-shot decoder comparison, resumable scaling campaign, and a compact practitioner regression campaign.

For team research, coursework, CI, or results that need to be handed to another lab, put the experiment itself in a JSON manifest:

```bash
aegis experiment examples/experiment-study.json
```

Aegis executes the declared operation, records the exact manifest hash and software environment, hashes local inputs and generated artifacts, writes an `aegis-run.json` record, and packages the evidence into a self-verifying `.aegis.zip` research bundle.

Verify a received bundle without extracting it:

```bash
aegis verify-bundle surface-code-class-project.aegis.zip
```

Manifest version 1 supports studies, campaigns, exact-shot comparisons, external detector-shot prediction, finite-size scaling, and one-shot explanations. The JSON Schema is in `schemas/experiment-v1.schema.json`.

See [Experiments](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/EXPERIMENTS.md) for the manifest format, bundle integrity model, team workflow, and Python API.

## Reusable syndrome datasets

For decoder training, exact dataset reuse, machine-learning experiments, or repeated benchmarking, Aegis can generate a resumable HDF5 dataset:

```bash
aegis dataset generate \
  --out research_out/surface-d5-p006.h5 \
  --distance 5 \
  --p 0.006 \
  --shots 1000000 \
  --seed 1234 \
  --chunk-size 50000

aegis dataset inspect research_out/surface-d5-p006.h5

aegis dataset evaluate research_out/surface-d5-p006.h5 \
  --decoder aegis-pymatching aegis-pymatching-correlated \
  --split test
```

The file preserves syndromes, logical observables, deterministic train/validation/test labels, the exact circuit and detector error model, raw error-mechanism probabilities, sparse detector/observable incidence, optional dense check/observable matrices, and content hashes.

Generation can stop after a bounded number of chunks and resume later without changing the resulting scientific sample hashes. Resume requests with incompatible configuration are rejected.

See [Datasets](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/DATASETS.md) for the HDF5 schema, integrity model, sparse hyperedge representation, and large-dataset workflow.

## Research projects and publication packages

Aegis can now carry a project from a research question to reviewer-facing evidence:

    aegis project init --out research-project.json --author "Your Name"
    aegis project freeze research-project.json
    aegis project run research-project.json --workspace research_out/project
    aegis project audit research-project.json --require-protocol-lock
    aegis paper build research-project.json --out submission --require-protocol-lock
    aegis paper verify submission.zip

Research-project manifests connect hypotheses, experiment manifests, artifacts, and claims. Quantitative result claims can point to exact JSON fields and predicates; unsupported result claims fail the audit.

After running a project, use `aegis project collect research-project.json research_out/project/project-run.json` to automatically verify and pin its experiment results and bundles into the project's evidence inventory. A later audit detects modified evidence. Aegis does not invent scientific claims from collected measurements.

The publication builder produces LaTeX and Markdown manuscript sources, a claim-to-evidence appendix, reviewer roadmap, reproduction instructions, environment metadata, artifact hashes, a submission checklist, and a verifiable ZIP. Blind-review packaging removes declared authors and local source paths, while still requiring authors to inspect arbitrary artifacts for identity leaks.

Aegis will use Tectonic or latexmk when available, but manuscript-source generation does not require a LaTeX installation.

See [End-to-end research projects](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/RESEARCH_PROJECTS.md).

## Exploratory multi-objective discovery

Aegis can search experiment parameters without leaving the reproducibility
system:

```bash
aegis discover init --out discovery.json
aegis discover run discovery.json --out research_out/discovery
```

Each candidate is a normal Aegis experiment with its own manifest and run
record. Random search is available as a transparent baseline; the evolutionary
mode uses non-dominated sorting, crowding-distance diversity, crossover, and
bounded mutation.

Multiple objectives remain visible as a Pareto front instead of being hidden
behind one undocumented weighted score. Failed candidates are preserved in the
search record.

Discovery is explicitly exploratory. Aegis writes fresh-seed, unexecuted
confirmation manifests for Pareto candidates so the selected design can be
tested under a frozen confirmatory protocol instead of reusing search-selected
evidence as confirmation.

See [Discovery](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/DISCOVERY.md)
for parameter JSON pointers, objective definitions, durable resume, Pareto
semantics, and the exploration/confirmation boundary.

## Benchmarking and validation

Aegis deliberately separates different kinds of evidence because decoder-kernel speed, end-to-end application latency, structural correctness, and circuit-level logical performance are not interchangeable.

### End-to-end Aegis latency

```bash
aegis benchmark --decoder mwpm --distance 5 --rounds 6 --steps 1000
```

or:

```bash
aegis-bench realtime --decoder mwpm --distance 5 --rounds 6 --steps 1000
```

These measurements include Aegis orchestration around the decoder, so they should not be presented as raw sparse-blossom kernel timing.

### Circuit-level DEM acceptance

```bash
aegis-bench circuit-acceptance --distance 3 --rounds 3 --shots 1000 --p 0.01 --seed 1234
```

This benchmark generates a noisy Stim rotated-surface-code memory circuit, samples detector events and logical observables, and requires the Aegis direct DEM bridge to reproduce raw PyMatching predictions on the same shots.

### Controlled calibration advantage

```bash
aegis-bench calibration-advantage \
  --shots 10000 \
  --seed 20260928 \
  --out-json bench_out/calibration.json \
  --plot bench_out/calibration.png
```

Uniform and calibrated decoders receive the same sampled physical error chains. The experiment has exact residual-chain logical ground truth for its controlled graph and reports paired statistics, confidence intervals, expected rates, and relative improvement.

### Structural stress testing

```bash
aegis-bench sweep --decoder mwpm --p 0.01 0.02 0.04 --distance 5 --rounds 6 --trials 200
```

Structural sweeps test correction-chain behavior on synthetic detector patterns. They are software-validation tools, not physical logical-error-rate or threshold estimators.

Read [Benchmarking](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/BENCHMARKING.md) before interpreting or publishing results.

## Sparse-blossom performance attribution

Aegis QEC uses PyMatching's sparse-blossom MWPM implementation. The published sparse-blossom work by Oscar Higgott and Craig Gidney reports very large speedups over older matching approaches, including a greater-than-one-hundred-thousand-times comparison with a NetworkX implementation at large code distance in the paper's benchmark.

Those are upstream PyMatching results, not blanket Aegis end-to-end speed claims.

If you publish Aegis timings, report the workload, Aegis version, PyMatching version, Python version, operating system, CPU, code distance, rounds, sample count, weight policy, optional reweighting or polishing settings, and whether the number is decoder-only or end-to-end.

Reference: Oscar Higgott and Craig Gidney, *Sparse Blossom: correcting a million errors per core second with minimum-weight matching*, Quantum 9, 1600 (2025), DOI 10.22331/q-2025-01-20-1600.

## Command-line interface

The primary command is `aegis`.

```text
aegis doctor
aegis demo
aegis study
aegis campaign
aegis compare
aegis scaling
aegis explain
aegis templates
aegis init-experiment
aegis experiment
aegis verify-bundle
aegis dataset generate
aegis dataset inspect
aegis dataset evaluate
aegis discover init
aegis discover run
aegis project init
aegis project audit
aegis project collect
aegis paper build
aegis paper verify
aegis predict
aegis decoders
aegis validate-decoder
aegis benchmark
aegis gui
```

Specialized and compatibility entry points are also installed:

```text
aegis-run
aegis-metrics
aegis-threshold
aegis-export-header
aegis-bench
aegis-gui
aegis-ci
```

The historical `aegis-threshold` command is retained for compatibility. Its structural sweep is not a physical QEC threshold estimator.

## Graphical workbench

Installing `aegis-qec[gui]` provides the optional Streamlit workbench:

```bash
aegis gui
```

The GUI is intended for interactive exploration. Its Circuit study workflow uses the same research implementation as the CLI and can export the JSON and CSV records needed to reproduce a study.

The **Research lifecycle** tab now provides guided project creation, protocol freezing, evidence audits, experiment execution, adaptive discovery with Pareto-front inspection, independent confirmation-manifest downloads, and LaTeX/reviewer submission packages. All operations use the same underlying APIs as the CLI. Long-running computations execute on the local application host, and the GUI never labels exploratory search results as independently confirmed.

Scripted or published work should still preserve the exact command, version, seed, and exported artifacts.

## Package architecture

The public high-level API lives under `aegis_qec`.

The historical `a3d` namespace contains much of the lower-level implementation, including decoding graphs, MWPM adapters, detector-error-model integration, calibration and correlation logic, experimental decoders, and research modules.

The `bench` package provides reproducible benchmark and acceptance commands.

The `gui` and `scripts` packages provide the optional interactive workbench and launch helpers.

A detailed package-level mental model is available in [Overview](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/OVERVIEW.md).

## Validation status

The default MWPM path has the strongest test coverage. Tests verify sparse-blossom backend identity, detector-to-detector and detector-to-boundary corrections, virtual-boundary translation, correction-edge reconstruction, matcher reuse for batch decoding, comparison with PyMatching's independent decoded-edge oracle, explicit DEM detector inputs, and circuit-level DEM parity.

Hosted CI tests Ubuntu and Windows on Python 3.10, 3.11, and 3.12. It runs repository defect lint, stricter lint over release-critical surfaces, the full pytest suite, command-line smoke tests, package builds, Twine metadata and README rendering checks, built-wheel installation, circuit acceptance, and the controlled calibration benchmark.

Experimental decoders and hardware-facing research modules remain intentionally distinguished from the best-validated production path.

## Reproducible research

For results intended for comparison or publication, preserve:

- the Aegis version or exact commit;
- Python, PyMatching, Stim, NumPy, and optional dependency versions;
- operating system and processor;
- decoder and optional polishing or reweighting settings;
- code distance and number of rounds;
- graph construction and weight policy;
- random seed and input-generation procedure;
- sample count and timed region;
- raw JSON, plots, logs, or other output artifacts.

Aegis is intentionally explicit about what each benchmark establishes so that structural tests, controlled models, circuit-level acceptance, and upstream decoder results are not conflated.

## Develop locally

```bash
git clone https://github.com/hamidbahri92/Aegis-QEC.git
cd Aegis
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,gui]"
aegis-ci
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

See [Contributing](https://github.com/hamidbahri92/Aegis-QEC/blob/main/CONTRIBUTING.md) before opening a pull request.

## Documentation

- [Overview](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/OVERVIEW.md) — architecture, package identity, graph model, interfaces, and validation surfaces.
- [Algorithms](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/ALGORITHMS.md) — sparse-blossom MWPM, graph translation, DEM decoding, erasures, and experimental decoders.
- [Benchmarking](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/BENCHMARKING.md) — performance methodology, circuit acceptance, calibration experiments, structural sweeps, and reproducibility.
- [Research Guide](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/RESEARCH_GUIDE.md) — circuit studies, student projects, practitioner workflows, uncertainty, artifacts, and reproducible reporting.
- [Platform](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/PLATFORM.md) — resumable Sinter campaigns, exact shared-shot comparisons, decoder plug-ins, and hardware provenance.
- [Experiments](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/EXPERIMENTS.md) — version-controlled manifests, hashed run records, portable research bundles, and integrity verification.
- [Decoder Plug-in SDK](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/DECODER_PLUGINS.md) — third-party decoder registration, interoperability contract, conformance tests, and deployment into campaigns.
- [Datasets](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/DATASETS.md) — resumable HDF5 syndrome datasets, deterministic splits, error-mechanism incidence, and integrity verification.
- [Research Projects](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/RESEARCH_PROJECTS.md) — protocol freezing, claim-to-evidence audits, LaTeX manuscript generation, blind-review packaging, and reviewer verification.
- [Discovery](https://github.com/hamidbahri92/Aegis-QEC/blob/main/docs/DISCOVERY.md) — resumable random/evolutionary experiment search, Pareto fronts, and independent confirmation manifests.

## Project scope

Aegis QEC is built for **quantum error correction**, **surface-code and rotated-surface-code decoding**, **minimum-weight perfect matching (MWPM)**, **sparse blossom**, **PyMatching**, **Stim detector error models**, **calibrated and erasure-aware decoding**, **decoder benchmarking**, and **fault-tolerant quantum computing research**.

## Cite Aegis QEC

If Aegis QEC contributes to your research, cite the software and the decoder papers used by your experiment. Machine-readable citation metadata is provided in [CITATION.cff](https://github.com/hamidbahri92/Aegis-QEC/blob/main/CITATION.cff).

If the project saves you time, a GitHub star helps other quantum-error-correction researchers discover it. Reproducible bug reports, benchmark improvements, decoder implementations, tests, and documentation contributions are welcome.

## License

Aegis QEC is released under the MIT License. See [LICENSE](https://github.com/hamidbahri92/Aegis-QEC/blob/main/LICENSE).
