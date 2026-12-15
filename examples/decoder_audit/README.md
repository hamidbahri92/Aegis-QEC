# Does correlated matching reduce logical failures?

A fixed four-case comparison of ordinary and correlated PyMatching on identical simulated detector samples. The standalone audit uses unpacked arrays and SciPy's exact binomial intervals. Aegis uses packed predictions and beta quantiles. Both paths depend on Stim and PyMatching, so agreement tests the integration and analysis, not the underlying algorithms independently.

## Verify the reference bundle

Run these commands inside `examples/decoder_audit` in the checkout or inside the extracted benchmark bundle, using Python 3.12 on Linux, run the following. Inspect the scripts before running them. Compare the digest against the one provided separately by the author.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py records c699b2da6149b66024bf07c288ea574a9266f8531c10823cab200d255fedc0f4
```

Expect four lines matching the table and a final PASS. Add `--resample` to also regenerate the exact samples. Stim seeds can behave differently across versions, instruction sets and sampling strategies. A resampling difference should be reported separately from a saved-sample failure. Neither SHA-256 nor the script certifies authorship. The digest covers all 12 reference files through the manifest.

## Reference observations

Each row has 50,000 shots. Differences are candidate minus baseline in percentage points. Negative favors correlation. Fixed means only baseline failed. Introduced means only the candidate failed.

| Memory | Noise | Seed | Baseline errors | Correlated errors | Fixed | Introduced | Difference (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---|
| X | 0.006 | 71001 | 1365 | 1024 | 630 | 289 | −0.6820 [−0.8718, −0.4921] |
| Z | 0.006 | 71002 | 1184 | 945 | 508 | 269 | −0.4780 [−0.6539, −0.3020] |
| X | 0.001 | 71003 | 7 | 4 | 4 | 1 | −0.0060 [−0.0225, +0.0110] |
| Z | 0.001 | 71004 | 8 | 3 | 6 | 1 | −0.0100 [−0.0284, +0.0090] |

Both higher-noise intervals exclude zero. Both low-noise cases are inconclusive. The improvement margin is zero. These observations cannot establish a hardware threshold, practical benefit or universal winner.

## Protocol and limits

- Stim rotated surface-code memory, distance 5, five rounds, one observable. The listed probability applies separately to after-Clifford depolarization, before-round data depolarization, measurement flips and reset flips. The circuit files specify the operations exactly. Detector error models use decomposition.
- The budget, seeds and cases are fixed in verify.py. No early stopping or pooling. A shot fails if the predicted observable differs from simulated truth. Each decoder sees the same samples in order. Predictions are scored separately from execution time.
- For independent identically distributed shots, form two 97.5% two-sided Clopper–Pearson intervals for the probabilities of a fix and an introduction. Subtract opposite endpoints to obtain conservative 95% coverage per case by Bonferroni. No family-wide confidence guarantee across four cases.
- Aegis 1.2.0 source commit 1c06dfe73f130ec619c122b2e32c0ff0a603ef39, Python 3.12 on Linux, AMD EPYC 9V74 cloud CPU. Each record contains versions and four alternating decode timings after warm-up. Shared-host timings are descriptive and excluded from verification.
- The verifier checks the manifest, circuit and model bytes, sample digests, predictions, failure counts, discordant counts, interval endpoints and verdicts. For a negative control, modify a copy of one record and confirm the verifier exits unsuccessfully.

## Generate a separate run

If working from the source checkout without the bundled records, create a new set instead. In a separate environment install the Aegis revision above with its full dependencies and the versions in requirements.txt. Run `python generate.py new-records` from this directory. Use the newly printed digest with `python verify.py new-records DIGEST`. Recomputed timings change the manifest digest even if predictions match. Compare counts and sample hashes before interpreting differences.

For an independent review please record the environment, command, digest, four outputs and whether saved replay and optional resampling passed separately. Include any discrepancies, including negative findings. No user circuits are required.


## Share a replication

[Open a research report](https://github.com/hamidbahri92/Aegis-QEC/issues/new?template=research-result.yml&title=%5BResearch%5D%20Decoder%20audit%20replication). A failed installation or one unexpected count is useful feedback too. Please remove private paths and identifiers. You can paste this compact summary into the observation field.

```text
Revision and platform:
Saved samples: matched / differed / blocked
Optional seeded regeneration: matched / differed / not run
First mismatch or point of confusion:
What evidence would you need before switching decoders?
```

## Independent convention qualification

The reference replay above establishes integration agreement, not independent physics.
The additional tests in `tests/test_packed_conventions.py` separate binary conventions
from logical-operator grounding. Run from the repository root in an environment with
Aegis and the full dependencies installed:

```bash
python -m pip install -e ".[full,dev]"
python -m pytest -q tests/test_packed_conventions.py tests/test_decoder_plugin_sdk.py
python examples/decoder_audit/verify.py examples/decoder_audit/records c699b2da6149b66024bf07c288ea574a9266f8531c10823cab200d255fedc0f4
```

The last command requires the published dependency versions in requirements.txt.
The tests exhaust all 1,024 binary detector patterns for two logical observables
and ten logical observables, with independently computed integer-byte/parity answers.
They compare Stim deterministic fault samples, unpacked PyMatching, ordinary and
correlated Aegis packed/file decoding, and exact-shot scoring. Deliberate bit reversal,
observable swaps, nonzero padding and trailing file bytes must be detected.

A separate coordinate-based rotated-code oracle calculates stabilizer and logical
anticommutation parities for final data-qubit X/Y/Z faults in both memory bases at
distances three and five. Full conjugate logical strings must flip the logical
observable without syndrome, while stabilizer-supported faults must not. The test
does not derive logical support from Stim's OBSERVABLE_INCLUDE records. It uses
Stim detector coordinates only to align the predicted syndrome to its output indices.

These are finite, deterministic convention tests, not proofs of all circuit-level
faults, arbitrary code layouts, decoder optimality or hardware performance.
The exhaustive synthetic fixture is not a representative noise distribution.
Boundary checks and plugin input isolation add work to timed decoding, so old
throughput measurements must not be interpreted as measurements of the new code.
The immutable reference records and manifest remain unchanged.
