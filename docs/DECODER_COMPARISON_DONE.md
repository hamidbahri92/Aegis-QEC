# Decoder comparison — definition of done

**Release question** — Did the candidate decoder improve on the baseline for this workload, and can another person verify the finding?

**Status** — Acceptance criteria agreed. End-to-end acceptance remains open. This gate applies to the Research Lab comparison milestone. Track completion in a release-specific copy with the commit, test logs, report, bundle digest, reviewer and date. Every box requires evidence.

## 1. Complete the workflow

- [ ] From a clean installation, a user can upload baseline and candidate results with ground truth in a documented format, validate them, and rerun both registered decoders on the same saved samples. Supply a downloadable example and a copyable CLI equivalent.
- [ ] Validate batch identity, ordered shot IDs, observable conventions, circuit and model identity, dimensions and missing or duplicate rows. Reject a same-size reordered file. Explain the mismatch, preserve valid inputs and offer a corrective action.
- [ ] Clearly label analysis-only imports when a decoder or required inputs are unavailable. Never present these as independently reproduced runs.
- [ ] A browser test covers import, run, changed settings, failed retry, recovery, export and reopening. The previous report stays associated with its original settings.

## 2. Justify the conclusion

- [ ] Before running, record workload, versions, metrics, practical improvement margins, sample budget, stopping rule and uncertainty method. Document any exploratory analyses separately.
- [ ] For accuracy, show logical failure counts, rates, paired difference with direction and a validated paired uncertainty interval. Show both correct, baseline alone wrong, candidate alone wrong and both wrong. Count prediction disagreements separately.
- [ ] For speed, run repeated trials with warm-up and balanced order on documented hardware. Report batch size, repetitions, timing scope, variability and uncertainty. Separate compilation and sampling from decoding.
- [ ] For operational reliability, report failed, timed-out and invalid runs over all attempts under the same resource limits. Preserve failures and distinguish them from logical errors. Require repeated trials and uncertainty for an improvement claim.
- [ ] For each metric give a scoped verdict. Claim improvement only when the uncertainty interval clears the predefined improvement margin in the favorable direction. Distinguish regression, inconclusive evidence and unavailable measurements. Show tradeoffs without declaring an overall winner from a single metric.
- [ ] Automated reference tests cover a known improvement, regression, tie, sparse or zero failures, two different wrong multi-observable predictions and an interrupted run. Identical decoders must never receive a fabricated accuracy advantage.

## 3. Deliver independently verifiable evidence

- [ ] Export readable offline HTML, machine-readable results and a versioned verification bundle. Include the exact command, inputs or authorized retrieval instructions, sample hashes, decoder settings, dependencies, environment, assumptions, limitations and verdict rules. Preview sensitive contents before sharing.
- [ ] On a clean machine, someone outside the development team uses the shared package and written instructions without coaching to verify integrity, replay the reference comparison and match the ordered sample hashes, correctness counts and accuracy verdict. Record the reviewer's evidence.
- [ ] Recompute timing and reliability conclusions from recorded trials. Report new measurements separately with hardware and tolerance differences. A changed artifact fails verification with a useful explanation.
- [ ] The repository CI suite and the end-to-end workflow pass on the release candidate. Attach the outputs and record any skipped checks. A skipped required check leaves the gate open.

A scientifically justified inconclusive result is a valid product outcome. A successful demonstration alone cannot close this gate. Marketplace, payments, achievements and companion personality are outside this milestone.
