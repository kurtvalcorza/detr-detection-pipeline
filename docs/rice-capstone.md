# Rice-pest exploratory capstone

**Candidate: passing Colab T4 default Run all recorded on `main` (`9f85155`, 2026-09-28) and on `bfa45cc`; Colab CLI T4 default-path runs recorded on PR #6 heads `49a7ff8` (2026-10-12) and `0ee0de3` (2026-10-14, blob `991ab9aa`; history, REL14); the current blob `997190cf` (transformers 5.20.2) has a Colab CLI T4 default-path run on `76f55be` (2026-12-11), not a browser Run all; maintainer review required.** The implementation is separate
from the original DETR tutorial. Original package code and original notebook are unchanged.

## Agreed scope and source audit

On 2026-09-27, the maintainer explicitly chose an exploratory benchmark using source-image
and duplicate grouping after the archive failed the specification's independent-capture gate.
The user supplied a CC BY 4.0 screenshot; the Zenodo API independently confirmed `cc-by-4.0`.

Source: Deleña, Reymark; Balleras, Gina; Dequiña, Brent Jason; Jumawan, Rexter; Flores, Christine.
*Annotated light-trap rice pest image dataset with detector-derived region-of-interest crops
for species–sex recognition of rice black bug and white stemborer*, version 1.
[Zenodo DOI 10.5281/zenodo.20066074](https://doi.org/10.5281/zenodo.20066074).

Measured archive inventory: 112,940 entries, 112,898 files, 7,098 detection images, 7,097
label files and 91,577 distributed ROI images. The 91,577-row annotation table supplies
reference boxes; canonical crops are reconstructed from these boxes, not taken from the
distributed crop pixels. The “raw” folder contains 7,068 copied image exports although its
manifest lists 7,098. Source preprocessing stretches images to 640×640; some training
variants have augmentation. This cannot be reversed.

All 7,098 acquisition-metadata rows have blank capture date, time, location, trap ID,
camera, operator and notes. Four images contain more than 100 boxes (maximum 106).
One filename family crosses the published train/test split. Human-complete annotation
verification is undocumented. Creator affiliations establish Philippine institutional
provenance, not the origin of every photograph. These findings remain visible in the notebook.

## Specification amendment A1 (exploratory scope)

This amendment records how the implemented capstone departs from the supplied
`PHILIPPINE_RICE_PEST_SURVEILLANCE_CAPSTONE_SPEC.md`, version 1.0. It does not mark
any original gate as passed.

| Specification 1.0 requirement | Status under amendment A1 |
|---|---|
| Independently justified capture groups (§2, §5) | **Not met.** Replaced by source-filename families plus duplicate screening. Groups are not verified capture sessions or specimens. |
| Documented Philippine capture provenance (§2) | **Not met.** Creator affiliation is documented; capture location, date and trap fields are blank. |
| Human-created or human-verified complete annotations (§5, §11) | **Not met.** Published boxes are used as unverified references. |
| Qualification of the full surveillance study (§11) | **Not claimed.** Results measure agreement with published annotations only. |
| Review policy, §7 decision 5 | Implemented as written: ≥80% selective accuracy at ≥50% coverage, otherwise accuracy, then coverage, then margin. |

Scope decision: the maintainer chose the exploratory benchmark on 2026-09-27 after the
archive failed the independent-capture gate (see "Agreed scope and source audit"). The
runtime refuses strict capacity certification for this scope, and the dataset audit
records the three unresolved gates. A future full-scope study needs a new dataset that
meets specification 1.0 unchanged.

## Frozen sample

The frozen sample contains 200 images: 120 train, 40 validation and 40 test, preserving
published roles while selecting one variant per source filename family. Invalid-box families,
the overlapping family, the crowded family and six perceptually duplicate candidates were
excluded before model output. Exclusion details and source metadata hashes are in
`tools/rice_dataset_audit.json`.

There are 2,509 reference boxes: training 713 rice black bug / 991 white stemborer;
validation 186 / 164; test 271 / 184. Selected image bytes total 8,463,531. All selected
SHA-256, decoded image hashes, dimensions and 19,900 dHash pairs were audited. Approximate
duplicate screening cannot establish independent specimens; dorsal/ventral photos may
show the same insect under different filenames. The sample mixes single-insect photographs
and multi-insect trays.

The notebook first downloads a hash-pinned bundle of the 200 selected images (see "Sample
mirror" below). If that fails, it fetches exact ZIP byte ranges from Zenodo and checks member
names, compression, byte lengths, CRCs, SHA-256 and image dimensions. Either way, every image is
re-verified against the manifest. It does not download arbitrary executable source from the
dataset. The published archive is 1,005,857,218 bytes with MD5
`24960c245a3a21b63be95314cc7467da` and SHA-256
`f4a0409977e0615e34f3cf2b936a5ca9dd3a91b153d239e314334ea40c2537f7` (measured 2026-09-28 on a
local copy whose size and MD5 matched Zenodo's). The manifest's `archive.sha256` stays `null` so
that `rice_data.json` keeps the digest bound by the audit. Per-member SHA-256 pins define the
actual experiment. Data/audit JSON use LF to preserve their digest relationship
across Windows and Linux checkouts.

## Implementation

`tools/build_rice_capstone.py` embeds the runtime, CPU contracts, ZIP fetcher, figure renderer,
data/audit/model manifests and a fully hashed Python 3.12 lock. Model files are staged at
immutable revisions with exact byte/hash verification. No repository clone, remote repository
imports, DIMER service, credential or private upload is required for the default path.

The default uses a target-pest DETR head with frozen ResNet backbone, 15 bounded epochs,
gradient accumulation and validation AP50 selection. BioCLIP features remain frozen;
at most 1,000 training crops fit a text-initialised head for 20 epochs, including epoch zero
in validation-loss selection. SigLIP, RGB, majority and training-mean count baselines remain
visible. Capture-group bootstrap becomes source-family bootstrap under the approved scope.

Validation alone selects checkpoints and thresholds. The held-out comparison separates
reference-box classification from full-image detection/classification/counting. Referred
detections remain in raw counts; accepted and unresolved counts are separate. Threshold
activities do not overwrite the canonical policy. Both adapters reload in a fresh process
and reprocess original held-out image exports. The capstone uses explicit versioned adapter
formats and does not claim drop-in compatibility with the original DETR worker adapter.

Exports include predictions, counts, error decomposition, metrics, attribution, manifests,
adapters, receipts and checksums. The default ZIP excludes source photos and annotated panels.
Results measure agreement with published annotations, not independently verified pest counts,
field abundance, crop damage or pesticide-intervention needs. Completion records are optional.

## Review fixes (PR #2 review, 2026-09-28)

The capstone review of PR head `2b8544a` (notebook blob `939beef`) asked for two major and
four minor changes. All were made in the generator and runtime, never by hand in the notebook.

- **M1, detector output validation.** `detections()` checks raw DETR logits and boxes (batch,
  query count, class count, box shape, finite values, normalised range) before the pinned
  postprocessor can drop NaN scores. It then checks the postprocessed rows. `compose()` checks
  BioCLIP embeddings and both species-score distributions. A NaN, Inf or malformed output now
  stops the stage before AP, threshold selection, counts or a receipt. A finite result with
  every score below the operating threshold remains a valid zero count.
- **M2, error diagnosis.** Section 7 shows an error summary per species (reference = correct +
  wrong_out + missed; raw = correct + wrong_in + spurious), a matched-species confusion table,
  the panel inventory including absent categories, and a table of every tagged error in the
  example panels with reference species, predicted species, detector score, species score,
  margin and review state. Panels are colour-coded by outcome, titled with their category,
  and use compact tags in crowded images. Section 3 shows labelled training crops first.
- **m1, review fallback.** The fallback now follows specification §7 decision 5 over every
  nonempty margin, not only those with ≥50% coverage. The selected rule, coverage and accuracy
  are printed in Section 6. This can change the referral workload, not raw counts.
- **m2, learner guidance.** The 1.3-million-character carrier cell is collapsed with a title
  and links to readable source. A glossary defines the metrics. Section 2 shows sample support
  per split and the audit-gate statuses.
- **m3, paired count view.** The threshold activity adds wrong-species totals and follows the
  held-out image whose raw count moves most across lower/canonical/higher thresholds. It checks
  that canonical predictions and the policy lock are unchanged.
- **m4, charts in the bundle.** `results.zip` now includes the four metric charts. Photo
  previews, reference-crop grids and annotated panels stay excluded.

User-visible changes: new output files (`sample_summary.csv`, `audit_gates.csv`,
`error_summary.csv`, `matched_species_confusion.csv`, `error_examples.csv`,
`error_example_counts.csv`, `activity_paired_counts.csv`, `figures/crops.png`), new
`selected_policy.json` fields, a `wrong_species` column in `activity_thresholds.csv`, and
charts in `results.zip`. Invalid model outputs that were previously filtered now stop the run.

Verification (CPU only; not clean-runtime evidence): 119 tests passed with the CI-pinned
CPU stack (102 existing plus 17 new). The M1 tests run the real pinned Transformers 4.57.6
postprocessor on a tiny randomly initialised DETR; they are not pretrained-inference
evidence. Panels were rendered from synthetic geometric placeholders and inspected for a
wrong-species case, a zero-detection image and a crowded image. No model weights, source
photographs or GPU were used. A fresh Colab T4 Run all on the revised head remains pending.

## Sample mirror and error surfacing (2026-09-28)

The Colab run of `a4a0917` failed at data preparation (see "Recorded executions"). Three changes
follow from it, all in the generator and runtime:

- **Hash-pinned mirror.** `tools/rice_mirror.json`, carried into the notebook as `mirror.json`,
  pins a release asset of this repository:
  `https://github.com/kurtvalcorza/detr-detection-pipeline/releases/download/rice-capstone-sample-v1/rice_capstone_sample_v1.zip`,
  8,502,987 bytes, SHA-256 `48b44850c62ff07cce97154180965b9c57855cd5bb58f95b41da3bbb4e513e5d`.
  It holds the 200 selected images at their manifest `relative_path`, `ZIP_STORED`, with sorted
  names, fixed 1980-01-01 timestamps and no directory entries or extra fields. It was built from
  the local Zenodo archive after checking each member's offset, sizes, CRC, SHA-256 and decoded
  dimensions against `rice_data.json`; two builds were byte-identical. Every member is therefore
  byte-identical to its Zenodo ZIP member. `prepare_images` downloads it once (host allowlist,
  64 MiB ceiling, exact size and SHA-256), refuses unsafe or unexpected member names, re-checks
  each member's bytes and SHA-256 before writing, then runs every image through the same cache
  checks as before (bytes, SHA-256, format, dimensions). The bundle is CC BY 4.0 data with the
  attribution recorded in `rice_mirror.json` and the release notes. `rice_data.json` is
  unchanged, so the audit's `manifest_sha256` still binds it.
- **Zenodo fallback.** Any mirror failure prints one line and falls back to Zenodo, which
  remains the source of record. The fallback now reads each member in one bounded range request
  instead of two, uses two threads instead of four, honours `Retry-After` on HTTP 429/503 (capped
  at 90 s, up to six attempts) and does not retry other 4xx errors. Every length, `Content-Range`
  and CRC check is unchanged.
- **Visible errors.** A `checked()` helper runs the bootstrap installs, the Section 2 image
  helper and the figure renderer with captured output. It always prints stdout; on failure it
  prints stderr and raises `RuntimeError` with its tail, so the real exception appears in the
  notebook. `run()` already streamed combined output and is unchanged.

- **Compressed carrier.** Opening the notebook at `c113a9c` in Colab made the browser report
  "page unresponsive": the collapsed carrier cell held its embedded files as one
  1,348,754-character line. The generator now embeds them as zlib-compressed base64 in
  100-character lines, with the SHA-256 of the uncompressed JSON checked before any file is
  written. The notebook shrinks from 1,484,378 to about 297,000 bytes; the carrier cell has about
  2,500 lines, none longer than 192 characters. The decoded files are identical to the generator's
  carried files. `build_rice_capstone.py --check` passes with Windows zlib 1.3.1 and Linux
  zlib 1.3, so parity does not depend on the platform used for regeneration.

User-visible changes: the Section 2 summary gains a `source` field (`mirror` or `zenodo`), and a
failed helper now raises `RuntimeError` instead of `CalledProcessError`. The carrier cell's source
is no longer readable in place; the readable copies linked above it are unchanged.

Verification (CPU only, Windows; not clean-runtime evidence): 130 tests passed with the
CI-pinned CPU stack (119 before plus 11 new in `tests/test_rice_mirror.py`, all offline):
mirror success, bundle-hash mismatch fallback, a tampered member in a valid-hash bundle,
path traversal, host separation, 429 then 206 with `Retry-After`, persistent 429, no retry on
404, and a static check that Section 2 surfaces stderr. Real inputs: with the real manifest,
`rice_mirror.json` and the real bundle bytes served through a stubbed download, all 200 images
verified from the mirror without contacting Zenodo. Forcing the fallback against live Zenodo
fetched and verified all 200 images in 191 s with one range request per member; no 429 was
received, so `Retry-After` handling is covered only by the offline tests. After the release was
published, an anonymous download of the pinned URL (302 to `release-assets.githubusercontent.com`,
8,502,987 bytes) passed the size and SHA-256 checks and verified all 200 images from the mirror.

## Recorded executions

### Maintainer-supplied Colab execution of revision `a4a0917` — 2026-09-28 (FAILED at data preparation)

| Field | Value |
|---|---|
| File | `docs/execution-evidence/2026-09-28/DIMER_Philippine_Rice_Pest_Surveillance_Capstone_a4a0917_failed-prepare.ipynb`, SHA-256 `a62a769256b56ad97e48fe0ecb098891f6fc80d4c10bbb46a2967060ab04228a` (byte copy of the upload) |
| Source match | All 22 cells, ids, order and `dimer` metadata identical to the notebook at `a4a0917` (blob `83c20ae`); no `# @param` or other diffs |
| Runtime | Colab, `Tesla T4`; kernel Python 3.13; isolated environment built from the hashed lock |
| Executed cells | Preflight (1), carrier/bootstrap (2), Section 2 data preparation (3, error); cells 4–10 not executed |
| Result | `CalledProcessError`: the `prepare_images` helper exited with status 1. Its own traceback went to the kernel's raw stderr and is not in the notebook, so the exact exception is unknown. |
| Probable cause (not proven) | Zenodo sends `x-ratelimit-limit: 133` per 60 s window for this archive. Preparing 200 images issues 400 range requests over 4 threads; `read_range` retries twice after 1 s and 2 s, far shorter than `retry-after: 60`. The same helper and manifest passed outside Colab on 2026-09-28 (200 images, all digests verified, 102 s through a throttling proxy). |
| Evidence boundary | Saved outputs were inspected; execution was not independently repeated. No model stage ran, so this run is not evidence for M1–m4 behaviour. |

| Journey | Verdict |
|---|---|
| Preflight and isolated environment | Passed |
| Data preparation | **Failed** |
| Features, training, policy, evaluation, activity, reload, report | Not assessed in this run |

Fixed in: `c113a9c` (the helper's stderr is now shown in the cell, images come from a hash-pinned mirror, and the Zenodo fallback honours `Retry-After`) and `bfa45cc` (compressed carrier; the `c113a9c` notebook froze Colab's editor on open). Confirmed by the run of `bfa45cc` below.

### Maintainer-supplied Colab execution of revision `bfa45cc` — 2026-09-28 (PASSED, default Run all)

| Field | Value |
|---|---|
| File | `docs/execution-evidence/2026-09-28/DIMER_Philippine_Rice_Pest_Surveillance_Capstone_bfa45cc_default.ipynb`, SHA-256 `fbbb0a2ec8d3b5d00783fa6f81d347f714be0334f59ef2c30a59a30df43c307a` (byte copy of the upload) |
| Source match | All 22 cells, ids, order and `dimer` metadata identical to the notebook at `bfa45cc` (blob `398006540b`); no `# @param` or other diffs |
| Runtime | Colab, `Tesla T4`; isolated environment from the hashed lock (torch `2.11.0+cu130`) |
| Executed cells | All 10 code cells, execution counts 1–10 in order; no errors; no stderr outputs |
| Data preparation | `{'images': 200, 'bytes': 8463531, 'sha256_verified': True, 'source': 'mirror'}` |
| Stage time | 1,107 s total (prepare 0.8, features 238.7, classifier 4.4, detector 317.5, policy 253.9, evaluate 259.3, activity 0.9, reload 31.9); environment bootstrap not timed in the saved outputs |
| Peak GPU memory | 1,828,172,800 bytes allocated (features stage) |
| Policy | Detector threshold 0.9; review margin 0.0052; validation coverage 1.0, selective accuracy 0.929; policy digest `87b4689d…5ccb7d` |
| Reload | Fresh process (pid 4943 → 6111) on two original held-out images: identical labels, counts and referrals within box atol 1e-3 / score atol 1e-5; CSV/metric parity true |
| Bundle | `results.zip` produced; report lists `figures/classifier.png`, `detector.png`, `evaluate.png`, `activity.png`. The zip itself was not returned, so its member list was not inspected. |
| Evidence boundary | Saved outputs were inspected; execution was not independently repeated. |

Held-out test (40 images, 80 image/species pairs, 455 reference boxes):

| System | Count MAE | Bias | Exact-count rate |
|---|---|---|---|
| training_mean | 8.123 | +1.412 | 0.000 |
| zero_count | 5.688 | −5.688 | 0.438 |
| detector_majority | 6.950 | −0.125 | 0.400 |
| detector_bioclip | 2.125 | −0.125 | 0.350 |
| detector_adapted | 2.050 | −0.125 | 0.363 |
| oracle_bioclip (reference boxes) | 0.925 | 0.000 | 0.675 |
| oracle_adapted (reference boxes) | 0.650 | 0.000 | 0.725 |

Error decomposition for `detector_adapted` (all species): 306 correct, 13 wrong-species in each
direction, 136 missed, 126 spurious. Detection errors, not species errors, dominate count error.
No held-out image was counted exactly for both species, so the `success` panel category is
reported absent rather than manufactured.

| Journey | Verdict |
|---|---|
| Preflight and isolated environment | Passed |
| Data preparation (mirror) | Passed |
| Features, classifier, detector, policy | Passed |
| Evaluation, error diagnosis (Section 7 tables and panels) | Passed; tables and four figures present and inspected |
| Threshold activity (Section 8, `activity_paired_counts.csv`) | Passed |
| Fresh-process reload and report | Passed |
| Zenodo fallback, BYOD, repeated Run all | Not assessed in this run |

Observations for maintainer review (not execution failures):
- The selected review margin (0.0052) reaches 100% validation coverage, so no held-out
  detection was referred (`referred` = 0 throughout). The review step is present but inactive
  under this policy. Addressed below without changing the policy.
- The activity's "higher" display threshold is 1.0, which no score reaches: every box is
  dropped and its MAE equals the zero-count baseline. Fixed below.
- The reload log prints Transformers' "newly initialized" warning for the 2-class head. It
  comes from `DetrForObjectDetection.from_pretrained` (`tools/rice_capstone.py:503`), before
  the adapter tensors are loaded (`:539`); reload parity passed.

### Activity fixes after the `bfa45cc` run (2026-09-28)

The maintainer asked for both observations to be fixed. Neither change touches the locked policy,
the canonical predictions or any metric in Section 7:

- **Display thresholds stay inside the validation grid.** `display_thresholds()` clamps the
  lower/higher settings to 0.05–0.95, the bounds of the `i/20` grid the policy is chosen from.
  With the locked 0.9 from this run the activity now shows 0.8 / 0.9 / 0.95 instead of
  0.8 / 0.9 / 1.0.
- **The review rule is kept as written (§7 decision 5), and the zero-referral case is
  explained and illustrated.** When validation accuracy already meets the target with nothing
  referred, the rule accepts everything; Section 6 now prints that this is the rule working as
  specified. The Section 8 activity adds `activity_review_margins.csv`: the locked margin plus
  the validation-curve margins that would accept about 90% and 80% of validation crops, with the
  held-out detections each would refer, split into correct, wrong-species and spurious.
  Display only; the locked margin and counts are unchanged.

User-visible changes: the activity's higher setting changes from 1.0 to 0.95 for this policy,
and a new output file `activity_review_margins.csv` appears (included in `results.zip`).

Verification (CPU only; not clean-runtime evidence): 137 tests passed with the CI-pinned CPU
stack (130 before plus 7 new in `tests/test_rice_activity_fixes.py`, synthetic fixtures only).
The run of `bfa45cc` above does not cover this head; the run of `9f85155` below does.

### Maintainer-supplied Colab execution of revision `9f85155` (main) — 2026-09-28 (PASSED, default Run all)

| Field | Value |
|---|---|
| File | `docs/execution-evidence/2026-09-28/DIMER_Philippine_Rice_Pest_Surveillance_Capstone_9f85155_default.ipynb`, SHA-256 `3f771111504919febf8647abbef023d31352de475d97e4f7947ee8b45066a0a6` (byte copy of the upload) |
| Source match | All 22 cells, ids, order and `dimer` metadata identical to the notebook on `main` at `9f85155` (blob `325f4c9983`); no `# @param` or other diffs |
| Runtime | Colab, `Tesla T4`; isolated environment from the hashed lock |
| Executed cells | All 10 code cells, execution counts 1–10 in order; no errors; no stderr outputs |
| Data preparation | 200 images, 8,463,531 bytes, all SHA-256 verified, `'source': 'mirror'` |
| Stage time | 1,140 s total (prepare 0.7, features 250.6, classifier 4.0, detector 307.2, policy 272.5, evaluate 274.0, activity 0.8, reload 29.9) |
| Peak GPU memory | 1,828,172,800 bytes allocated (same as the `bfa45cc` run) |
| Reload | Fresh process; identical labels, counts and referrals; CSV/metric parity true |
| Evidence boundary | Saved outputs were inspected; execution was not independently repeated. |

Reproducibility against the `bfa45cc` run: every held-out metric in the report is identical, and
the recorded digests of all features, classifier, detector and evaluate outputs match, apart from
`selected_policy.json`, which stores the selection time (`selected_at_unix`), and
`reload_expected.json`, which stores the process ID and that policy's digest. Both runs locked
detector threshold 0.9 and review margin 0.0052.

New in this head, now executed:
- Section 6 printed the zero-referral explanation (validation coverage 1.0, selective accuracy
  0.929).
- Section 8 display thresholds were 0.8 / 0.9 / 0.95. At 0.95 the count MAE is 2.70
  (229 missed, 47 spurious, 10 wrong-species), against 2.05 at the canonical 0.9.
- `activity_review_margins.csv`, at the locked detector threshold (445 retained detections):

| Review margin | Role | Validation coverage / accuracy | Test referred | Correct | Wrong species | Spurious |
|---|---|---|---|---|---|---|
| 0.0052 | canonical | 1.000 / 0.929 | 0 | 0 | 0 | 0 |
| 0.5430 | ~90% coverage | 0.900 / 0.965 | 34 | 14 | 7 | 13 |
| 0.8298 | ~80% coverage | 0.800 / 0.982 | 81 | 40 | 11 | 30 |

A stricter margin would catch 7 of the 13 wrong-species boxes at a cost of 34 referrals, of which
13 are spurious detections that a reviewer would reject and 14 are correct.

| Journey | Verdict |
|---|---|
| Preflight, isolated environment, mirror data preparation | Passed |
| Features, classifier, detector, policy (incl. zero-referral message) | Passed |
| Evaluation and error diagnosis (Section 7) | Passed |
| Threshold and review-margin activity (Section 8) | Passed |
| Fresh-process reload and report | Passed |
| Zenodo fallback, BYOD, repeated Run all | Not assessed in this run |

### Colab CLI execution of PR #6 head `49a7ff8` — 2026-10-12 (PASSED, default path, CLI sequential)

**Scope of this record:** this 2026-10-12 T4 run of `49a7ff8` covers the previous design, before the owner decisions RPS-m5 = C (optional `DISPLAY_THRESHOLD` / `REVIEW_MARGIN` activity controls) and RPS-CX4 = A (per-species training-median baseline with its own paired bootstrap). Those change the notebook blob, add a `training_median` row to `metrics.csv`, a `training_median` column to `counts.csv` and a bootstrap comparison, so a new T4 run of the new head is required; the numbers recorded here remain valid for every output the decisions did not add.

| Field | Value |
|---|---|
| File | `docs/execution-evidence/2026-10-12/DIMER_Philippine_Rice_Pest_Surveillance_Capstone_49a7ff8_colab-cli-t4.ipynb`, SHA-256 `1c7f5672589a91b34fea519d5d8f72f6831aa768cc6c6371cb20fbb3706bad24` (byte copy of the CLI output); `..._49a7ff8_run_summary.json` `c37560160b0a83cb09340d225d9c3ccf638e1dee7ffa70b0024782de5d8e5db3`; `..._49a7ff8_exec.log` `911612458c0cb4ccb198a16e8a7260556e14b063ba1e241fd97e85bbb933c769` |
| Subject | commit `49a7ff8c7db042d1be7e6f0df874068c5f834842` / notebook blob `5ca0cc91f85c7f3e5afa2c2f767e7e7d68d35b76` (`readable_source_revision` `6d4157d`); blob fetched at the 40-char SHA and Git-blob verified before the VM was allocated |
| Source match | All 22 cells, ids and order identical to the blob; no `# @param` or other diffs |
| Runtime | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 VM (session `suite-detr-49a7ff8-7c5e`, released after the run); isolated environment from the hashed lock |
| Executed cells | All 10 code cells in order in one kernel (order from `exec.log` "Executing cell k/10"; the CLI sets no execution counts); no error outputs; exit 0; 1,402.2 s wall (2026-10-12 19:58:36 UTC start) |
| Data preparation | 200 images, 8,463,531 bytes, all SHA-256 verified, `'source': 'mirror'` |
| Stage time | 1,262.5 s total (prepare 0.8, features 346.9, classifier 3.9, detector 316.0, policy 280.2, evaluate 283.1, activity 0.8, reload 30.8) |
| Peak GPU memory | 1,828,172,800 bytes allocated (same as the `9f85155` run) |
| Reload | Fresh process; identical labels, counts and referrals; `images_checked` 2 (first two held-out images, a spot check) |
| Evidence boundary | A Colab CLI execution, **not a browser Run all**: forms not rendered, uploads not exercised. Saved outputs were inspected; execution was not independently repeated. |

Reproducibility against the `9f85155` run (printed output compared line by line after removing run
directories and timings): every held-out metric, count and threshold is identical (445 retained
test detections, 126 unmatched; detector threshold 0.9, review margin 0.00523372; count MAE 2.05
at 0.9), the existing bootstrap interval is unchanged (detector_adapted minus training_mean,
difference -6.073125), and the recorded digests of `metrics.json`, `metrics.csv`,
`detection_metrics.json`, `detections.jsonl`, `crop_predictions.csv`, the error files, the
classifier/detector adapters and all features match. Digests that differ, each explained by this
PR or by run-specific fields: `selected_policy.json` and its `policy_digest` (`selected_at_unix`
is the selection time; every printed policy field is identical), `reload_expected.json` (process ID
and that policy digest), `bootstrap.json` (two added intervals), `activity_review_margins.csv`
(role labels) and `verification.json` (`images_checked`).

New in this head, now executed:
- `bootstrap.json` adds `detector_adapted_minus_zero_count` (difference -3.6375, CI
  [-5.7878, -1.6619]) and `detector_adapted_minus_detector_bioclip` (difference -0.075, CI
  [-0.375, 0.150]), 40 groups, 2,000 replicates, seed 42 each.
- Referral report: validation 0 of 337 retained detections and test 0 of 445 referred at the
  locked review margin 0.00523372; Section 6 states that no validation reference crop is referred
  while detector crops below the margin still would be.
- The illustrative ~90% and ~80% coverage margins (0.5430, 0.8298) are labelled "(stricter than
  locked)"; their counts are unchanged (34 and 81 referred).
- `verification.json` records `images_checked` 2 with its spot-check note.
- The `checked(...)` call after the referral report also echoes its `CompletedProcess(...)` repr
  as the cell's last expression (cosmetic; open).

| Journey | Verdict |
|---|---|
| Preflight, isolated environment, mirror data preparation | Passed |
| Features, classifier, detector, policy (incl. referral report) | Passed |
| Evaluation and error diagnosis (Section 7) | Passed |
| Threshold and review-margin activity (Section 8) | Passed |
| Fresh-process reload and report | Passed |
| BYOD, browser Run all (forms, uploads) | Not assessed (CLI) |
| Zenodo fallback, repeated Run all | Not assessed in this run |

Status stays **Candidate**; maintainer review required.

### Colab CLI execution of PR #6 head `0ee0de3` — 2026-10-14 (PASSED, default path, CLI sequential)

**Scope of this record:** this run covers the owner decisions RPS-m5 = C (optional `DISPLAY_THRESHOLD` / `REVIEW_MARGIN` activity controls, executed here with both off) and RPS-CX4 = A (per-species training-median baseline with its own paired bootstrap). It supersedes the `49a7ff8` record for the current design.

| Field | Value |
|---|---|
| File | `docs/execution-evidence/2026-10-14/DIMER_Philippine_Rice_Pest_Surveillance_Capstone_0ee0de3_colab-cli-t4.ipynb`, SHA-256 `56cf506c90f45cf3e43d708e2e4ad2b53d44549ea04a6bf555e9c74c4fb014f3` (byte copy of the CLI output); `..._0ee0de3_run_summary.json` `e85aa172935946b084441744bce007ccb6fb96cc8011dbdb217245c485e3e40c`; `..._0ee0de3_exec.log` `dfc1b0d0b2009511cdffb9c115da1776f8025b1533150d51bccd293b096d34a3` |
| Subject | commit `0ee0de310d4cc7b7d6d0d0eb786ce289a6ff6d02` / notebook blob `991ab9aa9deab64128196dd8d3e15f6ab590490b` (`readable_source_revision` `b88bad5`); blob fetched at the 40-char SHA and Git-blob verified before the VM was allocated |
| Source match | All 22 cells, ids and order identical to the blob; no `# @param` or other diffs |
| Runtime | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 VM (session `suite-detr-0ee0de3-7c5e`, released after the run); isolated environment from the hashed lock |
| Executed cells | All 10 code cells in order in one kernel (order from `exec.log` "Executing cell k/10"; the CLI sets no execution counts); no error outputs; exit 0; 1,160.6 s wall (2026-10-14 14:01:36 UTC start) |
| Data preparation | 200 images, 8,463,531 bytes, all SHA-256 verified, `'source': 'mirror'` |
| Stage time | 1,057.0 s total (prepare 0.7, features 226.1, classifier 3.7, detector 291.5, policy 252.1, evaluate 254.0, activity 0.8, reload 28.0) |
| Peak GPU memory | 1,828,172,800 bytes allocated (same as the `49a7ff8` and `9f85155` runs) |
| Reload | Fresh process; identical labels, counts and referrals; `images_checked` 2 (first two held-out images, a spot check) |
| Evidence boundary | A Colab CLI execution, **not a browser Run all**: forms not rendered (the Section 8 controls ran at their defaults, both off), uploads not exercised. Saved outputs were inspected; execution was not independently repeated. |

Reproducibility against the `49a7ff8` run (printed output compared line by line after removing run
directories and timings): every detector and classifier metric, count, threshold and margin is
identical (445 retained test detections, 126 unmatched; detector threshold 0.9, review margin
0.00523372; count MAE 2.05 at 0.9; zero-count 5.69; training-mean 8.12; all earlier bootstrap
intervals; referral report 0/337 validation and 0/445 test), and the recorded digests of
`detection_metrics.json`, `detections.jsonl`, `crop_predictions.csv`, `test_crop_metrics.json`,
the error files, `activity_paired_counts.csv`, the review-margin table, the classifier/detector
adapters and all features match. Every difference is explained by `b88bad5`:
- `metrics.csv` / `metrics.json` gain a `training_median` row: MAE 5.4125 (the documented
  offline 5.41), bias -5.1875, exact-count rate 0.6, all-species-exact rate 0.55, total-target
  MAE 10.375; `counts.csv` gains a `training_median` column (1 rice black bug, 0 white
  stemborers per image).
- `bootstrap.json` adds `detector_adapted_minus_training_median`: difference -3.3625 (the
  documented 2.05 − 5.41 = −3.36), 95% CI [-5.525, -1.375], 40 groups, 2,000 replicates, seed 42.
- Section 8 prints `Activity controls (None = off): {'display_threshold': None, 'review_margin': None}`;
  with both controls off no learner rows are added and the activity outputs are unchanged.
- The referral-report cell no longer echoes the `CompletedProcess(...)` repr (closes the open
  cosmetic item of the `49a7ff8` record).
- Run-specific only: `runtime_sha256` / stage identity (new `capstone.py`), `environment.json`,
  `selected_policy.json` (`selected_at_unix`; every printed policy field identical),
  `reload_expected.json` and `verification.json` (process IDs and the policy digest), timings.

| Journey | Verdict |
|---|---|
| Preflight, isolated environment, mirror data preparation | Passed |
| Features, classifier, detector, policy (incl. referral report) | Passed |
| Evaluation, training-median baseline and error diagnosis (Section 7) | Passed |
| Threshold and review-margin activity, controls off (Section 8) | Passed |
| Fresh-process reload and report | Passed |
| Section 8 controls switched on, BYOD, browser Run all (forms, uploads) | Not assessed (CLI) |
| Zenodo fallback, repeated Run all | Not assessed in this run |

Status stays **Candidate**; maintainer review required.

### Colab CLI execution of `76f55be` — 2026-12-11 (PASSED, default path, CLI sequential, transformers 5.20.2)

**Scope of this record:** this run covers the current blob `997190cf`, which moves the isolated environment to transformers 5.20.2 and huggingface-hub 1.32.0. The earlier records, all under 4.57.6, are history for it (REL14).

| Field | Value |
|---|---|
| File | `docs/execution-evidence/2026-12-11-76f55be/DIMER_Philippine_Rice_Pest_Surveillance_Capstone_76f55be_colab-cli-t4.ipynb`, SHA-256 `7c65a0dc33ab5a9955739ea182a1516af1ba556359302f5b79303df0fcc14742` (byte copy of the CLI output); `..._76f55be_run_summary.json` `c795b0cadd6a2f9b85dc83423abd388104e7024d4513b6b0fd63174d0dd01f2c` (byte copy); `..._76f55be_exec.log` captured `1555725b29e32e30a316faea438beb032cd7b098b0ddabd295a513c848dac6dc`, committed `c29a307492f09822dcde1874193a39a0211d2dd785fc7c3213dcbc7be1a3b0af` (2 local-path replacements by `<local-run-dir>`) |
| Subject | commit `76f55be293fb204d92dd77206f9a6c4eb2ef6b4f` (branch `deps/transformers-5.20.2`) / notebook blob `997190cf772b8db0b22ee7e321c57cc036e3ded3` (`readable_source_revision` `a509127`) |
| Source match | All 22 cells, ids and order identical to the blob; no `# @param` or other diffs |
| Runtime | Colab CLI sequential execution (`colab exec -f`; CLI version not recorded in the evidence files), fresh Colab Tesla T4 VM (session `suite-detr-76f55be-7c5e`, released after the run); isolated environment from the hashed lock |
| Executed cells | All 10 code cells in order in one kernel (order from `exec.log` "Executing cell k/10"; the CLI sets no execution counts); no error outputs; exit 0; 1,189.6 s wall (2026-12-11 06:24:16 UTC start) |
| Data preparation | 200 images, 8,463,531 bytes, all SHA-256 verified, `'source': 'mirror'` |
| Stage time | 1,056.0 s total (prepare 0.8, features 220.3, classifier 3.9, detector 298.8, policy 248.3, evaluate 253.1, activity 0.8, reload 30.0) |
| Peak GPU memory | 1,828,172,800 bytes allocated (features stage, same as the `0ee0de3` run) |
| Reload | Fresh process; identical labels, counts and referrals; CSV/metric parity true; `images_checked` 2 (first two held-out images, a spot check) |
| Evidence boundary | A Colab CLI execution, **not a browser Run all**: forms not rendered (the Section 8 controls ran at their defaults, both off), uploads not exercised. Saved outputs were inspected; execution was not independently repeated. |

Comparison with the `0ee0de3` run of 2026-10-14 under transformers 4.57.6 (every printed line at full
length, after removing run directories, timings, memory figures and digests): the only printed metrics that
differ are 7 of the classifier's validation cross-entropies (epochs 2, 4, 7, 12, 16, 17 and 20), by up
to 3e-8, for example 0.16695094108581543 → 0.16695097088813782 at epoch 20. The detector training
losses and validation AP50, the held-out metrics and counts (445 retained test detections), the
detector threshold 0.9, the review margin 0.00523372 and the referral report (0/337 validation, 0/445
test) are equal. The digests were not compared. The 5.20.2 run also prints model load reports, two text-config token-id
warnings while loading, and ``You passed `num_labels=1` which is incompatible to the `id2label` map of
length `91` `` when the detector is re-headed.

| Journey | Verdict |
|---|---|
| Preflight, isolated environment, mirror data preparation | Passed |
| Features, classifier, detector, policy (incl. referral report) | Passed |
| Evaluation, training-median baseline and error diagnosis (Section 7) | Passed |
| Threshold and review-margin activity, controls off (Section 8) | Passed |
| Fresh-process reload and report | Passed |
| Section 8 controls switched on, BYOD, browser Run all (forms, uploads) | Not assessed (CLI) |
| Zenodo fallback, repeated Run all | Not assessed in this run |

Status stays **Candidate**; maintainer review required.

## Verification and next qualification step

The starting repository suite passed 56 tests using CPU PyTorch 2.11.0. New offline tests
exercise metrics, matching, lineage, ZIP/cache refusals, synthetic head fitting, COCO evaluation,
adapter tampering and prediction/CSV/report parity. Synthetic predictions are software fixtures,
never model-performance evidence. No model weights or local GPU execution are used in this build.

Final local verification on 2026-09-27: **102 tests passed** (56 baseline plus 46 new tests),
Ruff passed, both notebook generators passed parity checks, and release-asset validation
passed. The generated notebook passed nbformat validation and all code cells parsed;
its 21 cells contain no stored execution outputs. Materialising its exact embedded files
and running preparation against all 200 real images passed, and the annotation preview
was rendered and inspected. Independently recomputed image/decoded hashes and all 19,900
dHash pairs matched the frozen audit (minimum Hamming distance 5). One uncached source
image also passed the actual HTTP range download and integrity checks.

Run the saved notebook in a fresh Colab T4 runtime with defaults and Run all. Preserve the
executed notebook, selected policy, receipts, `run_summary.json`, `verification.json`, adapters
and `results.zip`. Actual runtime, peak memory, performance and full-model reload parity remain
unverified until that run. Initial 45-minute/20-GiB budgets are targets, not measured guarantees.

Regeneration/check commands:

```text
python tools/build_rice_capstone.py
python tools/build_rice_capstone.py --check
python tools/build_notebook.py --check
python tools/validate_release_assets.py
pytest -q -o addopts= tests
ruff check src tests tools
```

Maintainer refreezing uses `tools/freeze_rice_data.py --audit-dir outputs/rice-data-audit
--output-dir outputs/rice-refreeze --offline`. It requires the measured metadata/index and
candidate image cache; source hashes are checked. Omit `--offline` to retrieve missing
candidate members. Refreezing changes the scientific sample and is not part of learner Run all.
