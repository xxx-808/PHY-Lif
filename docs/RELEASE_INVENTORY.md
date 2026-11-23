# Cleanup inventory

This release candidate was created as a separate copy. The research server's
working tree and experimental artifacts remain the source of the recorded
results. `original_file_inventory.csv` classifies individual original source,
configuration, documentation, test, script, requirement and generated files;
it does not enumerate private participant files. Its `retained_modified`
status compares bytes and does not imply scientific semantics changed.

| Classification | Treatment |
|---|---|
| CORE | Retain Stage 0 frame/pressure alignment and load conversion; forecast samples and participant splits; all ten baseline encoders, cache readers, heads and runners; E1/E2 scores, aggregation, provenance and independent audit. |
| SUPPORTING | Retain corresponding configurations, tests, historical numerical checks, selected reports, dependency records and non-sensitive aggregate tables. |
| NON-CORE | Omit older exploratory reports and the historical CI workflow from the release copy; preserve them in the original. |
| GENERATED/PRIVATE | Exclude raw and derived EgoPressure records, frame and label tables, splits containing participant identities, caches, source checkpoints, individual predictions, logs, build products, Python caches and local credentials. |
| UNCERTAIN | Retain historical GMM, adaptation, DINOv3 and T1 code/configs/tests where their dependency closure or audit importance needs further review; they are not registered as the ten core baselines. |

Keeping a module here is not a claim that it is a current benchmark baseline.
Removing files by their `t1` prefix would be unsafe: the E2 independent audit
imports artifact verification from `t1_nonvisual`, and the V-JEPA E1 runner,
cache and E2 budget use `t1_2_4b` components. The independent T1.2.5 CRPS
audit and its registered tolerances are retained as scientific evidence;
its GMM row-level gate remains **failed**. The project is intentionally
conservative about historical module removal until maintainers verify all
CLI, dynamic import and runtime configuration paths.

Original Python implementation and formal experiment YAMLs are retained unchanged.
Selected historical reports omit participant identifiers and single-participant
metrics in this copy; the originals remain intact. Two feature YAML files replace a server-specific absolute weight path with a project-local
`artifacts/external/weights/` path; their checkpoint variants and checksums do
not change. The R(2+1)D test resolves the configured path and reports missing
weights as skipped. Historical command documentation has its local interpreter path removed. Original release content hashes and the E2 source snapshot hash
are in `results/source_provenance.json`; neither the new Git history nor this
copy is represented as the historical training revision.

Private artifacts stay outside the release. Stage 0 generation, feature cache
creation and each baseline's commands are documented in `WORKFLOW.md` and the
corresponding protocol reports. Reproduction requires authorized source data,
upstream source revisions and weights, frozen configurations, manifests and
where appropriate the actual historical predictions/checkpoints. Official
model weights are not necessarily licensed for redistribution. Project
software licensing and publication permissions remain owner decisions.

The local-only first pass without the private assets yielded 200 passed,
69 failed, 7 errors and 12 skipped; most failures were missing files and
official source checkouts. This is not a passing full-suite claim. See
`VALIDATION.md` for final test results with strictly read-only original inputs
and for checks that could not be run.
