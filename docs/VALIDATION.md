# Release-copy validation

Validation was performed on the separate release candidate. The research
working tree and its datasets, checkpoints, caches and published results were
not replaced or rewritten.

## Test results

- With the authorized original Stage 0 data, frozen features, official source
  trees and pretrained checkpoints exposed through temporary read-only links:
  **288 passed, 38 warnings**. Linux Landlock ABI 4 denied file writes to the
  original tree, both directly and through the links. Required GPU and
  `/dev/null` device I/O was allowed. The temporary links were removed.
- The original project/data/weight metadata inventory had the same fingerprint
  before and after: 22,912 entries. This is a metadata comparison, not a
  full content rehash of every large source asset.
- With no private inputs linked, focused E2 trajectory, probabilistic scoring
  and R(2+1)D checks: **29 passed, 2 skipped**. The two checkpoint-dependent
  checks reported the missing pretrained weight.
- An earlier full-suite run without external research assets gave **200 passed,
  69 failed, 7 errors, 12 skipped**. It is not a passing clean-checkout suite;
  most failures concerned missing private data, official source or weights.
- An editable installation succeeded offline in a Python 3.12 virtual
  environment using existing system-site dependencies. Package import, the
  Stage 0 command help and `pip check` succeeded. A fresh download and install
  of all dependencies in an isolated environment was not performed. The
  requirements files are recorded environment specifications, not a complete
  platform-independent lockfile.

## Scientific checks and limitations

The ten-model E2 feature registry, E1/E2 model and evaluation code, Stage 0
utilities, configs and tests are retained. The E2 report describes the original
196-run frozen release; it was not retrained or rescored as part of cleanup.
The E1 aggregate table was compared with the frozen per-model and independent
consolidation summaries, and the E2 aggregate CSV was copied byte-for-byte
from the published release. Sources and aggregation details are recorded in
[`../results/README.md`](../results/README.md).

The release copy changes two machine-specific weight paths and therefore has a
new source snapshot. The historical E2 source-hash protocol cannot certify this
copy as the exact historical training source. An independently reviewed,
versioned protocol and new provenance are needed for a new formal run; retain
the original source and release to audit historical predictions.

The T1.2.5 broad independent CRPS audit still has one failed registered gate
(15/16 passed), affecting historical GMM scores. This is not recast as a pass.
The original E2 report also records epoch-budget saturation and near-singular
covariances. All published comparisons are seven-participant development
results, without an independent test cohort.

No network installation, publication or external upload was performed. Verify
upstream model licenses and data permissions, and select a project software
license before sharing.
