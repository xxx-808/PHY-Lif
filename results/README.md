# Reference development results

These tables describe seven-participant development cross-validation on the
Reference `(H=9, W=9)` Natural Support. They are aggregate statistics; they do
not provide participant-level data or substitute for an independent test set.
Validation participants were also used for checkpoint selection. Visual
systems differ in backbone capacity, input resolution, pretraining, and compute.

`e1_reference_natural.csv` contains the ten baseline rows from the frozen
`e1-videomae-vitb-video-release-v1/model_comparison.parquet`. Values are copied
at full double precision, without recomputing model predictions. The original
model releases for the six additional visual models contain the same seven
metrics exactly. The corresponding Prior, Time-only, DINOv2 Static, and
V-JEPA Reference Natural rows agree with the independently reconstructed
`t1-2-5-consolidation-crps-audit-v1/publication_reference_task.csv` within
`3.6e-15`; the V-JEPA row agrees with its own T1.2.4-B model summary within
`5.4e-15`. Each row identifies its originating release. The original releases
and per-sample predictions are retained separately on the research server.

E1 columns are CRPS and median MAE in newtons, 80% coverage, center 80%
interval width and interval score in newtons, fully normalized NLL in Newton
units, and probability below zero. Scores are aggregated sample → episode →
seed → validation participant → participant macro average; the deterministic
Prior has one fit per fold. The T1.2.5 consolidation chose this aggregation for
all scores. Historical E1.6 interval summaries have a different aggregation
and should not be silently mixed with these unified numbers.

The earlier T1.2.5 independent audit was **blocked**, with 15/16 gates passing:
43 historical GMM rows exceeded its registered CRPS tolerance. Those rows
belong to an additional GMM model, not the ten Gaussian models tabulated here;
the original gate remains failed and was not relaxed. The project records no
recoverable historical main-repository Git revision for E1 runs.

The E2 comparison table records the nine-frame joint trajectory forecast on the
same physical cutoff population. Energy Score uses the unnormalized Euclidean
norm with 1,024 draws keyed by physical cutoff; Variogram Score uses `p=1`
and normalized inverse-lag weights. E2 retains the original episode, seed,
participant aggregation and full-covariance Gaussian distribution. The
published E2 report records 83 best checkpoints at the epoch limit and
near-singular predicted covariances. These are development results with the
same validation-selection limitation.

No license to redistribute the underlying EgoPressure recordings, individual
predictions, pretrained weights, or checkpoints is implied by these aggregates.
Confirm data and upstream model terms before sharing or regenerating assets.
