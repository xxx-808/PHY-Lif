# Contributing

PhysBelief-Bench welcomes code review and reproducibility improvements. The E1 and E2 results are development cross-validation results; changes to scientific protocols or published results need a new, explicit version and must preserve the frozen evidence.

## Set up

1. Create a Python environment and install the project and its test dependencies, for example `python -m pip install -e '.[dev,vision]'`. VideoMAE and other optional encoders have additional dependencies in `requirements/`; use the validated files for the backbone under review.
2. Run `python -m pytest` from the repository root. Tests that need unavailable private data, model weights, or generated artifacts may require the corresponding authorized local inputs; record their actual status when reporting validation.
3. Follow the README for private dataset paths and obtain official pretrained weights through their authorized sources. Keep data, cache files, checkpoints, predictions, access credentials, and local configuration overrides outside version control.

## Reproduce and review

Use the Stage 0 preparation and E1/E2 commands in the README with an authorized dataset and the required feature caches. Use read-only access to frozen inputs and separate output paths for any new run. Verify sample identities, participant-exclusive splits, the observation cutoff, seeds, metrics, checkpoint selection, and provenance against the relevant protocol. Never overwrite or retroactively alter a frozen release. If inputs or external model licenses are unavailable, state which checks could not be executed.

When adding or reviewing an experiment, document its scientific question, input permissions, model and distribution, configuration, random seeds, evaluation and aggregation definitions, artifact identities, computational environment, and expected tests. Changes to task definitions or scoring need their own protocol version and should not be presented as reproducing existing results.

## Branches and pull requests

Create a feature branch from the current default branch, make focused commits, run applicable tests, and open a pull request describing the change, its scientific effects, validation performed, and remaining limitations. Ask a collaborator to review the staged files and diff before merging. Check for private or large files, tokens, and local paths before committing or pushing. The project owner must select a software license and confirm dataset and model redistribution permissions before public release.
