"""Build or verify the frozen E1 development prediction release."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from physbelief.evaluation.e1_release import build_e1_development_release
from physbelief.evaluation.prediction_index import FrozenPredictionIndex, sha256_file
from physbelief.experiments.protocols import load_experiment_protocol


def _verify(project_root: Path, artifact_root: Path) -> dict[str, object]:
    manifest = json.loads(
        (artifact_root / "release_manifest.json").read_text(encoding="utf-8")
    )
    file_failures = []
    release_file_count = 0
    with (artifact_root / manifest["release_file_hashes"]).open(
        encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            release_file_count += 1
            path = project_root / row["path"]
            if path.stat().st_size != int(row["bytes"]):
                file_failures.append(f"size:{row['path']}")
            elif sha256_file(path) != row["sha256"]:
                file_failures.append(f"sha256:{row['path']}")
    index = FrozenPredictionIndex.load(
        project_root, artifact_root / manifest["prediction_index"]
    )
    prediction_failures = []
    for row in index.table.to_pylist():
        path = project_root / row["path"]
        if path.stat().st_size != int(row["bytes"]):
            prediction_failures.append(f"size:{row['path']}")
        elif sha256_file(path) != row["sha256"]:
            prediction_failures.append(f"sha256:{row['path']}")
    failures = file_failures + prediction_failures
    return {
        "status": "passed" if not failures else "failed",
        "release_id": manifest["release_id"],
        "release_file_count": release_file_count,
        "prediction_file_count": index.table.num_rows,
        "failure_count": len(failures),
        "failure_codes": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--config", default="configs/experiments/e1_6.yaml")
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    protocol = load_experiment_protocol(project_root / args.config)
    if args.command == "build":
        result = build_e1_development_release(project_root, protocol)
    else:
        result = _verify(project_root, project_root / protocol.run["artifact_root"])
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("status") == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
