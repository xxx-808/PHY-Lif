"""Frozen E2 matrix execution; integration and diagnostic Runs are never substituted."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import capture_source_provenance, sha256_file
from physbelief.training.e1_visual import _write_json
from physbelief.training.e2_trajectory import E2TrajectoryTrainer
from physbelief.training.trajectory_data import registry

CONFIG = "configs/experiments/e2_formal.yaml"
PROTOCOL_RELEASE = "artifacts/E2/e2-reference-trajectory-protocol-v1"


def matrix(models):
    return [(model, f"dev_fold_{fold:02d}", seed) for model in models
            for fold in range(7) for seed in ([0] if model == "prior" else [0, 1, 2])]


def verify_protocol(root):
    protocol = load_experiment_protocol(root / CONFIG)
    frozen = json.loads((root / PROTOCOL_RELEASE / "release_manifest.json").read_text())
    for item in frozen["files"]:
        if sha256_file(root / item["path"]) != item["sha256"]:
            raise RuntimeError(f"frozen protocol file changed: {item['path']}")
    if (not protocol.run["formal_training_allowed"] or protocol.status != "e2_reference_trajectory_protocol_v1_frozen"
            or capture_source_provenance(root)["snapshot_hash"] != frozen["source_snapshot_hash"]):
        raise RuntimeError("formal E2 protocol/source snapshot mismatch")
    return protocol


def _failure_stamp():
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-pid{os.getpid()}"


def quarantine_incomplete_run(root, protocol, directory, name, fold, seed, *, stamp=None):
    """Move a Run directory without run.json out of models/ and return its new path.

    run.json is written last, so its absence marks an interrupted or failed Run.
    The partial artifacts are retained (never deleted) under failed_runs/, which
    build() does not scan, so a rerun can start from a clean Run directory.
    Assumes one worker per model (as run_all launches), so no other process is
    writing this Run directory.
    """
    directory = Path(directory)
    if not directory.exists() or (directory / "run.json").exists():
        return None
    stamp = stamp or _failure_stamp()
    target = (root / protocol.run["artifact_root"] / "failed_runs" / name / fold
              / f"seed_{seed}-{stamp}")
    target.parent.mkdir(parents=True, exist_ok=True)
    directory.rename(target)
    return target


def worker(root, model, device):
    protocol = verify_protocol(root)
    torch.set_num_threads(2)
    trainer = E2TrajectoryTrainer(root, protocol, device=device)
    from physbelief.evaluation.t1_nonvisual import _verify_run_artifacts
    failures = []
    for name, fold, seed in matrix([model]):
        directory = root / protocol.run["artifact_root"] / "models" / name / fold / f"seed_{seed}"
        try:
            if (directory / "run.json").exists():
                errors = _verify_run_artifacts(root, directory)
                result = json.loads((directory / "result.json").read_text())
                run = json.loads((directory / "run.json").read_text())
                if errors or result["integration_only"] or run["reproducibility"]["configuration"]["canonical_hash"] != protocol.config_hash:
                    raise RuntimeError("existing formal Run is not intact/matched")
            else:
                moved = quarantine_incomplete_run(root, protocol, directory, name, fold, seed)
                if moved is not None:
                    print(json.dumps({"quarantined_incomplete_run": str(moved)}), flush=True)
                result = trainer.fit(name, fold, seed, integration=False)
            print(json.dumps({"completed": [name, fold, seed], "best_epoch": result["best_epoch"]}), flush=True)
        except Exception as error:  # noqa: BLE001 -- retain and report every failed Run.
            stamp = _failure_stamp()
            failure_traceback = traceback.format_exc()
            try:
                moved, quarantine_error = quarantine_incomplete_run(
                    root, protocol, directory, name, fold, seed, stamp=stamp), None
            except OSError as move_error:
                moved, quarantine_error = None, repr(move_error)
            failure = {"model": name, "fold": fold, "seed": seed, "error": str(error),
                       "traceback": failure_traceback, "directory": str(directory),
                       "retained_partial_artifacts": None if moved is None else str(moved),
                       "quarantine_error": quarantine_error}
            failures.append(failure)
            # Never write into models/: a failure record there would block every rerun.
            _write_json(root / protocol.run["artifact_root"] / "failures" / name / fold
                        / f"seed_{seed}-{stamp}.json", failure)
            print(json.dumps({"failed": failure}), flush=True)
    _write_json(root / protocol.run["artifact_root"] / f"worker_{model}.json",
                {"model": model, "expected": len(matrix([model])), "failures": failures})
    if failures:
        raise RuntimeError(f"{model}: {len(failures)} official Runs failed; artifacts retained")


def run_all(root, devices):
    protocol = verify_protocol(root)
    models = list(registry(root, protocol)) + ["time_only", "prior"]
    assert len(matrix(models)) == 196
    output = root / protocol.run["artifact_root"]
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    waiting, running, completed = models.copy(), {}, []
    started = time.time()
    while waiting or running:
        for device in devices:
            if device not in running and waiting:
                model = waiting.pop(0)
                handle = (logs / f"{model}.log").open("a")
                env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                       "MKL_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"}
                process = subprocess.Popen([sys.executable, "-m", "physbelief.experiments.e2_benchmark",
                    "worker", "--model", model, "--device", device], cwd=root, env=env,
                    stdout=handle, stderr=subprocess.STDOUT)
                running[device] = (model, process, handle)
                print(json.dumps({"started_model": model, "device": device, "pid": process.pid}), flush=True)
        for device, (model, process, handle) in list(running.items()):
            code = process.poll()
            if code is not None:
                handle.close()
                completed.append({"model": model, "exit_code": code})
                del running[device]
                print(json.dumps({"finished_model": model, "exit_code": code}), flush=True)
        _write_json(output / "execution_status.json", {"expected_runs": 196, "started_utc_epoch": started,
            "completed_workers": completed, "running_models": [x[0] for x in running.values()],
            "waiting_models": waiting})
        if waiting or running:
            time.sleep(2)
    if any(x["exit_code"] for x in completed):
        raise RuntimeError("matrix has failed Runs; consult worker/failure records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run-all", "worker", "verify-protocol"))
    parser.add_argument("--model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", default=[f"cuda:{i}" for i in range(8)])
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "run-all":
        run_all(root, args.devices)
    elif args.command == "worker":
        worker(root, args.model, args.device)
    else:
        print(verify_protocol(root).config_hash)


if __name__ == "__main__":
    main()
