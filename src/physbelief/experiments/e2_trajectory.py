"""Execute the single authorized V-JEPA E2 integration run."""

import argparse
import json
from pathlib import Path

import torch

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e2_trajectory import E2TrajectoryTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["integration"])
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/experiments/e2_trajectory.yaml")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    protocol = load_experiment_protocol(root / args.config)
    if protocol.status != "e2_trajectory_integration_v1" or protocol.run["formal_training_allowed"]:
        raise ValueError("runner requires the independent integration-only E2 protocol")
    cache_audit = json.loads((root / protocol.run["artifact_root"] / "engineering/e1_cache_reuse_audit.json").read_text())
    if cache_audit["status"] != "pass":
        raise RuntimeError("E1 frozen cache audit has not passed")
    torch.set_num_threads(4)
    result = E2TrajectoryTrainer(root, protocol, device=args.device).fit(
        protocol.run["integration_model"], protocol.run["integration_fold"], protocol.run["integration_seed"])
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
