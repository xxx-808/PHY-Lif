"""Deterministic participant-independent development split protocols."""

from __future__ import annotations

from typing import Any


def build_rotating_protocol(
    participants: list[str], *, validation_offset: int = 1
) -> dict[str, Any]:
    participants = sorted(set(participants))
    if len(participants) < 3:
        raise ValueError("rotating protocol needs at least three participants")
    if validation_offset % len(participants) == 0:
        raise ValueError("validation participant must differ from calibration participant")

    folds: list[dict[str, Any]] = []
    for index, calibration_participant in enumerate(participants):
        validation_participant = participants[(index + validation_offset) % len(participants)]
        assignments = {
            participant: (
                "calibration"
                if participant == calibration_participant
                else "validation"
                if participant == validation_participant
                else "train"
            )
            for participant in participants
        }
        folds.append(
            {
                "fold_id": f"dev_fold_{index:02d}",
                "calibration_participant": calibration_participant,
                "validation_participant": validation_participant,
                "assignments": assignments,
            }
        )
    return {
        "protocol": "rotating_participant_independent_v1",
        "participants": participants,
        "folds": folds,
        "split_semantics": {
            "train": "model-fitting participants",
            "validation": "participant held out for development validation",
            "calibration": "participant held out for statistical/probabilistic calibration",
        },
        "dataset_calibration_recordings_are_not_split_roles": True,
        "final_test_split": None,
        "final_test_note": "No final-test participants are present in this development copy.",
    }


def validate_protocol(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    participants = set(protocol["participants"])
    for fold in protocol["folds"]:
        assignments = fold["assignments"]
        if set(assignments) != participants:
            errors.append(
                {"code": "split_participant_set_mismatch", "fold_id": fold["fold_id"]}
            )
        counts = {split: list(assignments.values()).count(split) for split in set(assignments.values())}
        if counts.get("validation") != 1 or counts.get("calibration") != 1:
            errors.append(
                {
                    "code": "invalid_rotating_split_counts",
                    "fold_id": fold["fold_id"],
                    "counts": counts,
                }
            )
    return errors

