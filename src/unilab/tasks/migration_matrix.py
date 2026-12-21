"""Production task migration status and closeout ownership.

The matrix is deliberately small and explicit.  It is an audit boundary for
the grouped #1042 migration work; it does not provide a second task runtime or
translate task configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MigrationStatus = Literal["Compatible", "Adapted"]
MigrationTarget = Literal["complete", "mba"]


@dataclass(frozen=True)
class TaskMigrationRecord:
    task_name: str
    family: str
    status: MigrationStatus
    target: MigrationTarget
    rationale: str
    next_step: str


_MBA_TASKS = frozenset(
    {
        "Go2JoystickFlat",
    }
)

_G1_LOCOMOTION_TASKS = frozenset(
    {
        "G1WalkFlat",
    }
)

_MOTION_CORE_TASKS = frozenset(
    {
        "G1MotionTracking",
    }
)

_CYBERDUCK_TASKS = frozenset(
    {
        "CyberDuckStandFlat",
        "CyberDuckDriveFlat",
        "CyberDuckSideStepFlat",
        "CyberDuckStandUpFlat",
        "CyberDuckRollFlat",
    }
)

_SUPERMIMIC_TASKS = frozenset(
    {
        "PiPlusSuperMimic",
    }
)

_UFO_TASKS = frozenset(
    {
        "PiPlusUFO",
    }
)

PRODUCTION_TASK_NAMES = frozenset(
    _MBA_TASKS
    | _G1_LOCOMOTION_TASKS
    | _MOTION_CORE_TASKS
    | _CYBERDUCK_TASKS
    | _SUPERMIMIC_TASKS
    | _UFO_TASKS
)


def migration_record(task_name: str) -> TaskMigrationRecord:
    """Return the closeout status for one registered production task.

    Unknown names fail closed so adding a production registration requires an
    explicit migration decision and cannot silently escape the audit.
    """

    if task_name in _MBA_TASKS:
        return TaskMigrationRecord(
            task_name,
            "manager_based",
            "Compatible",
            "complete",
            "Hydra owner YAML materializes the canonical NumPy Manager-Based runtime.",
            "Keep the manager contract and regression evidence current.",
        )
    if task_name in _G1_LOCOMOTION_TASKS:
        return TaskMigrationRecord(
            task_name,
            "g1_locomotion",
            "Compatible",
            "complete",
            "Hydra owners materialize biped gait, sensor, command, and penalty-curriculum manager terms on the canonical runtime.",
            "Keep the manager contract and regression evidence current.",
        )
    if task_name in _CYBERDUCK_TASKS:
        return TaskMigrationRecord(
            task_name,
            "cyberduck_locomotion",
            "Compatible",
            "complete",
            "Hydra owners materialize the duck's shared observation/action contract on the canonical runtime.",
            "Keep the CyberDuck task family on one dimension contract for policy hot-swapping.",
        )
    if task_name in _MOTION_CORE_TASKS:
        return TaskMigrationRecord(
            task_name,
            "motion_tracking",
            "Compatible",
            "complete",
            "Hydra owner YAML materializes task-owned NumPy motion manager terms on the canonical runtime.",
            "Keep PPO, APPO, and SAC owners aligned with the shared motion manager contract.",
        )
    if task_name in _SUPERMIMIC_TASKS:
        return TaskMigrationRecord(
            task_name,
            "supermimic",
            "Compatible",
            "complete",
            "Hydra owners materialize the pi_plus SuperMimic task and its learner contract on the canonical Manager runtime.",
            "Keep the vendored SuperMimic algorithm and pi_plus motion library aligned.",
        )
    if task_name in _UFO_TASKS:
        return TaskMigrationRecord(
            task_name,
            "ufo",
            "Compatible",
            "complete",
            "Hydra owners materialize the pi_plus UFO (FB-CPR-Aux / TeCH / I-BFM / P-BFM designs) task on the canonical Manager runtime.",
            "Keep the ported UFO algorithm family and pi_plus observation contract aligned.",
        )
    raise KeyError(f"Task '{task_name}' has no #1042 migration-matrix entry")


def migration_records(
    task_names: list[str] | tuple[str, ...] | set[str],
) -> tuple[TaskMigrationRecord, ...]:
    """Return records in deterministic task-name order."""

    return tuple(migration_record(name) for name in sorted(task_names))


__all__ = [
    "MigrationStatus",
    "MigrationTarget",
    "PRODUCTION_TASK_NAMES",
    "TaskMigrationRecord",
    "migration_record",
    "migration_records",
]
