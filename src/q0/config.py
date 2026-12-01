"""Paths and constants for the Q0 pipeline.

Switching between OpenMHC-XS and the full release only requires two environment
variables (both optional):

    MHC_VERSION   "xs" (default) or "full"
    MHC_DATA_DIR  dataset root; default ~/.cache/openmhc/data-<version>

Everything else (cache location, results folder) is derived from those.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Channel order is fixed across all OpenMHC stores (checked against the HDF5
# `channel_names` attribute in `extract.py`).
CHANNELS = [
    "hk_iphone:HKQuantityTypeIdentifierStepCount",
    "hk_iphone:HKQuantityTypeIdentifierDistanceWalkingRunning",
    "hk_iphone:HKQuantityTypeIdentifierFlightsClimbed",
    "hk_watch:HKQuantityTypeIdentifierStepCount",
    "hk_watch:HKQuantityTypeIdentifierDistanceWalkingRunning",
    "hk_watch:HKQuantityTypeIdentifierHeartRate",
    "hk_watch:HKQuantityTypeIdentifierActiveEnergyBurned",
    "sleep:asleep",
    "sleep:inbed",
    "workout:HKWorkoutActivityTypeWalking",
    "workout:HKWorkoutActivityTypeCycling",
    "workout:HKWorkoutActivityTypeRunning",
    "workout:HKWorkoutActivityTypeOther",
    "workout:HKWorkoutActivityTypeMixedMetabolicCardioTraining",
    "workout:HKWorkoutActivityTypeTraditionalStrengthTraining",
    "workout:HKWorkoutActivityTypeElliptical",
    "workout:HKWorkoutActivityTypeHighIntensityIntervalTraining",
    "workout:HKWorkoutActivityTypeFunctionalStrengthTraining",
    "workout:HKWorkoutActivityTypeYoga",
]
CH = {name: i for i, name in enumerate(CHANNELS)}
PHONE_CH = [0, 1, 2]
WATCH_CH = [3, 4, 5, 6]
SLEEP_CH = [7, 8]
WORKOUT_CH = list(range(9, 19))

# Paper conventions (Hurwitz et al. 2026)
MIN_STEP_DAYS = 30        # participants need >= 30 days of step data
COMPLIANT_HOURS = 10      # standard compliance filter: >= 10 h wear per day
MIN_GROUP_N = 20          # smallest group reported (AoU dissemination rule)
ALPHA = 0.05


@dataclass(frozen=True)
class Config:
    version: str
    data_dir: Path
    cache_dir: Path
    results_dir: Path

    @property
    def hdf5_dir(self) -> Path:
        return self.data_dir / "hdf5"

    @property
    def labels_dir(self) -> Path:
        return self.data_dir / "labels"

    @property
    def split_file(self) -> Path:
        # XS names the file with a "_xs" suffix; the full release has no suffix.
        splits = self.data_dir / "splits"
        for name in (f"sharable_users_seed42_2026_{self.version}.json", "sharable_users_seed42_2026.json"):
            if (splits / name).exists():
                return splits / name
        raise FileNotFoundError(f"No split file in {splits}")

    @property
    def person_days_file(self) -> Path:
        return self.cache_dir / "person_days.parquet"

    def fig_dir(self) -> Path:
        p = self.results_dir / "figures"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def table_dir(self) -> Path:
        p = self.results_dir / "tables"
        p.mkdir(parents=True, exist_ok=True)
        return p


def get_config() -> Config:
    version = os.environ.get("MHC_VERSION", "xs").lower()
    if version not in {"xs", "full"}:
        raise ValueError(f"MHC_VERSION must be 'xs' or 'full', got {version!r}")
    default_dir = Path.home() / ".cache" / "openmhc" / f"data-{version}"
    data_dir = Path(os.environ.get("MHC_DATA_DIR", default_dir)).expanduser()

    marker = data_dir / "dataset_version.json"
    if not marker.exists():
        raise FileNotFoundError(
            f"No dataset_version.json in {data_dir}. Set MHC_DATA_DIR to an installed "
            "OpenMHC root (see docs/DATA_ACCESS.md)."
        )
    found = json.loads(marker.read_text())["version"]
    if found != version:
        raise ValueError(
            f"MHC_VERSION={version!r} but {marker} says version={found!r}. "
            "Point MHC_DATA_DIR at the matching dataset."
        )

    # Person-level derived data stays outside the repo, next to the dataset.
    cache_dir = Path(
        os.environ.get("MHC_CACHE_DIR", Path.home() / ".cache" / "openmhc" / "derived" / version)
    ).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    results_dir = REPO_ROOT / "results" / "q0" / version
    results_dir.mkdir(parents=True, exist_ok=True)
    return Config(version, data_dir, cache_dir, results_dir)
