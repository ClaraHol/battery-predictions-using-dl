from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class HyperParameters:
    alpha_f_sbi: float
    C_f_ope: float
    epsilon_f_ope: float
    l1_ratio: float


@dataclass(frozen=True)
class OracleConfig:
    """Configuration for the adapted Oracle.

    Defaults intentionally track the released case-1 implementation where
    practical.  The two explicitly selectable deviations are normalization
    leakage and censor handling.
    """

    feature_count: int = 28
    min_training_cluster_size: int = 7
    cv_folds: int = 5
    cv_seed: int = 0
    life_min_efc: float = 70.0
    max_discharge_c_rate: float = 10.0
    condition_rate_step: float = 0.5
    condition_temperature_step_c: float = 5.0
    training_temperature_overlap: bool = True
    normalization_mode: str = "paper"  # paper = train+validation/test; train_only = leakage-free
    drop_censored: bool = True

    # The released source defines a 240-point GridSampler search space but
    # stops after 192 trials.  We expose both exact released-trial behavior and
    # a complete-grid option.
    released_n_trials: int = 192
    alpha_grid: Tuple[float, ...] = (0.8, 0.9, 1.0, 1.1)
    C_grid: Tuple[float, ...] = (0.9, 1.0, 1.1, 1.2, 1.3, 1.4)
    epsilon_grid: Tuple[float, ...] = (0.1, 0.2)
    l1_ratio_grid: Tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8)

    def validate(self) -> None:
        if self.normalization_mode not in {"paper", "train_only"}:
            raise ValueError(
                "normalization_mode must be 'paper' or 'train_only'"
            )
        if self.feature_count != 28:
            raise ValueError("This Oracle implementation expects 28 features")
        if self.min_training_cluster_size < 2:
            raise ValueError("min_training_cluster_size must be at least 2")
