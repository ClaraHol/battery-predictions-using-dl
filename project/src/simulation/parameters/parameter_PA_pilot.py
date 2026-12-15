"""Capacity-support pilot prior for PA.

Only the four capacity-controlling prior bounds are changed.
All physical model definitions and params_setting() are inherited unchanged
from parameter_PA.

Screening candidate: shift = 0.65.
"""

from .parameter_PA import *  # noqa: F401,F403
from . import parameter_PA as _base

params_log = {key: list(value) for key, value in _base.params_log.items()}

params_log["eps_s_n"] = [0.725, 0.9]
params_log["eps_s_p"] = [0.725, 0.9]
params_log["theta_n_init"] = [0.804, 0.944]
params_log["theta_p_init"] = [0.1878, 0.24632]

PILOT_PRIOR_METADATA = {
    "chemistry": "PA",
    "screen_shift": 0.65,
    "purpose": "capacity-support 5k pilot",
    "changed_parameters": [
        "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init"
    ],
}
