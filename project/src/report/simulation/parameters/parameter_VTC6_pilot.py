"""Capacity-support pilot prior for VTC6.

Only the four capacity-controlling prior bounds are changed.
All physical model definitions and params_setting() are inherited unchanged
from parameter_VTC6.

Screening candidate: shift = 0.575.
"""

from .parameter_VTC6 import *  # noqa: F401,F403
from . import parameter_VTC6 as _base

params_log = {key: list(value) for key, value in _base.params_log.items()}

params_log["eps_s_n"] = [0.6875, 0.9]
params_log["eps_s_p"] = [0.70475, 0.93]
params_log["theta_n_init"] = [0.6427, 0.8127]
params_log["theta_p_init"] = [0.4528, 0.48986]

PILOT_PRIOR_METADATA = {
    "chemistry": "VTC6",
    "screen_shift": 0.575,
    "purpose": "capacity-support 5k pilot",
    "changed_parameters": [
        "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init"
    ],
}
