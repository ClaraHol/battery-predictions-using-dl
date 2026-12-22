"""Capacity-support pilot prior for VTC5A.

Only the four capacity-controlling prior bounds are changed.
All physical model definitions and params_setting() are inherited unchanged
from parameter_VTC5A.

Screening candidate: shift = 0.60.
"""

from .parameter_VTC5A import *  # noqa: F401,F403
from . import parameter_VTC5A as _base

params_log = {key: list(value) for key, value in _base.params_log.items()}

params_log["eps_s_n"] = [0.7, 0.9]
params_log["eps_s_p"] = [0.7, 0.9]
params_log["theta_n_init"] = [0.7368, 0.8968]
params_log["theta_p_init"] = [0.4021, 0.43966]

PILOT_PRIOR_METADATA = {
    "chemistry": "VTC5A",
    "screen_shift": 0.60,
    "purpose": "capacity-support 5k pilot",
    "changed_parameters": [
        "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init"
    ],
}
