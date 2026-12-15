# Small-model validation report

This report compares recovery on synthetic simulations used for training with recovery on the held-out validation split.
Parameter errors are expressed as fractions of the active parameter-prior range.
A large validation-minus-training MAE gap suggests overfitting/generalization loss; similarly poor train and validation performance suggests underfitting, optimization limits, or weak parameter identifiability.

## Run status

| Chemistry | Dataset | MLP | NSF |
|---|---|---:|---:|
| 25R | `capacity_stratified_25R_simulated_dsp_tail_n14p0.pt` | ok | ok |
| HG2 | `capacity_stratified_HG2_simulated.pt` | ok | ok |
| M1A | `capacity_stratified_M1A_simulated.pt` | ok | ok |
| MJ1 | `capacity_stratified_MJ1_simulated_initial_voltage.pt` | ok | ok |
| PA | `capacity_stratified_PA_simulated.pt` | ok | ok |
| PBC | `capacity_stratified_PBC_simulated.pt` | ok | ok |
| PD | `capacity_stratified_PD_simulated.pt` | ok | ok |
| VTC5A | `capacity_stratified_VTC5A_simulated.pt` | ok | ok |
| VTC6 | `capacity_stratified_VTC6_simulated.pt` | ok | ok |

## Train vs validation model-level summary

### 25R

- MLP: mean normalized MAE train/validation = **0.1767 / 0.1798**, gap = **+0.0030**; mean R² train/validation = **0.357 / 0.318**.
- NSF: mean posterior-median normalized MAE train/validation = **0.1910 / 0.1854**, gap = **-0.0056**; 90% coverage train/validation = **0.874 / 0.882**.

### HG2

- MLP: mean normalized MAE train/validation = **0.1989 / 0.2022**, gap = **+0.0033**; mean R² train/validation = **0.277 / 0.229**.
- NSF: mean posterior-median normalized MAE train/validation = **0.2071 / 0.2137**, gap = **+0.0067**; 90% coverage train/validation = **0.883 / 0.886**.

### M1A

- MLP: mean normalized MAE train/validation = **0.2154 / 0.2197**, gap = **+0.0044**; mean R² train/validation = **0.195 / 0.155**.
- NSF: mean posterior-median normalized MAE train/validation = **0.2269 / 0.2322**, gap = **+0.0053**; 90% coverage train/validation = **0.890 / 0.861**.

### MJ1

- MLP: mean normalized MAE train/validation = **0.1903 / 0.1977**, gap = **+0.0075**; mean R² train/validation = **0.280 / 0.212**.
- NSF: mean posterior-median normalized MAE train/validation = **0.2011 / 0.1997**, gap = **-0.0014**; 90% coverage train/validation = **0.873 / 0.878**.

### PA

- MLP: mean normalized MAE train/validation = **0.1931 / 0.1968**, gap = **+0.0037**; mean R² train/validation = **0.287 / 0.242**.
- NSF: mean posterior-median normalized MAE train/validation = **0.2016 / 0.1937**, gap = **-0.0079**; 90% coverage train/validation = **0.873 / 0.890**.

### PBC

- MLP: mean normalized MAE train/validation = **0.1943 / 0.1930**, gap = **-0.0012**; mean R² train/validation = **0.305 / 0.274**.
- NSF: mean posterior-median normalized MAE train/validation = **0.1979 / 0.2018**, gap = **+0.0039**; 90% coverage train/validation = **0.876 / 0.882**.

### PD

- MLP: mean normalized MAE train/validation = **0.1993 / 0.2097**, gap = **+0.0104**; mean R² train/validation = **0.278 / 0.218**.
- NSF: mean posterior-median normalized MAE train/validation = **0.2160 / 0.2216**, gap = **+0.0056**; 90% coverage train/validation = **0.874 / 0.870**.

### VTC5A

- MLP: mean normalized MAE train/validation = **0.2026 / 0.2103**, gap = **+0.0077**; mean R² train/validation = **0.233 / 0.160**.
- NSF: mean posterior-median normalized MAE train/validation = **0.2012 / 0.2068**, gap = **+0.0057**; 90% coverage train/validation = **0.888 / 0.888**.

### VTC6

- MLP: mean normalized MAE train/validation = **0.1890 / 0.1973**, gap = **+0.0083**; mean R² train/validation = **0.301 / 0.242**.
- NSF: mean posterior-median normalized MAE train/validation = **0.2021 / 0.2036**, gap = **+0.0015**; 90% coverage train/validation = **0.859 / 0.886**.

## Cross-chemistry parameter summary

| Model | Split | Parameter | Mean normalized MAE | Median normalized MAE |
|---|---|---|---:|---:|
| MLP | train | D_e | 0.2279 | 0.2336 |
| MLP | train | D_s_n [m2/s] | 0.1989 | 0.1958 |
| MLP | train | D_s_p [m2/s] | 0.2012 | 0.1858 |
| MLP | train | R_f [ohm*m^2] | 0.2461 | 0.2460 |
| MLP | train | eps_s_n | 0.1677 | 0.1600 |
| MLP | train | eps_s_p | 0.1432 | 0.1250 |
| MLP | train | k_n [(A/m2)(mol/m3)^(-1.5)] | 0.1925 | 0.1917 |
| MLP | train | k_p [(A/m2)(mol/m3)^(-1.5)] | 0.2196 | 0.2217 |
| MLP | train | sigma_e [S/m] | 0.2429 | 0.2446 |
| MLP | train | theta_n_init | 0.1718 | 0.1767 |
| MLP | train | theta_p_init | 0.1386 | 0.1320 |
| MLP | validation | D_e | 0.2307 | 0.2304 |
| MLP | validation | D_s_n [m2/s] | 0.2052 | 0.2107 |
| MLP | validation | D_s_p [m2/s] | 0.2105 | 0.2053 |
| MLP | validation | R_f [ohm*m^2] | 0.2505 | 0.2478 |
| MLP | validation | eps_s_n | 0.1715 | 0.1567 |
| MLP | validation | eps_s_p | 0.1494 | 0.1256 |
| MLP | validation | k_n [(A/m2)(mol/m3)^(-1.5)] | 0.1944 | 0.1962 |
| MLP | validation | k_p [(A/m2)(mol/m3)^(-1.5)] | 0.2241 | 0.2255 |
| MLP | validation | sigma_e [S/m] | 0.2512 | 0.2521 |
| MLP | validation | theta_n_init | 0.1823 | 0.1769 |
| MLP | validation | theta_p_init | 0.1382 | 0.1288 |
| NSF_posterior_median | train | D_e | 0.2553 | 0.2569 |
| NSF_posterior_median | train | D_s_n [m2/s] | 0.2044 | 0.2015 |
| NSF_posterior_median | train | D_s_p [m2/s] | 0.2132 | 0.2093 |
| NSF_posterior_median | train | R_f [ohm*m^2] | 0.2427 | 0.2489 |
| NSF_posterior_median | train | eps_s_n | 0.1770 | 0.1776 |
| NSF_posterior_median | train | eps_s_p | 0.1581 | 0.1384 |
| NSF_posterior_median | train | k_n [(A/m2)(mol/m3)^(-1.5)] | 0.1972 | 0.2009 |
| NSF_posterior_median | train | k_p [(A/m2)(mol/m3)^(-1.5)] | 0.2260 | 0.2270 |
| NSF_posterior_median | train | sigma_e [S/m] | 0.2355 | 0.2285 |
| NSF_posterior_median | train | theta_n_init | 0.1862 | 0.1791 |
| NSF_posterior_median | train | theta_p_init | 0.1595 | 0.1632 |
| NSF_posterior_median | validation | D_e | 0.2393 | 0.2382 |
| NSF_posterior_median | validation | D_s_n [m2/s] | 0.2150 | 0.2246 |
| NSF_posterior_median | validation | D_s_p [m2/s] | 0.2114 | 0.2024 |
| NSF_posterior_median | validation | R_f [ohm*m^2] | 0.2462 | 0.2508 |
| NSF_posterior_median | validation | eps_s_n | 0.1783 | 0.1881 |
| NSF_posterior_median | validation | eps_s_p | 0.1664 | 0.1600 |
| NSF_posterior_median | validation | k_n [(A/m2)(mol/m3)^(-1.5)] | 0.1943 | 0.1999 |
| NSF_posterior_median | validation | k_p [(A/m2)(mol/m3)^(-1.5)] | 0.2256 | 0.2193 |
| NSF_posterior_median | validation | sigma_e [S/m] | 0.2578 | 0.2578 |
| NSF_posterior_median | validation | theta_n_init | 0.1828 | 0.1749 |
| NSF_posterior_median | validation | theta_p_init | 0.1546 | 0.1523 |

## Files

- `combined_model_summary.csv`: one row per successfully evaluated chemistry/model with train-vs-validation gaps.
- `combined_parameter_metrics.csv`: all per-parameter metrics for both train and validation splits.
- `<CHEM>/mlp_generalization_gap.csv`: per-parameter MLP train/validation gaps.
- `<CHEM>/nsf_generalization_gap.csv`: per-parameter NSF train/validation gaps, including coverage/width changes.
- `<CHEM>/`: detailed train/validation plots and tables.
