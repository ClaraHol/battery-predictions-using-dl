# Do similar inferred features imply similar battery lifetimes?

Extract the archive at the repository root. The default inputs are
project/models/report/prediction/benchmark.npz and its companion benchmark.json
from prepare_prediction_data.py. Nothing is simulated or inferred again.
Requires NumPy, pandas, SciPy, scikit-learn, joblib and Matplotlib.

The five representations are mlp_original, mlp_v3, nsf_original, nsf_v3 and
pca14. Voltage PCA uses the existing 14 voltage embedding scores at EFC0 and
their signed changes to EFC50. All five spaces have 28 coordinates or 31 when
operating conditions are included. The separate physical PCA figures are
exploratory projections of the four physical spaces only.

## Run

From batch_jobs on the cluster

    mkdir -p outputs
    bsub < batchNearestNeighbors.sh

For an interactive run from the repository root in the project environment

    python3 project/src/report/nearest_neighbor_analysis.py --workers 4
    python3 project/src/report/plot_nearest_neighbor_analysis.py
    python3 project/src/report/plot_physical_feature_pca.py

The plotters only read previous results. Use --output-dir for the analysis and
--input-dir for both plotters to change the results directory. The analysis
accepts --input-dir for an alternative root containing the four subdirectories.
Run python3 project/src/report/test_nearest_neighbors.py for the small logic tests.

## Start with the plots

Look in project/models/report/nearest_neighbors/figures. All plots are PNG at 300 dpi.

* rank_features.png and rank_combined.png show how the mean absolute difference
  in log10 lifetime changes with neighbour rank. The dashed curve gives the
  expected gap to a uniformly chosen candidate for the same query cells at that
  rank. A smaller gap near rank one suggests local lifetime information. Check
  the changing query counts before interpreting trends at high ranks.
* distance_correlations.png gives the mean per-query Spearman correlation of
  feature distance with the absolute log10 lifetime gap over all eligible
  candidates. The number in parentheses counts defined correlations. Positive
  values indicate that more distant cells tend to differ more in lifetime.
  A near-zero mean can hide opposing chemistry-specific trends or a local effect.
* pca_uniform_* and pca_svr_* show PC1 and PC2 for each of the four physical
  representations by chemistry and measured lifetime. Each panel has its own axes.
  Lifetime colours are common across panels. SVR-weighted PCA is exploratory since
  its weights use labels from the full cohort. The neighbour calculations always
  use the full feature space, independently of these visualizations.

## Cohort and features

The default analysis uses the exact rows and standardized arrays from the
benchmark, retaining its filters for finite features across all seven original
inputs, uncensored lifetime above 70 EFC and finite operating conditions.
Only the five requested representations enter the comparison. The raw100 and
voltage_duration baselines are omitted. The three operating conditions are also
evaluated as a separate shared baseline. PA, PBC and PD stay separate.

Use --data path/to/benchmark.npz to select another prepared benchmark.
The script prints the source recorded for nsf_v3. The supplied preparation
script uses nsf_v3_direct, whereas the previously supplied CSV path uses nsf_v3.
Check settings.json for the actual input paths.

For a separate five-CSV run, supply --input-dir project/models/inference_results
instead of --data. This reads the four earlier CSV paths, including nsf_v3,
plus pca_v1/experimental_inference_pca14_all.csv. Override the latter with
--voltage-pca if needed. The script validates matching metadata, intersects
complete efc0 and efc50 pairs, and applies the same eligibility rules over
these five inputs. Its eligible cohort may differ from the benchmark.
Use --output-dir for a separate results directory. Legacy --metadata is only
for CSVs with matching IDs and externally supplied operating conditions and
lifetimes. If the censor flag is missing, those lifetimes must already exclude
censored observations.

## Distance and validation

* Within chemistry uses every other eligible cell of that chemistry. The
  same-protocol search further restricts candidates to exact matches on
  temperature, charge C-rate and discharge C-rate, with weights still learned
  on the other cells of that chemistry. LOCO uses only other chemistries.
* Each coordinate uses the benchmark's global mean and population standard
  deviation. This includes held-out features. The held-out lifetimes are
  excluded from SVR selection and weighting. The benchmark RBF SVR predicts
  direct EFC with C in {100, 1000}, gamma in {0.1/p, 1/p} and epsilon 10.
  Within chemistry we minimize inner leave-one-cell-out MAPE. For LOCO we
  minimize the unweighted mean of inner held-out chemistry MAPEs.
* Relevance is the increase in inner validation MAPE in percentage points after
  shuffling a coordinate, averaged over 10 repeats. Within a chemistry the
  permutation spans all outer-training cells. Each perturbed cell is evaluated
  by its inner leave-one-out model. For LOCO the permutation stays within each
  inner validation chemistry. Correlated inputs can share or mask relevance.
  Negative importances are clipped to zero and the positives sum to one.
  Folds with fewer than three training cells, insufficient chemistry groups
  or no positive importance have no SVR-weighted ranking. Inspect svr_weights.csv.
* Distance is sqrt(sum_j w_j (z_ij - z_kj)^2), with benchmark-standardized
  coordinates. Equal weights use 1/p.
  Tied ranks use the mean gap across all tied candidates. With identical
  operating conditions the conditions-only ordering is completely tied.
  Queries without candidates drop out. A sole candidate gives the random gap.
* Log gaps use |log10(L_i/L_j)|. Raw gaps use |L_i - L_j| in EFC. Correlations
  require at least three candidates and variation in both distances. Each
  query contributes equally to the mean. Pairs share cells, so the descriptive
  correlations and nearest-neighbour comparisons have no independent-pair
  significance tests. Check results by chemistry before drawing conclusions.

## Tables

* summary.csv and by_chemistry.csv cover every available query per method.
  nn_to_random_log below one means smaller nearest-neighbour gaps on average.
  The denominator can be zero. nn_mae_efc averages absolute EFC gaps.
* matched_summary.csv and matched_rank_curves.csv restrict each feature set and
  search scope to query cells with all five representations and both distances.
  These curves drive the rank plots. Undefined correlations are still omitted.
* queries.csv, rank_curves.csv and pairs.csv.gz retain individual diagnostics,
  rank-specific baselines and directed pairs with inclusive tie ranks. Join IDs
  to cells.csv for metadata. The _z columns are standardized.
  features.csv stores the standardized physical inputs for the PCA figures.
* settings.json, svr_weights.csv and pca_weights.csv identify run settings and
  feature relevance. PCA score and loading tables include the first two scores
  and component coefficients, loadings and explained variance ratios for all PCs.
