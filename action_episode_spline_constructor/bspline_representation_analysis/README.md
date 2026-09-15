# B-Spline Physical Point Representation Analysis

This analysis validates the proposed target representation:

```text
17 x 65 sorted physical local-delta spline points
+ 10 knot-width logits
```

It starts from existing local delta action spline targets:

```text
episodes/<episode_uid>/arrays/local_delta_action_cubic_knotspans10.npz
episodes/<episode_uid>/arrays/local_delta_action_cubic_knotspans10_index.parquet
```

For each local spline sample it:

1. Extracts the clamped cubic knot vector and 13 x 65 control points.
2. Builds 13 Greville phase locations.
3. Adds midpoint locations for knot spans 1, 4, 7, and 10.
4. Stable-sorts the 17 phase locations by increasing local phase.
5. Samples the GT spline at those 17 locations.
6. Builds the B-spline basis matrix `B`.
7. Verifies `B @ C_GT == P_GT`.
8. Recovers `C_recon = lstsq(B, P_GT)`.
9. Measures control-point and dense-curve reconstruction error.
10. Logs SVD rank, sigma min/max, condition number, spacing, and sorted point identity.

## Quick Test

```powershell
cd D:\Robot-Origami-Challenge\dataset-processing\reached_state_episode_spline_constructor\action_episode_spline_constructor\bspline_representation_analysis

python .\analyze_bspline_physical_point_representation.py `
  --config .\config_bspline_physical_point_representation.yaml `
  --max-episodes 2 `
  --num-workers 1 `
  --overwrite
```

## Full Run

```powershell
cd D:\Robot-Origami-Challenge\dataset-processing\reached_state_episode_spline_constructor\action_episode_spline_constructor\bspline_representation_analysis

python .\analyze_bspline_physical_point_representation.py `
  --config .\config_bspline_physical_point_representation.yaml `
  --overwrite
```

## Main Outputs

The default output directory is:

```text
D:\Robot-Origami-Challenge\dataset-processing\reached_state_episode_spline_constructor\action_episode_spline_constructor\bspline_representation_analysis\outputs
```

Files:

```text
per_sample_bspline_representation_metrics.parquet
per_episode_bspline_representation_metrics.csv
bspline_representation_metric_distribution.csv
sorted_point_identity_distribution.csv
noise_amplification_distribution.csv
resolved_config.yaml
summary.json
```

Per-episode sample metric shards are also kept in:

```text
outputs\per_episode_sample_metrics\
```

## Success Criteria

The exact GT round trip should show:

```text
rank_deficient_count == 0
forward_max_abs near numerical precision
cp_max_abs near numerical precision
dense_curve_max_abs_dim near numerical precision
condition_number tail not pathological
sigma_min lower tail not close to zero
```

Enable `noise_analysis.enabled: true` in the config only after the exact reconstruction check passes.
