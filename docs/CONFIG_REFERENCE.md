# Configuration reference

Current local values, read without modifying the files. Copy a config for each experiment. Replace machine-specific dataset, checkpoint, model-cache and output paths. Remove smoke-test limits only after validating a small sample. The current defaults are not necessarily those of the blog or scored policy.

Inputs are selected through paths, selection, data/dataset and modality fields. Outputs are selected through output_dir/output_root, manifest_root, shard_root and filename fields. Preserve split and normalization provenance. Horizon, stride, image size, label vocabulary and feature dimensions must match across producers and consumers.

## action_episode_spline_constructor/bspline_representation_analysis/config_bspline_physical_point_representation.yaml

[Configuration](../action_episode_spline_constructor/bspline_representation_analysis/config_bspline_physical_point_representation.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "D:/Robot-Origami-Challenge/Competition_Paper_Reprocessed_Dataset" |
| episodes_subdir | "episodes" |
| arrays_subdir | "arrays" |
| num_workers | 8 |
| max_episodes | null |
| progress_update_every_samples | 128 |
| input.local_target_npz_name | "local_delta_action_cubic_knotspans10.npz" |
| input.local_target_index_name | "local_delta_action_cubic_knotspans10_index.parquet" |
| representation.degree | 3 |
| representation.expected_control_points | 13 |
| representation.expected_knot_spans | 10 |
| representation.midpoint_spans_1based | [1, 4, 7, 10] |
| representation.sort_phase_points | true |
| representation.duplicate_tolerance | 1e-10 |
| representation.rank_tolerance | 1e-10 |
| representation.dense_sample_count | 120 |
| summary.percentiles | [0, 1, 2, 5, 10, 15, 25, 50, 75, 85, 90, 95, 97, 98, 99, 99.9, 99.99, 100] |
| summary.condition_number_percentiles | [50, 75, 90, 95, 97, 98, 99, 99.9, 99.99, 100] |
| summary.sigma_min_percentiles | [0, 0.01, 0.1, 1, 5, 10, 50] |
| noise_analysis.enabled | true |
| noise_analysis.std_values | [0.01, 0.0005, 0.001, 0.005] |
| noise_analysis.samples_per_level | 1 |
| noise_analysis.seed | 1234 |
| output.output_dir | "D:/Robot-Origami-Challenge/dataset-processing/reached_state_episode_spline_constructor/action_episode_spline_constructor/bspline_representation_analysis/outputs" |
| output.overwrite | true |

## action_episode_spline_constructor/bspline_representation_analysis/config_create_bspline_point_action_targets.yaml

[Configuration](../action_episode_spline_constructor/bspline_representation_analysis/config_create_bspline_point_action_targets.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "D:/Robot-Origami-Challenge/Competition_Paper_Reprocessed_Dataset" |
| episodes_subdir | "episodes" |
| arrays_subdir | "arrays" |
| num_workers | 1 |
| max_episodes | null |
| progress_update_every_samples | 128 |
| input.local_target_npz_name | "local_delta_action_cubic_knotspans10.npz" |
| input.local_target_index_name | "local_delta_action_cubic_knotspans10_index.parquet" |
| representation.degree | 3 |
| representation.expected_control_points | 13 |
| representation.expected_knot_spans | 10 |
| representation.action_dim | 65 |
| representation.midpoint_spans_1based | [1, 4, 7, 10] |
| representation.sort_phase_points | true |
| representation.width_logit_eps | 1e-08 |
| representation.duplicate_tolerance | 1e-10 |
| representation.rank_tolerance | 1e-10 |
| output.target_npz_name | "local_delta_action_bspline_points_knotspans10.npz" |
| output.target_index_name | "local_delta_action_bspline_points_knotspans10_index.parquet" |
| output.use_compressed_npz | false |
| output.overwrite | false |
| output.skip_existing | true |

## action_episode_spline_constructor/config_action_control_point_frame_distribution.yaml

[Configuration](../action_episode_spline_constructor/config_action_control_point_frame_distribution.yaml)

| Key | Current value |
| --- | --- |
| spline_run_roots | ["D:\\Robot-Origami-Challenge\\Competition_Paper_Reprocessed_Dataset"] |
| source_dataset_root | "D:\\Robot-Origami-Challenge\\Competition_Paper_Reprocessed_Dataset" |
| episodes_subdir | "episodes" |
| arrays_subdir | "arrays" |
| max_episodes | null |
| input.spline_npz_name | "global_action_spline.npz" |
| input.action_array_name | "action_65d.npy" |
| input.timestamps_array_name | "timestamps.npy" |
| input.fallback_fps | 30.0 |
| input.use_timestamps_if_available | true |
| input.allowed_target_modes | ["global_action", "global_delta_action_from_initial_state"] |
| analysis.intermediate_control_point_counts | [2, 3, 7, 9, 11, 15, 29, 44, 49, 63] |
| analysis.rounded_frame_method | "nearest" |
| analysis.percentiles | [0, 1, 2, 5, 10, 25, 50, 75, 95, 99, 99.9, 100] |
| analysis.absolute_error_percentiles | [0, 1, 2, 5, 10, 25, 50, 75, 95, 99, 99.9, 99.99, 100] |
| analysis.histogram_metric | "frames_inclusive" |
| local_delta_targets.analyze_knot_widths | true |
| local_delta_targets.npz_name | "local_delta_action_cubic_knotspans10.npz" |
| local_delta_targets.expected_knot_spans | 10 |
| local_delta_targets.knot_width_percentiles | [0, 1, 2, 5, 10, 15, 25, 50, 75, 85, 90, 95, 97, 98, 99, 99.9, 99.99, 100] |
| output.output_dir | "D:/Robot-Origami-Challenge/dataset-processing/action_episode_spline_constructor/action_control_point_frame_analysis" |
| output.overwrite | true |

## action_episode_spline_constructor/config_global_action_splines.yaml

[Configuration](../action_episode_spline_constructor/config_global_action_splines.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "D:\\Robot-Origami-Challenge\\Competition_Paper_Reprocessed_Dataset" |
| num_workers | 10 |
| max_episodes | 10 |
| spline.target | "action_65d" |
| spline.spline_scope | "full_episode" |
| spline.degree | 3 |
| spline.epsilon | 0.0085 |
| spline.error_metric | "max_abs_joint" |
| spline.initial_internal_knots | 4 |
| spline.max_internal_knots | 10000 |
| spline.min_knot_spacing_frames | 1 |
| spline.endpoint_weight | 1000.0 |
| output.output_dir | "E:/Robot-Origami-Challenge/dataset-processing/action_episode_spline_constructor/temp_action" |
| output.target_array_name | "action_65d.npy" |
| output.state_array_name | "state_65d.npy" |
| output.spline_npz_name | "global_action_spline.npz" |
| output.spline_index_name | "global_action_spline_index.parquet" |
| output.save_delta_from_initial_state | true |
| output.delta_spline_npz_name | "global_delta_action_from_initial_state_spline.npz" |
| output.delta_spline_index_name | "global_delta_action_from_initial_state_spline_index.parquet" |
| output.run_summary_csv_name | "global_action_spline_run_summary.csv" |
| output.run_summary_yaml_name | "global_action_spline_run_summary.yaml" |
| output.overwrite | true |

## action_episode_spline_constructor/config_local_delta_action_targets_from_global_cubic_splines.yaml

[Configuration](../action_episode_spline_constructor/config_local_delta_action_targets_from_global_cubic_splines.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "D:/Robot-Origami-Challenge/Competition_Paper_Reprocessed_Dataset" |
| num_workers | 10 |
| max_episodes | 10 |
| input.global_spline_npz_name | "global_action_spline.npz" |
| input.action_array_name | "action_65d.npy" |
| input.state_array_name | "state_65d.npy" |
| sampling.target_knot_spans | 10 |
| sampling.sample_stride | 1 |
| sampling.include_truncated_horizons | false |
| sampling.progress_update_every_samples | 25 |
| validation.restriction_validation_points | 5 |
| validation.restriction_validation_tolerance | 1e-08 |
| output.output_dir | null |
| output.output_prefix | "local_delta_action_cubic" |
| output.overwrite | false |

## action_episode_spline_constructor/config_multi_degree_global_action_splines.yaml

[Configuration](../action_episode_spline_constructor/config_multi_degree_global_action_splines.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "D:/Robot-Origami-Challenge/Competition_Paper_Reprocessed_Dataset" |
| num_workers | 10 |
| max_episodes | 10 |
| spline.target | "action_65d" |
| spline.spline_scope | "full_episode" |
| spline.degrees | [3] |
| spline.epsilon | 0.017 |
| spline.error_metric | "max_abs_joint" |
| spline.initial_internal_knots | 4 |
| spline.max_internal_knots | 10000 |
| spline.min_knot_spacing_frames | 1 |
| spline.endpoint_weight | 1000.0 |
| output.output_dir | "E:/Robot-Origami-Challenge/dataset-processing/action_episode_spline_constructor/temp2" |
| output.degree_output_dir_pattern | "degree_{degree}" |
| output.target_array_name | "action_65d.npy" |
| output.state_array_name | "state_65d.npy" |
| output.spline_npz_name | "global_action_spline.npz" |
| output.spline_index_name | "global_action_spline_index.parquet" |
| output.save_delta_from_initial_state | true |
| output.delta_spline_npz_name | "global_delta_action_from_initial_state_spline.npz" |
| output.delta_spline_index_name | "global_delta_action_from_initial_state_spline_index.parquet" |
| output.run_summary_csv_name | "global_action_spline_run_summary.csv" |
| output.run_summary_yaml_name | "global_action_spline_run_summary.yaml" |
| output.summary_csv_name | "multi_degree_action_spline_summary.csv" |
| output.episode_results_csv_name | "multi_degree_action_spline_episode_results.csv" |
| output.summary_yaml_name | "multi_degree_action_spline_summary.yaml" |
| output.overwrite | true |

## action_episode_spline_constructor/config_verify_local_delta_action_targets_from_global_cubic_splines.yaml

[Configuration](../action_episode_spline_constructor/config_verify_local_delta_action_targets_from_global_cubic_splines.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "D:/Robot-Origami-Challenge/Competition_Paper_Reprocessed_Dataset" |
| num_workers | 64 |
| max_episodes | null |
| input.action_array_name | "action_65d.npy" |
| input.state_array_name | "state_65d.npy" |
| input.local_target_prefix | "local_delta_action_cubic" |
| input.target_knot_spans | 10 |
| progress_update_every_targets | 25 |
| validation.anchor_state_tolerance | 1e-06 |
| output.output_dir | null |
| output.keep_intermediate_error_arrays | false |

## config_adaptive_spline_speed_visualization.yaml

[Configuration](../config_adaptive_spline_speed_visualization.yaml)

| Key | Current value |
| --- | --- |
| paths.spline_output_dir | "E:\\Robot-Origami-Challenge\\dataset-processing\\reached_state_episode_spline_constructor\\temp2_5" |
| paths.source_dataset_root | "D:\\Robot-Origami-Challenge\\Competition_Paper_Reprocessed_Dataset" |
| paths.output_dir | "E:\\Robot-Origami-Challenge\\dataset-processing\\reached_state_episode_spline_constructor\\adaptive_speed_visualizations" |
| paths.episodes_subdir | "episodes" |
| paths.arrays_subdir | "arrays" |
| paths.spline_npz_name | "global_reached_state_spline.npz" |
| episodes | "all" |
| anchors.include_episode_endpoints | true |
| render.video_relative_path | "videos/head_left.mp4" |
| render.output_fps | "source" |
| render.codec | "mp4v" |
| output.save_normal_video | true |
| output.save_adaptive_video | true |
| output.save_inverse_video | true |
| output.save_timeline | true |
| output.normal_video_name | "normal_1x.mp4" |
| output.adaptive_video_name | "adaptive_knot_speed.mp4" |
| output.inverse_video_name | "inverse_complement_speed.mp4" |
| output.anchor_mapping_name | "anchor_mapping.csv" |
| output.timeline_name | "knot_speed_timeline.png" |
| output.summary_name | "summary.json" |
| output.overwrite | false |
| inverse.base_segment_speed_x | "adaptive_average" |
| inverse.base_speed_tolerance_x | 0.05 |
| inverse.compressed_segment_speed_x | 1.0 |

## config_control_point_frame_distribution.yaml

[Configuration](../config_control_point_frame_distribution.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "D:\\Robot-Origami-Challenge\\dataset-processing\\reached_state_episode_spline_constructor\\temp2_5" |
| source_dataset_root | "D:\\Robot-Origami-Challenge\\Competition_Paper_Reprocessed_Dataset" |
| episodes_subdir | "episodes" |
| arrays_subdir | "arrays" |
| max_episodes | null |
| input.spline_npz_name | "global_reached_state_spline.npz" |
| input.state_array_name | "state_65d.npy" |
| input.timestamps_array_name | "timestamps.npy" |
| input.fallback_fps | 30.0 |
| input.use_timestamps_if_available | true |
| input.allowed_target_modes | ["global_reached_state"] |
| analysis.intermediate_control_point_counts | [2, 3, 7, 9, 10, 11, 15, 25, 30, 44, 63] |
| analysis.rounded_frame_method | "nearest" |
| analysis.percentiles | [0, 1, 2, 5, 10, 15, 25, 50, 75, 85, 95, 99, 99.9, 100] |
| analysis.absolute_error_percentiles | [0, 1, 2, 5, 10, 15, 25, 50, 75, 85, 95, 99, 99.9, 99.99, 99.999, 100] |
| analysis.histogram_metric | "frames_inclusive" |
| output.run_name | "reached_state_knot_frame_distribution" |
| output.overwrite | true |
| output.episode_ratios_csv | "episode_knot_frame_ratios.csv" |
| output.ratio_distribution_csv | "knot_frame_ratio_distribution.csv" |
| output.pair_details_parquet | "knot_pair_frame_counts.parquet" |
| output.pair_distribution_csv | "knot_pair_frame_distribution.csv" |
| output.pair_histogram_csv | "knot_pair_frame_histogram.csv" |
| output.absolute_error_distribution_csv | "absolute_error_distribution.csv" |
| output.signal_error_distribution_csv | "signal_absolute_error_distribution.csv" |
| output.signal_error_per_episode_csv | "signal_absolute_error_per_episode.csv" |
| output.signal_error_per_dimension_csv | "signal_absolute_error_per_dimension.csv" |
| output.signal_error_per_episode_dimension_csv | "signal_absolute_error_per_episode_dimension.csv" |
| output.framewise_mae_65d_distribution_csv | "framewise_mae_65d_distribution.csv" |
| output.summary_json | "summary.json" |
| output.resolved_config_yaml | "resolved_config.yaml" |

## config_global_reached_state_splines.yaml

[Configuration](../config_global_reached_state_splines.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "D:\\Robot-Origami-Challenge\\Competition_Paper_Reprocessed_Dataset" |
| num_workers | 5 |
| max_episodes | 5 |
| spline.target | "state_65d" |
| spline.spline_scope | "full_episode" |
| spline.degree | 3 |
| spline.epsilon | 0.002 |
| spline.error_metric | "max_abs_joint" |
| spline.initial_internal_knots | 4 |
| spline.max_internal_knots | 10000 |
| spline.min_knot_spacing_frames | 1 |
| spline.max_knot_spacing_frames | 3 |
| spline.endpoint_weight | 1000.0 |
| output.output_dir | "E:\\Robot-Origami-Challenge\\dataset-processing\\reached_state_episode_spline_constructor\\temp2_5" |
| output.target_array_name | "state_65d.npy" |
| output.state_array_name | "state_65d.npy" |
| output.spline_npz_name | "global_reached_state_spline.npz" |
| output.spline_index_name | "global_reached_state_spline_index.parquet" |
| output.save_delta_from_first_state | true |
| output.delta_spline_npz_name | "global_delta_reached_state_from_first_state_spline.npz" |
| output.delta_spline_index_name | "global_delta_reached_state_from_first_state_spline_index.parquet" |
| output.run_summary_csv_name | "global_reached_state_spline_run_summary.csv" |
| output.run_summary_yaml_name | "global_reached_state_spline_run_summary.yaml" |
| output.overwrite | true |

## config_reached_state_episode_splines.yaml

[Configuration](../config_reached_state_episode_splines.yaml)

| Key | Current value |
| --- | --- |
| dataset_root | "E:\\Robot-Origami-Challenge\\Sampled_Reprocessed_Dataset" |
| num_workers | 1 |
| max_episodes | 1 |
| input.state_array_name | "state_65d.npy" |
| input.timestamps_array_name | "timestamps.npy" |
| input.fallback_fps | 30.0 |
| input.use_timestamps_if_available | true |
| preprocessing.smoothing.enabled | true |
| preprocessing.smoothing.method | "savgol" |
| preprocessing.smoothing.savgol_window | 7 |
| preprocessing.smoothing.savgol_polyorder | 3 |
| normalization.center_method | "median" |
| normalization.lower_percentile | 5.0 |
| normalization.upper_percentile | 95.0 |
| normalization.min_scale | 0.0001 |
| normalization.stats_npz_name | "reached_state_spline_normalization_stats.npz" |
| normalization.stats_json_name | "reached_state_spline_normalization_summary.json" |
| normalization.stats_table_csv_name | "reached_state_spline_normalization_per_dimension.csv" |
| normalization.stats_table_parquet_name | "reached_state_spline_normalization_per_dimension.parquet" |
| fit.degree | 3 |
| fit.enabled_error_signals | ["position"] |
| fit.initial_internal_knots | 4 |
| fit.max_internal_knots | 1600 |
| fit.max_control_points | null |
| fit.max_iterations | 1600 |
| fit.min_knot_spacing_frames | 5 |
| fit.local_window_size | 1 |
| fit.endpoint_weight | 1000 |
| fit.epsilon_position | 0.35 |
| fit.epsilon_velocity | 0.6 |
| fit.epsilon_acceleration | 0.8 |
| fit.epsilon_jerk | 1.2 |
| fit.report_episode_observation_rmse_distribution | true |
| output.run_name | "sampled_reached_state_episode_spline_run" |
| output.overwrite | false |
| output.spline_npz_name | "reached_state_adaptive_spline.npz" |
| output.spline_index_name | "reached_state_adaptive_spline_index.parquet" |
| output.fit_summary_parquet_name | "reached_state_spline_fit_episode_summary.parquet" |
| output.fit_summary_csv_name | "reached_state_spline_fit_episode_summary.csv" |
| output.resolved_config_name | "resolved_config.yaml" |
