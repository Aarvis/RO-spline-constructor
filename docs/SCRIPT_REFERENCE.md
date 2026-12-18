# Script and module reference

Read statically from the current local source. This catalog does not execute commands or load weights. Source defaults are not recovered historical run configurations. Internal modules are not commands to run one after another.

## action_episode_spline_constructor/analyze_action_control_point_frame_distribution.py

[Source](../action_episode_spline_constructor/analyze_action_control_point_frame_distribution.py)

Analyze control-point/frame coverage and reconstruction errors for action splines.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** RunRoot, Config, parse_args, load_config, discover_run_roots, discover_episode_splines, scalar, infer_dt_seconds, round_frame_positions, load_spline_metadata, compute_derivatives, spline_derivative, load_signal_errors, describe, print_distribution, local_delta_npz_path, load_local_knot_widths, knot_pair_table, ensure_output_dir, json_default, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(args) |
| np.load(path, allow_pickle=False) |
| args.config.read_text(encoding='utf-8') |
| np.load(action_path) |
| np.load(timestamps_path) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| episode_df.to_csv(cfg.output_dir / 'episode_control_point_frame_ratios.csv', index=False) |
| pd.DataFrame(ratio_rows).to_csv(cfg.output_dir / 'control_point_frame_ratio_distribution.csv', index=False) |
| pair_df.to_parquet(cfg.output_dir / 'control_point_pair_frame_counts.parquet', index=False) |
| pd.DataFrame(pair_distribution_rows).to_csv(cfg.output_dir / 'control_point_pair_frame_distribution.csv', index=False) |
| pd.DataFrame(pair_histogram_rows).to_csv(cfg.output_dir / 'control_point_pair_frame_histogram.csv', index=False) |
| pd.DataFrame(error_distribution_rows).to_csv(cfg.output_dir / 'action_signal_absolute_error_distribution.csv', index=False) |
| pd.DataFrame(error_episode_rows).to_csv(cfg.output_dir / 'action_signal_absolute_error_per_episode.csv', index=False) |
| pd.DataFrame(error_dimension_rows).to_csv(cfg.output_dir / 'action_signal_absolute_error_per_dimension.csv', index=False) |
| pd.DataFrame(error_episode_dimension_rows).to_csv(cfg.output_dir / 'action_signal_absolute_error_per_episode_dimension.csv', index=False) |
| pd.DataFrame(frame_max_abs_dimension_error_distribution_rows).to_csv(cfg.output_dir / 'framewise_max_abs_dimension_error_distribution.csv', index=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=DEFAULT_CONFIG |
| --max-episodes | type=int; default=None |
| --overwrite | action='store_true' |

## action_episode_spline_constructor/bspline_representation_analysis/analyze_bspline_physical_point_representation.py

[Source](../action_episode_spline_constructor/bspline_representation_analysis/analyze_bspline_physical_point_representation.py)

Analyze 17-point physical B-spline representation round-trip quality.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** AnalysisConfig, parse_args, load_config, ensure_output_dir, list_episode_dirs, scalar_int, describe, basis_matrix, make_phase_candidates, sorted_phase_candidates, sample_rng_seed, load_index_frame_map, process_episode, process_episode_with_progress, WorkerProgressRenderer, drain_progress, process_all, concat_metric_files, summarize_metrics, summarize_identity_counts, summarize_noise, print_distribution, write_outputs, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(index_path) |
| load_config(args) |
| np.load(npz_path, allow_pickle=False) |
| args.config.read_text(encoding='utf-8') |
| pd.read_parquet(path) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| pd.DataFrame(sample_rows).to_parquet(output_path, index=False) |
| frame.to_parquet(output_path, index=False) |
| episode_summary_frame.to_csv(cfg.output_dir / 'per_episode_bspline_representation_metrics.csv', index=False) |
| pd.DataFrame(metric_distribution_rows).to_csv(cfg.output_dir / 'bspline_representation_metric_distribution.csv', index=False) |
| identity_frame.to_csv(cfg.output_dir / 'sorted_point_identity_distribution.csv', index=False) |
| (cfg.output_dir / 'resolved_config.yaml').write_text(yaml.safe_dump(resolved, sort_keys=False), encoding='utf-8') |
| (cfg.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=True), encoding='utf-8') |
| pd.DataFrame(noise_rows).to_parquet(noise_output_path, index=False) |
| pd.DataFrame(noise_distribution_rows).to_csv(cfg.output_dir / 'noise_amplification_distribution.csv', index=False) |
| pd.DataFrame().to_csv(cfg.output_dir / 'noise_amplification_distribution.csv', index=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=DEFAULT_CONFIG |
| --dataset-root | type=Path; default=None |
| --num-workers | type=int; default=None |
| --max-episodes | type=int; default=None |
| --output-dir | type=Path; default=None |
| --overwrite | action='store_true' |

## action_episode_spline_constructor/bspline_representation_analysis/create_bspline_point_action_targets.py

[Source](../action_episode_spline_constructor/bspline_representation_analysis/create_bspline_point_action_targets.py)

Generate 17-point B-spline local-delta action targets.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** GenerationConfig, parse_args, load_config, list_episode_dirs, scalar_int, basis_matrix, make_phase_candidates, sorted_phase_candidates, centered_width_logits, load_index_frame, write_npz, write_parquet, process_episode, process_episode_with_progress, WorkerProgressRenderer, drain_progress, process_all, write_run_summary, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(args) |
| np.load(source_npz_path, allow_pickle=False) |
| args.config.read_text(encoding='utf-8') |
| pd.read_parquet(index_path) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| frame.to_csv(csv_path, index=False) |
| summary_path.write_text(json.dumps(summary, indent=2, allow_nan=True), encoding='utf-8') |
| frame.to_parquet(tmp_path, index=False) |
| np.savez_compressed(tmp_path, **arrays) |
| np.savez(tmp_path, **arrays) |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=DEFAULT_CONFIG |
| --dataset-root | type=Path; default=None |
| --num-workers | type=int; default=None |
| --max-episodes | type=int; default=None |
| --overwrite | action='store_true' |
| --no-skip-existing | action='store_true' |

## action_episode_spline_constructor/create_global_action_splines.py

[Source](../action_episode_spline_constructor/create_global_action_splines.py)

Fit adaptive clamped quartic B-splines over action_65d for every processed episode.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** SplineConfig, parse_args, load_config, list_episode_dirs, compute_frame_rmse, compute_frame_mae, compute_frame_max_abs_joint_error, compute_stop_error, output_root_for_run, output_arrays_dir_for_episode, make_clamped_knots, initial_internal_indices, fit_once, choose_next_knot_index, adaptive_fit_spline, load_action_and_reference_state, build_npz_payload, process_episode, WorkerFrameProgressRenderer, process_episode_with_progress, drain_progress_events, update_overall_progress, process_all, write_run_summary, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(args) |
| np.load(timestamps_path) |
| np.load(arrays_dir / cfg.target_array_name) |
| np.load(arrays_dir / cfg.state_array_name) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| np.savez_compressed(out_npz, **npz_payload) |
| pd.DataFrame([row]).to_parquet(out_index, index=False) |
| pd.DataFrame(results).to_csv(summary_root / cfg.run_summary_csv_name, index=False) |
| (summary_root / cfg.run_summary_yaml_name).write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8') |
| np.savez_compressed(out_delta_npz, **delta_payload) |
| pd.DataFrame([delta_row]).to_parquet(out_delta_index, index=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=None; help='YAML config path.' |
| --dataset-root | type=Path; default=None; help='Processed dataset root override.' |
| --epsilon | type=float; default=None; help='Max frame reconstruction error target.' |
| --max-internal-knots | type=int; default=None |
| --num-workers | type=int; default=None |
| --max-episodes | type=int; default=None; help='Maximum number of eligible episodes to process.' |
| --output-dir | type=Path; default=None; help='Optional external output root.' |
| --overwrite | action='store_true' |

## action_episode_spline_constructor/create_local_delta_action_targets_from_global_cubic_splines.py

[Source](../action_episode_spline_constructor/create_local_delta_action_targets_from_global_cubic_splines.py)

Create exact local delta-action spline targets by restricting saved global cubic action splines.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** LocalTargetConfig, parse_args, load_config, list_episode_dirs, output_arrays_dir_for_episode, summary_root, unique_knots, knot_multiplicity, restrict_bspline_segment, target_horizon, validate_global_payload, atomic_savez, atomic_parquet, atomic_json, percentile_stats, format_distribution, process_episode, WorkerProgressRenderer, process_episode_with_progress, drain_progress_events, update_overall_progress, process_all, write_run_summary, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(parse_args()) |
| np.load(arrays_dir / cfg.global_spline_npz_name, allow_pickle=False) |
| args.config.read_text(encoding='utf-8') |
| np.load(arrays_dir / cfg.action_array_name) |
| np.load(arrays_dir / cfg.state_array_name) |
| output_episode_summary.read_text(encoding='utf-8') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| frame.to_parquet(temporary_path, index=False) |
| temporary_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8') |
| np.savez_compressed(handle, **payload) |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; required=True; help='YAML configuration path.' |
| --dataset-root | type=Path; default=None; help='Dataset root override.' |
| --num-workers | type=int; default=None; help='Parallel episode worker count.' |
| --max-episodes | type=int; default=None; help='Maximum eligible episodes to process.' |
| --target-knot-spans | type=int; default=None; help='Future global knot spans per target.' |
| --output-dir | type=Path; default=None; help='Optional external output root.' |
| --overwrite | action='store_true'; help='Replace existing per-episode outputs.' |

## action_episode_spline_constructor/create_multi_degree_global_action_splines.py

[Source](../action_episode_spline_constructor/create_multi_degree_global_action_splines.py)

Fit the same action_65d episodes for multiple clamped B-spline degrees.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** MultiDegreeConfig, parse_args, load_config, select_episode_dirs, update_completion_progress, WorkerProgressRenderer, process_episode_with_progress, drain_progress_events, process_degree, summarize_metric, build_summary_rows, print_degree_summary, write_multi_degree_summary, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(args) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| pd.DataFrame(summary_rows).to_csv(output_dir / cfg.summary_csv_name, index=False) |
| pd.DataFrame(episode_rows).to_csv(output_dir / cfg.episode_results_csv_name, index=False) |
| (output_dir / cfg.summary_yaml_name).write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; required=True; help='YAML config path.' |
| --dataset-root | type=Path; default=None; help='Processed dataset root override.' |
| --degrees | type=int; nargs='+'; default=None; help='Spline degree overrides.' |
| --epsilon | type=float; default=None; help='Max frame reconstruction error target.' |
| --max-internal-knots | type=int; default=None |
| --num-workers | type=int; default=None |
| --max-episodes | type=int; default=None; help='Maximum number of eligible episodes to process.' |
| --output-dir | type=Path; default=None; help='External output root override.' |
| --overwrite | action='store_true' |

## action_episode_spline_constructor/verify_local_delta_action_targets_from_global_cubic_splines.py

[Source](../action_episode_spline_constructor/verify_local_delta_action_targets_from_global_cubic_splines.py)

Verify local delta-action spline targets against action_65d at their stored frame/v pairings.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** VerificationConfig, parse_args, output_root, load_config, output_arrays_dir_for_episode, list_episode_dirs, atomic_parquet, atomic_json, validate_offsets, scalar_stats, process_episode, WorkerProgressRenderer, process_episode_with_progress, drain_progress_events, update_overall_progress, process_all, streaming_moments, percentile_key, exact_distribution, merge_metric_files, format_distribution, serialize_config, write_summary, cleanup_scratch, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(target_arrays / cfg.local_target_index_name) |
| np.load(values_path, mmap_mode='r+') |
| load_config(parse_args()) |
| np.load(target_arrays / cfg.local_target_npz_name, allow_pickle=False) |
| np.load(path, mmap_mode='r') |
| args.config.read_text(encoding='utf-8') |
| np.load(source_arrays / cfg.action_array_name) |
| np.load(source_arrays / cfg.state_array_name) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| frame.to_parquet(temporary_path, index=False) |
| temporary_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; required=True; help='YAML configuration path.' |
| --dataset-root | type=Path; default=None |
| --num-workers | type=int; default=None |
| --max-episodes | type=int; default=None |
| --target-knot-spans | type=int; default=None |
| --output-dir | type=Path; default=None |

## analyze_control_point_frame_distribution.py

[Source](../analyze_control_point_frame_distribution.py)

Analyze reached-state spline frame coverage using unique knot pairs.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** Config, parse_args, load_config, discover_episode_splines, scalar, scalar_float, round_frame_positions, infer_dt_seconds, load_knot_frames, compute_derivatives, derivative_or_zero, feature_name, load_signal_absolute_errors, percentile_label, describe, knot_pair_frame_table, ensure_output_targets, print_distribution, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(args) |
| np.load(timestamps_path) |
| np.load(path, allow_pickle=False) |
| np.load(spline_path, allow_pickle=False) |
| config_path.read_text(encoding='utf-8') |
| np.load(source_state_path) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| episode_df.to_csv(cfg.output_dir / cfg.episode_ratios_csv, index=False) |
| ratio_distribution_df.to_csv(cfg.output_dir / cfg.ratio_distribution_csv, index=False) |
| pair_df.to_parquet(cfg.output_dir / cfg.pair_details_parquet, index=False) |
| pd.DataFrame(distribution_rows).to_csv(cfg.output_dir / cfg.pair_distribution_csv, index=False) |
| pd.DataFrame(histogram_rows).to_csv(cfg.output_dir / cfg.pair_histogram_csv, index=False) |
| absolute_error_distribution_df.to_csv(cfg.output_dir / cfg.absolute_error_distribution_csv, index=False) |
| signal_error_distribution_df.to_csv(cfg.output_dir / cfg.signal_error_distribution_csv, index=False) |
| signal_error_per_episode_df.to_csv(cfg.output_dir / cfg.signal_error_per_episode_csv, index=False) |
| signal_error_per_dimension_df.to_csv(cfg.output_dir / cfg.signal_error_per_dimension_csv, index=False) |
| signal_error_per_episode_dimension_df.to_csv(cfg.output_dir / cfg.signal_error_per_episode_dimension_csv, index=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=DEFAULT_CONFIG |
| --dataset-root | type=Path; default=None |
| --max-episodes | type=int; default=None |
| --overwrite | action='store_true' |

## create_global_reached_state_splines.py

[Source](../create_global_reached_state_splines.py)

Fit one adaptive clamped cubic B-spline over observation.state (state_65d) for every processed episode.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** SplineConfig, parse_args, load_config, list_episode_dirs, compute_frame_rmse, compute_frame_mae, compute_frame_max_abs_joint_error, compute_stop_error, output_root_for_run, output_arrays_dir_for_episode, make_clamped_knots, initial_internal_indices, initial_internal_indices_with_max_spacing, fit_once, choose_next_knot_index, adaptive_fit_spline, process_episode, process_all, write_run_summary, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(args) |
| np.load(timestamps_path) |
| np.load(arrays_dir / cfg.target_array_name) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| np.savez_compressed(out_npz, **npz_payload) |
| pd.DataFrame([row]).to_parquet(out_index, index=False) |
| pd.DataFrame(results).to_csv(summary_root / cfg.run_summary_csv_name, index=False) |
| (summary_root / cfg.run_summary_yaml_name).write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8') |
| np.savez_compressed(out_delta_npz, **delta_payload) |
| pd.DataFrame([delta_row]).to_parquet(out_delta_index, index=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=None; help='YAML config path.' |
| --dataset-root | type=Path; default=None; help='Processed dataset root override.' |
| --epsilon | type=float; default=None; help='Max frame reconstruction error target.' |
| --max-internal-knots | type=int; default=None |
| --num-workers | type=int; default=None |
| --max-episodes | type=int; default=None; help='Maximum number of eligible episodes to process.' |
| --output-dir | type=Path; default=None; help='Optional external output root.' |
| --overwrite | action='store_true' |

## fit_reached_state_episode_splines.py

[Source](../fit_reached_state_episode_splines.py)

Build dataset-level normalization stats from reached state trajectories and fit adaptive shared-knot full-episode cubic B-splines over observation.state.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** Config, format_float, required_signal_names, parse_args, load_config, list_episode_dirs, run_metadata_dir, infer_dt, ensure_odd_window, smooth_state, compute_derivatives, compute_episode_signals, build_normalization_stats, initial_internal_indices, make_clamped_knots, fit_once, derivative_or_zero, evaluate_spline_signals, centered_window_mean, compute_local_violation_metrics, choose_next_knot_candidate, compute_episode_observation_rmse_distribution, adaptive_fit_state_spline, save_episode_spline_outputs, build_episode_fit_message, print_run_summary, process_episode, write_run_outputs, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(args) |
| np.load(timestamps_path) |
| args.config.read_text(encoding='utf-8') |
| np.load(arrays_dir / cfg.state_array_name) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| np.savez_compressed(metadata_dir / cfg.normalization_stats_npz_name, **npz_payload) |
| (metadata_dir / cfg.normalization_stats_json_name).write_text(json.dumps(summary_payload, indent=2), encoding='utf-8') |
| distribution_df.to_csv(metadata_dir / cfg.normalization_stats_table_csv_name, index=False) |
| distribution_df.to_parquet(metadata_dir / cfg.normalization_stats_table_parquet_name, index=False) |
| np.savez_compressed(spline_npz_path, **npz_payload) |
| pd.DataFrame([row]).to_parquet(spline_index_path, index=False) |
| summary_df.to_parquet(metadata_dir / cfg.fit_summary_parquet_name, index=False) |
| summary_df.to_csv(metadata_dir / cfg.fit_summary_csv_name, index=False) |
| (metadata_dir / cfg.resolved_config_name).write_text(yaml.safe_dump(resolved, sort_keys=False), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=Path('dataset-processing/reached_state_episode_spline_constructor/config_reached_state_episode_splines.yaml'); help='YAML config path.' |
| --dataset-root | type=Path; default=None; help='Dataset root override.' |
| --max-episodes | type=int; default=None; help='Maximum number of episodes to process.' |
| --overwrite | action='store_true'; help='Overwrite existing spline files.' |

## visualize_adaptive_spline_speed.py

[Source](../visualize_adaptive_spline_speed.py)

Render normal and knot-compressed videos from fitted reached-state splines.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** Config, parse_args, discover_episode_uids, load_config, paths_for_episode, load_anchors, resolve_output_fps, make_speed_rows, marker_label, nearest_frame_indices, make_inverse_samples, add_speed_marker, write_timeline, ensure_outputs_available, render_episode, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| cv2.VideoCapture(str(video_path)) |
| load_config(args.config, args) |
| np.load(spline_path, allow_pickle=False) |
| config_path.read_text(encoding='utf-8') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| (episode_output_dir / cfg.summary_name).write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8') |
| (cfg.output_dir / 'run_summary.json').write_text(json.dumps(summaries, indent=2) + '\n', encoding='utf-8') |
| cv2.VideoWriter(str(episode_output_dir / cfg.normal_video_name), fourcc, output_fps, (width, height)) |
| cv2.VideoWriter(str(episode_output_dir / cfg.adaptive_video_name), fourcc, output_fps, (width, height)) |
| cv2.VideoWriter(str(episode_output_dir / cfg.inverse_video_name), fourcc, output_fps, (width, height)) |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=DEFAULT_CONFIG |
| --episode | action='append'; default=None; help="Episode UID to render. Repeat to override the config's episodes list." |
| --overwrite | action='store_true'; help='Replace existing configured outputs.' |
