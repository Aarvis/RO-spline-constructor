from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import uuid
import zlib
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from multiprocessing import Manager
from pathlib import Path
from queue import Empty
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import BSpline
from tqdm.auto import tqdm


ProgressCallback = Callable[[dict[str, Any]], None]
DEFAULT_CONFIG = Path(__file__).with_name("config_bspline_physical_point_representation.yaml")


@dataclass(frozen=True)
class AnalysisConfig:
    dataset_root: Path
    episodes_subdir: str
    arrays_subdir: str
    num_workers: int
    max_episodes: int | None
    progress_update_every_samples: int
    local_target_npz_name: str
    local_target_index_name: str
    degree: int
    expected_control_points: int
    expected_knot_spans: int
    midpoint_spans_1based: tuple[int, ...]
    sort_phase_points: bool
    duplicate_tolerance: float
    rank_tolerance: float
    dense_sample_count: int
    percentiles: tuple[float, ...]
    condition_number_percentiles: tuple[float, ...]
    sigma_min_percentiles: tuple[float, ...]
    noise_enabled: bool
    noise_std_values: tuple[float, ...]
    noise_samples_per_level: int
    noise_seed: int
    output_dir: Path
    overwrite: bool
    scratch_dir: Path
    episode_metrics_dir: Path
    raw: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze 17-point physical B-spline representation round-trip quality.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> AnalysisConfig:
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    input_cfg = raw.get("input", {})
    rep_cfg = raw.get("representation", {})
    summary_cfg = raw.get("summary", {})
    noise_cfg = raw.get("noise_analysis", {})
    output_cfg = raw.get("output", {})

    dataset_root_value = args.dataset_root or raw.get("dataset_root")
    if dataset_root_value is None:
        raise ValueError("dataset_root is required in the config or --dataset-root.")
    output_dir_value = args.output_dir or output_cfg.get("output_dir")
    if output_dir_value is None:
        raise ValueError("output.output_dir is required in the config or --output-dir.")
    output_dir = Path(output_dir_value).expanduser().resolve()
    scratch_dir = output_dir / f".scratch_{uuid.uuid4().hex}"
    episode_metrics_dir = output_dir / "per_episode_sample_metrics"
    max_episodes_value = args.max_episodes if args.max_episodes is not None else raw.get("max_episodes")
    midpoint_spans = tuple(int(value) for value in rep_cfg.get("midpoint_spans_1based", [1, 4, 7, 10]))
    if not midpoint_spans:
        raise ValueError("representation.midpoint_spans_1based must not be empty.")
    expected_knot_spans = int(rep_cfg.get("expected_knot_spans", 10))
    if any(span < 1 or span > expected_knot_spans for span in midpoint_spans):
        raise ValueError("Every midpoint span must be within [1, expected_knot_spans].")
    dense_sample_count = int(rep_cfg.get("dense_sample_count", 120))
    if dense_sample_count < 2:
        raise ValueError("representation.dense_sample_count must be at least 2.")
    return AnalysisConfig(
        dataset_root=Path(dataset_root_value).expanduser().resolve(),
        episodes_subdir=str(raw.get("episodes_subdir", "episodes")),
        arrays_subdir=str(raw.get("arrays_subdir", "arrays")),
        num_workers=max(1, int(args.num_workers if args.num_workers is not None else raw.get("num_workers", 1))),
        max_episodes=int(max_episodes_value) if max_episodes_value is not None else None,
        progress_update_every_samples=max(1, int(raw.get("progress_update_every_samples", 256))),
        local_target_npz_name=str(input_cfg.get("local_target_npz_name", "local_delta_action_cubic_knotspans10.npz")),
        local_target_index_name=str(
            input_cfg.get("local_target_index_name", "local_delta_action_cubic_knotspans10_index.parquet")
        ),
        degree=int(rep_cfg.get("degree", 3)),
        expected_control_points=int(rep_cfg.get("expected_control_points", 13)),
        expected_knot_spans=expected_knot_spans,
        midpoint_spans_1based=midpoint_spans,
        sort_phase_points=bool(rep_cfg.get("sort_phase_points", True)),
        duplicate_tolerance=float(rep_cfg.get("duplicate_tolerance", 1e-10)),
        rank_tolerance=float(rep_cfg.get("rank_tolerance", 1e-10)),
        dense_sample_count=dense_sample_count,
        percentiles=tuple(float(value) for value in summary_cfg.get("percentiles", [0, 1, 5, 50, 95, 99, 100])),
        condition_number_percentiles=tuple(
            float(value) for value in summary_cfg.get("condition_number_percentiles", [50, 75, 90, 95, 99, 99.9, 100])
        ),
        sigma_min_percentiles=tuple(
            float(value) for value in summary_cfg.get("sigma_min_percentiles", [0, 0.01, 0.1, 1, 5, 10, 50])
        ),
        noise_enabled=bool(noise_cfg.get("enabled", False)),
        noise_std_values=tuple(float(value) for value in noise_cfg.get("std_values", [])),
        noise_samples_per_level=max(1, int(noise_cfg.get("samples_per_level", 1))),
        noise_seed=int(noise_cfg.get("seed", 1234)),
        output_dir=output_dir,
        overwrite=bool(args.overwrite or output_cfg.get("overwrite", False)),
        scratch_dir=scratch_dir,
        episode_metrics_dir=episode_metrics_dir,
        raw=raw,
    )


def ensure_output_dir(cfg: AnalysisConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if any(cfg.output_dir.iterdir()) and not cfg.overwrite:
        raise FileExistsError(f"Output directory is not empty; enable output.overwrite: {cfg.output_dir}")
    cfg.episode_metrics_dir.mkdir(parents=True, exist_ok=True)
    cfg.scratch_dir.mkdir(parents=True, exist_ok=True)


def list_episode_dirs(cfg: AnalysisConfig) -> list[Path]:
    episode_root = cfg.dataset_root / cfg.episodes_subdir
    if not episode_root.exists():
        raise FileNotFoundError(f"Episode root not found: {episode_root}")
    episodes = []
    for episode_dir in sorted(path for path in episode_root.iterdir() if path.is_dir()):
        npz_path = episode_dir / cfg.arrays_subdir / cfg.local_target_npz_name
        if npz_path.exists():
            episodes.append(episode_dir)
    if cfg.max_episodes is not None:
        if cfg.max_episodes < 1:
            raise ValueError("max_episodes must be >= 1 when provided.")
        episodes = episodes[: cfg.max_episodes]
    return episodes


def scalar_int(array: np.ndarray, name: str) -> int:
    values = np.asarray(array).reshape(-1)
    if values.size != 1:
        raise ValueError(f"{name} must be scalar, got shape {array.shape}.")
    return int(values[0])


def describe(values: np.ndarray, percentiles: Iterable[float]) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    result: dict[str, float | int] = {"count": int(values.size)}
    if values.size == 0:
        result.update({"min": math.nan, "max": math.nan, "mean": math.nan, "median": math.nan, "std": math.nan})
        result.update({f"p{p:g}".replace(".", "_"): math.nan for p in percentiles})
        return result
    result.update(
        {
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
        }
    )
    result.update(
        {
            f"p{percentile:g}".replace(".", "_"): float(value)
            for percentile, value in zip(percentiles, np.percentile(values, list(percentiles)), strict=True)
        }
    )
    return result


def basis_matrix(knots: np.ndarray, degree: int, u_values: np.ndarray) -> np.ndarray:
    control_count = int(knots.size - degree - 1)
    identity = np.eye(control_count, dtype=np.float64)
    return np.asarray(BSpline(knots, identity, degree)(u_values), dtype=np.float64)


def make_phase_candidates(knots: np.ndarray, degree: int, midpoint_spans_1based: tuple[int, ...]) -> tuple[np.ndarray, list[str]]:
    control_count = int(knots.size - degree - 1)
    greville = np.asarray(
        [float(np.mean(knots[index + 1 : index + degree + 1])) for index in range(control_count)],
        dtype=np.float64,
    )
    labels = [f"greville_{index:02d}" for index in range(control_count)]
    boundaries = np.unique(knots)
    midpoints = []
    for span in midpoint_spans_1based:
        span_index = span - 1
        midpoints.append(float(0.5 * (boundaries[span_index] + boundaries[span_index + 1])))
        labels.append(f"mid_span_{span:02d}")
    return np.concatenate([greville, np.asarray(midpoints, dtype=np.float64)]), labels


def sorted_phase_candidates(
    knots: np.ndarray,
    degree: int,
    midpoint_spans_1based: tuple[int, ...],
    sort_phase_points: bool,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    candidates, labels = make_phase_candidates(knots, degree, midpoint_spans_1based)
    if sort_phase_points:
        order = np.argsort(candidates, kind="mergesort")
    else:
        order = np.arange(candidates.size, dtype=np.int64)
    return candidates[order], [labels[int(index)] for index in order], order


def sample_rng_seed(seed: int, episode_uid: str, sample_index: int) -> int:
    episode_hash = zlib.crc32(episode_uid.encode("utf-8")) & 0xFFFFFFFF
    return int((seed + episode_hash + sample_index * 1000003) % (2**32))


def load_index_frame_map(index_path: Path) -> dict[int, dict[str, Any]]:
    if not index_path.exists():
        return {}
    frame = pd.read_parquet(index_path)
    result = {}
    for row in frame.to_dict(orient="records"):
        sample_index = int(row.get("npz_sample_index", len(result)))
        result[sample_index] = row
    return result


def process_episode(
    episode_dir: Path,
    cfg: AnalysisConfig,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    episode_uid = episode_dir.name
    arrays_dir = episode_dir / cfg.arrays_subdir
    npz_path = arrays_dir / cfg.local_target_npz_name
    index_path = arrays_dir / cfg.local_target_index_name
    output_path = cfg.episode_metrics_dir / f"{episode_uid}.parquet"
    noise_output_path = cfg.episode_metrics_dir / f"{episode_uid}.noise.parquet"

    with np.load(npz_path, allow_pickle=False) as payload:
        required = {"coefficients", "coefficient_offsets", "local_knots", "local_knot_offsets", "local_degree"}
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"{episode_uid}: {npz_path.name} lacks keys {missing}")
        coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
        coefficient_offsets = np.asarray(payload["coefficient_offsets"], dtype=np.int64)
        local_knots = np.asarray(payload["local_knots"], dtype=np.float64)
        local_knot_offsets = np.asarray(payload["local_knot_offsets"], dtype=np.int64)
        degree = scalar_int(payload["local_degree"], "local_degree")
        sample_ids = np.asarray(payload["sample_ids"], dtype=np.int64) if "sample_ids" in payload else None

    if degree != cfg.degree:
        raise ValueError(f"{episode_uid}: expected degree {cfg.degree}, got {degree}.")
    if coefficient_offsets.ndim != 1 or local_knot_offsets.ndim != 1:
        raise ValueError(f"{episode_uid}: offset arrays must be 1D.")
    if coefficient_offsets.size != local_knot_offsets.size:
        raise ValueError(f"{episode_uid}: coefficient/local knot offset size mismatch.")
    sample_count = int(coefficient_offsets.size - 1)
    if sample_ids is not None and sample_ids.size != sample_count:
        raise ValueError(f"{episode_uid}: sample_ids size does not match sample count.")

    index_rows = load_index_frame_map(index_path)
    dense_u = np.linspace(0.0, 1.0, cfg.dense_sample_count, dtype=np.float64)
    sample_rows: list[dict[str, Any]] = []
    noise_rows: list[dict[str, Any]] = []
    identity_counts: Counter[str] = Counter()

    if progress_callback is not None:
        progress_callback({"event": "episode_start", "episode_uid": episode_uid, "total_samples": sample_count})

    for sample_index in range(sample_count):
        coeff_start, coeff_end = coefficient_offsets[sample_index : sample_index + 2]
        knot_start, knot_end = local_knot_offsets[sample_index : sample_index + 2]
        control_points = coefficients[coeff_start:coeff_end]
        knots = local_knots[knot_start:knot_end]
        if control_points.shape != (cfg.expected_control_points, 65):
            raise ValueError(f"{episode_uid}, sample {sample_index}: unexpected control point shape {control_points.shape}.")
        if knots.size != cfg.expected_control_points + degree + 1:
            raise ValueError(f"{episode_uid}, sample {sample_index}: invalid knot/control dimensions.")
        if not np.all(np.isfinite(knots)) or not np.all(np.isfinite(control_points)):
            raise ValueError(f"{episode_uid}, sample {sample_index}: non-finite knot or control-point values.")

        boundaries = np.unique(knots)
        widths = np.diff(boundaries)
        if widths.size != cfg.expected_knot_spans:
            raise ValueError(f"{episode_uid}, sample {sample_index}: expected {cfg.expected_knot_spans} spans, got {widths.size}.")
        if np.min(widths) <= 0.0:
            raise ValueError(f"{episode_uid}, sample {sample_index}: non-positive knot width.")

        u_sorted, sorted_labels, _ = sorted_phase_candidates(
            knots, degree, cfg.midpoint_spans_1based, cfg.sort_phase_points
        )
        basis = basis_matrix(knots, degree, u_sorted)
        spline = BSpline(knots, control_points, degree)
        points = np.asarray(spline(u_sorted), dtype=np.float64)
        forward = basis @ control_points - points
        singular_values = np.linalg.svd(basis, compute_uv=False)
        sigma_max = float(np.max(singular_values))
        sigma_min = float(np.min(singular_values))
        rank = int(np.linalg.matrix_rank(basis, tol=cfg.rank_tolerance))
        condition_number = float(sigma_max / sigma_min) if sigma_min > 0.0 else math.inf
        recovered_control_points = np.linalg.lstsq(basis, points, rcond=None)[0]
        cp_error = recovered_control_points - control_points

        reconstructed_spline = BSpline(knots, recovered_control_points, degree)
        dense_error = np.asarray(reconstructed_spline(dense_u) - spline(dense_u), dtype=np.float64)
        u_diffs = np.diff(np.sort(u_sorted, kind="mergesort"))
        duplicate_count = int(np.sum(u_diffs <= cfg.duplicate_tolerance))
        min_spacing = float(np.min(u_diffs)) if u_diffs.size else math.nan

        for position, label in enumerate(sorted_labels):
            identity_counts[f"{position}|{label}"] += 1

        index_row = index_rows.get(sample_index, {})
        sample_id = int(sample_ids[sample_index]) if sample_ids is not None else int(index_row.get("sample_id", sample_index))
        row = {
            "episode_uid": episode_uid,
            "npz_sample_index": sample_index,
            "sample_id": sample_id,
            "start_frame": int(index_row.get("start_frame", sample_id)),
            "end_frame": int(index_row.get("end_frame", -1)),
            "degree": degree,
            "num_phase_points": int(u_sorted.size),
            "rank": rank,
            "rank_deficient": bool(rank < cfg.expected_control_points),
            "sigma_min": sigma_min,
            "sigma_max": sigma_max,
            "condition_number": condition_number,
            "min_sorted_u_spacing": min_spacing,
            "duplicate_u_count": duplicate_count,
            "width_min": float(np.min(widths)),
            "width_max": float(np.max(widths)),
            "width_sum_error": float(abs(np.sum(widths) - 1.0)),
            "forward_mae": float(np.mean(np.abs(forward))),
            "forward_max_abs": float(np.max(np.abs(forward))),
            "cp_mae": float(np.mean(np.abs(cp_error))),
            "cp_max_abs": float(np.max(np.abs(cp_error))),
            "dense_curve_mae_65d": float(np.mean(np.abs(dense_error))),
            "dense_curve_max_abs_dim": float(np.max(np.abs(dense_error))),
            "sorted_point_labels": "|".join(sorted_labels),
        }
        sample_rows.append(row)

        if cfg.noise_enabled:
            seed = sample_rng_seed(cfg.noise_seed, episode_uid, sample_index)
            generator = np.random.default_rng(seed)
            for std_value in cfg.noise_std_values:
                for noise_sample_index in range(cfg.noise_samples_per_level):
                    noisy_points = points + generator.normal(0.0, std_value, size=points.shape)
                    noisy_control_points = np.linalg.lstsq(basis, noisy_points, rcond=None)[0]
                    noisy_spline = BSpline(knots, noisy_control_points, degree)
                    noisy_dense_error = np.asarray(noisy_spline(dense_u) - spline(dense_u), dtype=np.float64)
                    noise_rows.append(
                        {
                            "episode_uid": episode_uid,
                            "npz_sample_index": sample_index,
                            "sample_id": sample_id,
                            "noise_std": float(std_value),
                            "noise_sample_index": noise_sample_index,
                            "dense_curve_mae_65d": float(np.mean(np.abs(noisy_dense_error))),
                            "dense_curve_max_abs_dim": float(np.max(np.abs(noisy_dense_error))),
                            "cp_mae": float(np.mean(np.abs(noisy_control_points - control_points))),
                            "cp_max_abs": float(np.max(np.abs(noisy_control_points - control_points))),
                        }
                    )

        if progress_callback is not None and (
            (sample_index + 1) % cfg.progress_update_every_samples == 0 or sample_index + 1 == sample_count
        ):
            progress_callback(
                {
                    "event": "episode_progress",
                    "episode_uid": episode_uid,
                    "completed_samples": sample_index + 1,
                    "total_samples": sample_count,
                }
            )

    pd.DataFrame(sample_rows).to_parquet(output_path, index=False)
    if cfg.noise_enabled:
        pd.DataFrame(noise_rows).to_parquet(noise_output_path, index=False)

    if progress_callback is not None:
        progress_callback(
            {
                "event": "episode_complete",
                "episode_uid": episode_uid,
                "completed_samples": sample_count,
                "total_samples": sample_count,
            }
        )

    frame = pd.DataFrame(sample_rows)
    return {
        "episode_uid": episode_uid,
        "status": "processed",
        "num_samples": sample_count,
        "rank_deficient_count": int(frame["rank_deficient"].sum()) if len(frame) else 0,
        "duplicate_u_sample_count": int((frame["duplicate_u_count"] > 0).sum()) if len(frame) else 0,
        "max_condition_number": float(frame["condition_number"].max()) if len(frame) else math.nan,
        "min_sigma_min": float(frame["sigma_min"].min()) if len(frame) else math.nan,
        "max_forward_max_abs": float(frame["forward_max_abs"].max()) if len(frame) else math.nan,
        "max_cp_max_abs": float(frame["cp_max_abs"].max()) if len(frame) else math.nan,
        "max_dense_curve_max_abs_dim": float(frame["dense_curve_max_abs_dim"].max()) if len(frame) else math.nan,
        "metrics_path": str(output_path),
        "noise_metrics_path": str(noise_output_path) if cfg.noise_enabled else "",
        "identity_counts": dict(identity_counts),
    }


def process_episode_with_progress(episode_dir: Path, cfg: AnalysisConfig, progress_queue: Any) -> dict[str, Any]:
    worker_id = os.getpid()

    def callback(event: dict[str, Any]) -> None:
        progress_queue.put({"worker_id": worker_id, **event})

    return process_episode(episode_dir, cfg, callback)


class WorkerProgressRenderer:
    def __init__(self, worker_count: int) -> None:
        self.worker_slots: dict[int, int] = {}
        self.bars = [
            tqdm(total=1, desc=f"Worker {slot + 1}: idle", unit="sample", leave=False, dynamic_ncols=True, position=slot + 1)
            for slot in range(worker_count)
        ]

    def close(self) -> None:
        for bar in self.bars:
            bar.close()

    def handle_event(self, event: dict[str, Any]) -> None:
        worker_id = int(event["worker_id"])
        if worker_id not in self.worker_slots:
            self.worker_slots[worker_id] = len(self.worker_slots)
        slot = self.worker_slots[worker_id]
        if slot >= len(self.bars):
            return
        bar = self.bars[slot]
        event_type = str(event["event"])
        if event_type == "episode_start":
            total = max(1, int(event["total_samples"]))
            bar.reset(total=total)
            bar.set_description(f"Worker {slot + 1}: {event['episode_uid']}")
            bar.set_postfix(samples=0)
        elif event_type in {"episode_progress", "episode_complete"}:
            completed = int(event["completed_samples"])
            bar.n = min(completed, bar.total or completed)
            bar.set_postfix(samples=completed)
            bar.refresh()


def drain_progress(progress_queue: Any, renderer: WorkerProgressRenderer) -> None:
    while True:
        try:
            renderer.handle_event(progress_queue.get_nowait())
        except Empty:
            break


def process_all(cfg: AnalysisConfig, episode_dirs: list[Path]) -> list[dict[str, Any]]:
    if cfg.num_workers == 1:
        renderer = WorkerProgressRenderer(1)
        results = []
        try:
            overall = tqdm(episode_dirs, desc="Analyze episodes", unit="episode", dynamic_ncols=True)
            for episode_dir in overall:
                def callback(event: dict[str, Any]) -> None:
                    renderer.handle_event({"worker_id": os.getpid(), **event})

                results.append(process_episode(episode_dir, cfg, callback))
        finally:
            renderer.close()
        return results

    manager = Manager()
    progress_queue = manager.Queue()
    renderer = WorkerProgressRenderer(cfg.num_workers)
    results = []
    with ProcessPoolExecutor(max_workers=cfg.num_workers) as executor:
        pending = {executor.submit(process_episode_with_progress, episode_dir, cfg, progress_queue): episode_dir for episode_dir in episode_dirs}
        with tqdm(total=len(pending), desc="Analyze episodes", unit="episode", dynamic_ncols=True, position=0) as overall:
            try:
                while pending:
                    done, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    drain_progress(progress_queue, renderer)
                    for future in done:
                        episode_dir = pending.pop(future)
                        try:
                            results.append(future.result())
                        except Exception:
                            tqdm.write(f"Failed episode: {episode_dir.name}")
                            raise
                        overall.update(1)
                drain_progress(progress_queue, renderer)
            finally:
                renderer.close()
    return sorted(results, key=lambda row: row["episode_uid"])


def concat_metric_files(paths: list[Path], output_path: Path, desc: str) -> pd.DataFrame:
    frames = []
    for path in tqdm(paths, desc=desc, unit="file", dynamic_ncols=True):
        if path.exists():
            frames.append(pd.read_parquet(path))
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    frame.to_parquet(output_path, index=False)
    return frame


def summarize_metrics(sample_frame: pd.DataFrame, cfg: AnalysisConfig) -> list[dict[str, Any]]:
    rows = []
    metric_percentiles = {
        "condition_number": cfg.condition_number_percentiles,
        "sigma_min": cfg.sigma_min_percentiles,
    }
    metrics = [
        "condition_number",
        "sigma_min",
        "sigma_max",
        "min_sorted_u_spacing",
        "duplicate_u_count",
        "width_min",
        "width_max",
        "width_sum_error",
        "forward_mae",
        "forward_max_abs",
        "cp_mae",
        "cp_max_abs",
        "dense_curve_mae_65d",
        "dense_curve_max_abs_dim",
    ]
    for metric in tqdm(metrics, desc="Summarize exact reconstruction metrics", unit="metric", dynamic_ncols=True):
        if metric not in sample_frame:
            continue
        values = sample_frame[metric].to_numpy(dtype=np.float64)
        percentiles = metric_percentiles.get(metric, cfg.percentiles)
        rows.append({"metric": metric, **describe(values, percentiles)})
    return rows


def summarize_identity_counts(results: list[dict[str, Any]]) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    for result in results:
        counts.update(result.get("identity_counts", {}))
    rows = []
    totals_by_position: defaultdict[int, int] = defaultdict(int)
    for key, count in counts.items():
        position_text, _ = key.split("|", 1)
        totals_by_position[int(position_text)] += int(count)
    for key, count in sorted(counts.items(), key=lambda item: (int(item[0].split("|", 1)[0]), item[0].split("|", 1)[1])):
        position_text, label = key.split("|", 1)
        position = int(position_text)
        total = totals_by_position[position]
        rows.append(
            {
                "row_position": position,
                "point_label": label,
                "count": int(count),
                "proportion_at_position": float(count / total) if total else math.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_noise(noise_frame: pd.DataFrame, cfg: AnalysisConfig) -> list[dict[str, Any]]:
    if noise_frame.empty:
        return []
    rows = []
    metrics = ["dense_curve_mae_65d", "dense_curve_max_abs_dim", "cp_mae", "cp_max_abs"]
    groups = list(noise_frame.groupby("noise_std", sort=True))
    for noise_std, group in tqdm(groups, desc="Summarize noise amplification", unit="level", dynamic_ncols=True):
        for metric in metrics:
            rows.append(
                {
                    "noise_std": float(noise_std),
                    "metric": metric,
                    **describe(group[metric].to_numpy(dtype=np.float64), cfg.percentiles),
                }
            )
    return rows


def print_distribution(label: str, payload: dict[str, Any]) -> None:
    keys = ["count", "min", "max", "mean", "median", "std", "p50", "p95", "p99", "p99_9", "p99_99", "p100"]
    parts = []
    for key in keys:
        if key not in payload:
            continue
        value = payload[key]
        if isinstance(value, (int, np.integer)):
            parts.append(f"{key}={int(value)}")
        elif value is None or not math.isfinite(float(value)):
            parts.append(f"{key}=nan")
        else:
            parts.append(f"{key}={float(value):.6g}")
    print(f"{label}: {', '.join(parts)}")


def write_outputs(cfg: AnalysisConfig, results: list[dict[str, Any]]) -> None:
    episode_summary_frame = pd.DataFrame([{k: v for k, v in row.items() if k != "identity_counts"} for row in results])
    episode_summary_frame.to_csv(cfg.output_dir / "per_episode_bspline_representation_metrics.csv", index=False)

    metric_paths = [Path(row["metrics_path"]) for row in results]
    sample_frame = concat_metric_files(
        metric_paths,
        cfg.output_dir / "per_sample_bspline_representation_metrics.parquet",
        "Merge per-episode sample metrics",
    )
    metric_distribution_rows = summarize_metrics(sample_frame, cfg)
    pd.DataFrame(metric_distribution_rows).to_csv(cfg.output_dir / "bspline_representation_metric_distribution.csv", index=False)

    identity_frame = summarize_identity_counts(results)
    identity_frame.to_csv(cfg.output_dir / "sorted_point_identity_distribution.csv", index=False)

    noise_distribution_rows: list[dict[str, Any]] = []
    if cfg.noise_enabled:
        noise_paths = [Path(row["noise_metrics_path"]) for row in results if row.get("noise_metrics_path")]
        noise_frame = concat_metric_files(
            noise_paths,
            cfg.output_dir / "noise_amplification_per_sample.parquet",
            "Merge per-episode noise metrics",
        )
        noise_distribution_rows = summarize_noise(noise_frame, cfg)
        pd.DataFrame(noise_distribution_rows).to_csv(cfg.output_dir / "noise_amplification_distribution.csv", index=False)
    else:
        pd.DataFrame().to_csv(cfg.output_dir / "noise_amplification_distribution.csv", index=False)

    resolved = dict(cfg.raw)
    resolved["resolved_dataset_root"] = str(cfg.dataset_root)
    resolved["resolved_output_dir"] = str(cfg.output_dir)
    resolved["resolved_episode_metrics_dir"] = str(cfg.episode_metrics_dir)
    (cfg.output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    summary = {
        "dataset_root": str(cfg.dataset_root),
        "output_dir": str(cfg.output_dir),
        "episodes": int(len(results)),
        "samples": int(len(sample_frame)),
        "rank_deficient_count": int(sample_frame["rank_deficient"].sum()) if len(sample_frame) else 0,
        "duplicate_u_sample_count": int((sample_frame["duplicate_u_count"] > 0).sum()) if len(sample_frame) else 0,
        "metric_distribution": metric_distribution_rows,
        "noise_distribution": noise_distribution_rows,
    }
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")

    for row in metric_distribution_rows:
        if row["metric"] in {
            "condition_number",
            "sigma_min",
            "min_sorted_u_spacing",
            "forward_max_abs",
            "cp_max_abs",
            "dense_curve_max_abs_dim",
        }:
            print_distribution(str(row["metric"]), row)
    print(f"Rank-deficient samples: {summary['rank_deficient_count']}")
    print(f"Duplicate/colliding u samples: {summary['duplicate_u_sample_count']}")
    print(f"Wrote analysis outputs to {cfg.output_dir}")


def main() -> int:
    args = parse_args()
    cfg = load_config(args)
    ensure_output_dir(cfg)
    print(f"Dataset root       : {cfg.dataset_root}")
    print(f"Local target NPZ   : {cfg.local_target_npz_name}")
    print(f"Expected layout    : degree={cfg.degree} cps={cfg.expected_control_points} spans={cfg.expected_knot_spans}")
    print(f"Phase points       : {cfg.expected_control_points} Greville + mid spans {list(cfg.midpoint_spans_1based)}")
    print(f"Sort phase points  : {cfg.sort_phase_points}")
    print(f"Dense samples      : {cfg.dense_sample_count}")
    print(f"Noise analysis     : {cfg.noise_enabled}")
    print(f"Output dir         : {cfg.output_dir}")

    episode_dirs = list_episode_dirs(cfg)
    if not episode_dirs:
        raise FileNotFoundError(f"No episodes with {cfg.local_target_npz_name} found under {cfg.dataset_root}")
    print(f"Episodes planned   : {len(episode_dirs)}")

    results = process_all(cfg, episode_dirs)
    write_outputs(cfg, results)
    shutil.rmtree(cfg.scratch_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
