from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import uuid
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import BSpline
from tqdm.auto import tqdm


ProgressCallback = Callable[[dict[str, Any]], None]
DEFAULT_CONFIG = Path(__file__).with_name("config_create_bspline_point_action_targets.yaml")


@dataclass(frozen=True)
class GenerationConfig:
    dataset_root: Path
    episodes_subdir: str
    arrays_subdir: str
    num_workers: int
    max_episodes: int | None
    progress_update_every_samples: int
    local_target_npz_name: str
    local_target_index_name: str
    target_npz_name: str
    target_index_name: str
    use_compressed_npz: bool
    overwrite: bool
    skip_existing: bool
    degree: int
    expected_control_points: int
    expected_knot_spans: int
    action_dim: int
    midpoint_spans_1based: tuple[int, ...]
    sort_phase_points: bool
    width_logit_eps: float
    duplicate_tolerance: float
    rank_tolerance: float
    scratch_dir: Path
    raw: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 17-point B-spline local-delta action targets.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> GenerationConfig:
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    input_cfg = raw.get("input", {})
    rep_cfg = raw.get("representation", {})
    output_cfg = raw.get("output", {})

    dataset_root_value = args.dataset_root or raw.get("dataset_root")
    if dataset_root_value is None:
        raise ValueError("dataset_root is required in the config or --dataset-root.")

    expected_knot_spans = int(rep_cfg.get("expected_knot_spans", 10))
    midpoint_spans = tuple(int(value) for value in rep_cfg.get("midpoint_spans_1based", [1, 4, 7, 10]))
    if not midpoint_spans:
        raise ValueError("representation.midpoint_spans_1based must not be empty.")
    if any(span < 1 or span > expected_knot_spans for span in midpoint_spans):
        raise ValueError("Every midpoint span must be within [1, expected_knot_spans].")

    max_episodes_value = args.max_episodes if args.max_episodes is not None else raw.get("max_episodes")
    overwrite = bool(args.overwrite or output_cfg.get("overwrite", False))
    skip_existing = bool(output_cfg.get("skip_existing", True)) and not bool(args.no_skip_existing)
    scratch_dir = Path(dataset_root_value).expanduser().resolve() / ".bspline_point_target_scratch" / uuid.uuid4().hex

    return GenerationConfig(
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
        target_npz_name=str(output_cfg.get("target_npz_name", "local_delta_action_bspline_points_knotspans10.npz")),
        target_index_name=str(
            output_cfg.get("target_index_name", "local_delta_action_bspline_points_knotspans10_index.parquet")
        ),
        use_compressed_npz=bool(output_cfg.get("use_compressed_npz", False)),
        overwrite=overwrite,
        skip_existing=skip_existing,
        degree=int(rep_cfg.get("degree", 3)),
        expected_control_points=int(rep_cfg.get("expected_control_points", 13)),
        expected_knot_spans=expected_knot_spans,
        action_dim=int(rep_cfg.get("action_dim", 65)),
        midpoint_spans_1based=midpoint_spans,
        sort_phase_points=bool(rep_cfg.get("sort_phase_points", True)),
        width_logit_eps=float(rep_cfg.get("width_logit_eps", 1e-6)),
        duplicate_tolerance=float(rep_cfg.get("duplicate_tolerance", 1e-10)),
        rank_tolerance=float(rep_cfg.get("rank_tolerance", 1e-10)),
        scratch_dir=scratch_dir,
        raw=raw,
    )


def list_episode_dirs(cfg: GenerationConfig) -> list[Path]:
    episode_root = cfg.dataset_root / cfg.episodes_subdir
    if not episode_root.exists():
        raise FileNotFoundError(f"Episode root not found: {episode_root}")
    episodes = []
    for episode_dir in sorted(path for path in episode_root.iterdir() if path.is_dir()):
        if (episode_dir / cfg.arrays_subdir / cfg.local_target_npz_name).exists():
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


def basis_matrix(knots: np.ndarray, degree: int, u_values: np.ndarray) -> np.ndarray:
    control_count = int(knots.size - degree - 1)
    identity = np.eye(control_count, dtype=np.float64)
    return np.asarray(BSpline(knots, identity, degree)(u_values), dtype=np.float64)


def make_phase_candidates(
    knots: np.ndarray,
    degree: int,
    midpoint_spans_1based: tuple[int, ...],
) -> tuple[np.ndarray, list[str], np.ndarray]:
    control_count = int(knots.size - degree - 1)
    greville = np.asarray(
        [float(np.mean(knots[index + 1 : index + degree + 1])) for index in range(control_count)],
        dtype=np.float64,
    )
    labels = [f"greville_{index:02d}" for index in range(control_count)]
    kind_index = list(range(control_count))

    boundaries = np.unique(knots)
    midpoints = []
    for midpoint_position, span in enumerate(midpoint_spans_1based):
        span_index = span - 1
        midpoints.append(float(0.5 * (boundaries[span_index] + boundaries[span_index + 1])))
        labels.append(f"mid_span_{span:02d}")
        kind_index.append(control_count + midpoint_position)

    return (
        np.concatenate([greville, np.asarray(midpoints, dtype=np.float64)]),
        labels,
        np.asarray(kind_index, dtype=np.int16),
    )


def sorted_phase_candidates(
    knots: np.ndarray,
    degree: int,
    midpoint_spans_1based: tuple[int, ...],
    sort_phase_points: bool,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    candidates, labels, kind_index = make_phase_candidates(knots, degree, midpoint_spans_1based)
    if sort_phase_points:
        order = np.argsort(candidates, kind="mergesort")
    else:
        order = np.arange(candidates.size, dtype=np.int64)
    return candidates[order], [labels[int(index)] for index in order], kind_index[order], order


def centered_width_logits(widths: np.ndarray, eps: float) -> np.ndarray:
    if eps <= 0.0:
        raise ValueError("width_logit_eps must be positive.")
    logits = np.log(np.asarray(widths, dtype=np.float64) + eps)
    return logits - np.mean(logits)


def load_index_frame(index_path: Path, sample_count: int) -> pd.DataFrame:
    if index_path.exists():
        frame = pd.read_parquet(index_path).reset_index(drop=True)
    else:
        frame = pd.DataFrame({"npz_sample_index": np.arange(sample_count, dtype=np.int64)})

    if "npz_sample_index" not in frame.columns:
        frame = frame.copy()
        frame["npz_sample_index"] = np.arange(len(frame), dtype=np.int64)
    else:
        frame = frame.sort_values("npz_sample_index", kind="mergesort").reset_index(drop=True)

    if len(frame) != sample_count:
        raise ValueError(f"{index_path}: index rows {len(frame)} != target sample count {sample_count}.")
    expected_indices = np.arange(sample_count, dtype=np.int64)
    actual_indices = frame["npz_sample_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(actual_indices, expected_indices):
        raise ValueError(
            f"{index_path}: npz_sample_index must cover [0, {sample_count - 1}] exactly in source sample order."
        )
    return frame


def write_npz(path: Path, *, compressed: bool, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp-{uuid.uuid4().hex}{path.suffix}")
    try:
        if compressed:
            np.savez_compressed(tmp_path, **arrays)
        else:
            np.savez(tmp_path, **arrays)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp-{uuid.uuid4().hex}{path.suffix}")
    try:
        frame.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def process_episode(
    episode_dir: Path,
    cfg: GenerationConfig,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    episode_uid = episode_dir.name
    arrays_dir = episode_dir / cfg.arrays_subdir
    source_npz_path = arrays_dir / cfg.local_target_npz_name
    source_index_path = arrays_dir / cfg.local_target_index_name
    target_npz_path = arrays_dir / cfg.target_npz_name
    target_index_path = arrays_dir / cfg.target_index_name

    if target_npz_path.exists() or target_index_path.exists():
        if cfg.overwrite:
            target_npz_path.unlink(missing_ok=True)
            target_index_path.unlink(missing_ok=True)
        elif cfg.skip_existing and target_npz_path.exists() and target_index_path.exists():
            return {
                "episode_uid": episode_uid,
                "status": "skipped_existing",
                "num_samples": -1,
                "target_npz_path": str(target_npz_path),
                "target_index_path": str(target_index_path),
            }
        else:
            raise FileExistsError(
                f"{episode_uid}: target output exists; use --overwrite or enable output.skip_existing. "
                f"NPZ={target_npz_path.exists()} index={target_index_path.exists()}"
            )

    with np.load(source_npz_path, allow_pickle=False) as payload:
        required = {"coefficients", "coefficient_offsets", "local_knots", "local_knot_offsets", "local_degree"}
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"{episode_uid}: {source_npz_path.name} lacks keys {missing}")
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

    point_count = cfg.expected_control_points + len(cfg.midpoint_spans_1based)
    points_out = np.empty((sample_count, point_count, cfg.action_dim), dtype=np.float32)
    widths_out = np.empty((sample_count, cfg.expected_knot_spans), dtype=np.float32)
    width_logits_out = np.empty((sample_count, cfg.expected_knot_spans), dtype=np.float32)
    u_values_out = np.empty((sample_count, point_count), dtype=np.float32)
    phase_kind_index_out = np.empty((sample_count, point_count), dtype=np.int16)
    phase_sort_order_out = np.empty((sample_count, point_count), dtype=np.int16)
    condition_number_out = np.empty((sample_count,), dtype=np.float32)
    sigma_min_out = np.empty((sample_count,), dtype=np.float32)
    rank_out = np.empty((sample_count,), dtype=np.int16)
    duplicate_u_count_out = np.empty((sample_count,), dtype=np.int16)
    width_sum_error_out = np.empty((sample_count,), dtype=np.float32)
    min_width_out = np.empty((sample_count,), dtype=np.float32)
    max_width_out = np.empty((sample_count,), dtype=np.float32)

    identity_counts: Counter[str] = Counter()
    rank_deficient_count = 0
    duplicate_u_sample_count = 0

    if progress_callback is not None:
        progress_callback({"event": "episode_start", "episode_uid": episode_uid, "total_samples": sample_count})

    for sample_index in range(sample_count):
        coeff_start, coeff_end = coefficient_offsets[sample_index : sample_index + 2]
        knot_start, knot_end = local_knot_offsets[sample_index : sample_index + 2]
        control_points = coefficients[coeff_start:coeff_end]
        knots = local_knots[knot_start:knot_end]

        if control_points.shape != (cfg.expected_control_points, cfg.action_dim):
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

        u_sorted, sorted_labels, phase_kind_index, phase_sort_order = sorted_phase_candidates(
            knots, degree, cfg.midpoint_spans_1based, cfg.sort_phase_points
        )
        basis = basis_matrix(knots, degree, u_sorted)
        singular_values = np.linalg.svd(basis, compute_uv=False)
        sigma_max = float(np.max(singular_values))
        sigma_min = float(np.min(singular_values))
        rank = int(np.linalg.matrix_rank(basis, tol=cfg.rank_tolerance))
        condition_number = float(sigma_max / sigma_min) if sigma_min > 0.0 else math.inf
        u_diffs = np.diff(np.sort(u_sorted, kind="mergesort"))
        duplicate_u_count = int(np.sum(u_diffs <= cfg.duplicate_tolerance))

        if rank < cfg.expected_control_points:
            rank_deficient_count += 1
        if duplicate_u_count > 0:
            duplicate_u_sample_count += 1
        for position, label in enumerate(sorted_labels):
            identity_counts[f"{position}|{label}"] += 1

        spline = BSpline(knots, control_points, degree)
        points = np.asarray(spline(u_sorted), dtype=np.float64)
        logits = centered_width_logits(widths, cfg.width_logit_eps)

        points_out[sample_index] = points.astype(np.float32)
        widths_out[sample_index] = widths.astype(np.float32)
        width_logits_out[sample_index] = logits.astype(np.float32)
        u_values_out[sample_index] = u_sorted.astype(np.float32)
        phase_kind_index_out[sample_index] = phase_kind_index
        phase_sort_order_out[sample_index] = phase_sort_order.astype(np.int16)
        condition_number_out[sample_index] = np.float32(condition_number)
        sigma_min_out[sample_index] = np.float32(sigma_min)
        rank_out[sample_index] = np.int16(rank)
        duplicate_u_count_out[sample_index] = np.int16(duplicate_u_count)
        width_sum_error_out[sample_index] = np.float32(abs(float(np.sum(widths)) - 1.0))
        min_width_out[sample_index] = np.float32(float(np.min(widths)))
        max_width_out[sample_index] = np.float32(float(np.max(widths)))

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

    source_index = load_index_frame(source_index_path, sample_count)
    target_index = source_index.copy()
    target_index["source_local_target_npz_name"] = cfg.local_target_npz_name
    target_index["source_local_target_npz_sample_index"] = source_index["npz_sample_index"].to_numpy(dtype=np.int64)
    target_index["npz_sample_index"] = np.arange(sample_count, dtype=np.int64)
    target_index["num_phase_points"] = int(point_count)
    target_index["num_knot_spans"] = int(cfg.expected_knot_spans)
    target_index["degree"] = int(degree)
    target_index["condition_number"] = condition_number_out.astype(np.float32)
    target_index["sigma_min"] = sigma_min_out.astype(np.float32)
    target_index["rank"] = rank_out.astype(np.int16)
    target_index["duplicate_u_count"] = duplicate_u_count_out.astype(np.int16)
    target_index["width_sum_error"] = width_sum_error_out.astype(np.float32)
    target_index["min_width"] = min_width_out.astype(np.float32)
    target_index["max_width"] = max_width_out.astype(np.float32)

    if sample_ids is None:
        sample_ids_out = target_index.get("sample_id", pd.Series(np.arange(sample_count, dtype=np.int64))).to_numpy(dtype=np.int64)
    else:
        sample_ids_out = sample_ids.astype(np.int64)

    phase_point_kind_names = np.asarray(
        [f"greville_{index:02d}" for index in range(cfg.expected_control_points)]
        + [f"mid_span_{span:02d}" for span in cfg.midpoint_spans_1based],
        dtype="<U32",
    )
    if progress_callback is not None:
        progress_callback(
            {
                "event": "episode_write_start",
                "episode_uid": episode_uid,
                "completed_samples": sample_count,
                "total_samples": sample_count,
                "target": target_npz_path.name,
            }
        )

    write_npz(
        target_npz_path,
        compressed=cfg.use_compressed_npz,
        arrays={
            "points": points_out,
            "widths": widths_out,
            "width_logits": width_logits_out,
            "u_values": u_values_out,
            "phase_point_kind_index": phase_kind_index_out,
            "phase_sort_order": phase_sort_order_out,
            "condition_number": condition_number_out,
            "sigma_min": sigma_min_out,
            "rank": rank_out,
            "duplicate_u_count": duplicate_u_count_out,
            "width_sum_error": width_sum_error_out,
            "min_width": min_width_out,
            "max_width": max_width_out,
            "sample_ids": sample_ids_out.astype(np.int64),
            "local_degree": np.asarray(degree, dtype=np.int64),
            "expected_control_points": np.asarray(cfg.expected_control_points, dtype=np.int64),
            "expected_knot_spans": np.asarray(cfg.expected_knot_spans, dtype=np.int64),
            "action_dim": np.asarray(cfg.action_dim, dtype=np.int64),
            "midpoint_spans_1based": np.asarray(cfg.midpoint_spans_1based, dtype=np.int64),
            "width_logit_eps": np.asarray(cfg.width_logit_eps, dtype=np.float64),
            "sort_phase_points": np.asarray(cfg.sort_phase_points, dtype=np.bool_),
            "phase_point_kind_names": phase_point_kind_names,
        },
    )
    if progress_callback is not None:
        progress_callback(
            {
                "event": "episode_write_progress",
                "episode_uid": episode_uid,
                "completed_samples": sample_count,
                "total_samples": sample_count,
                "target": target_index_path.name,
            }
        )
    write_parquet(target_index_path, target_index)

    if progress_callback is not None:
        progress_callback(
            {
                "event": "episode_complete",
                "episode_uid": episode_uid,
                "completed_samples": sample_count,
                "total_samples": sample_count,
            }
        )

    return {
        "episode_uid": episode_uid,
        "status": "processed",
        "num_samples": sample_count,
        "target_npz_path": str(target_npz_path),
        "target_index_path": str(target_index_path),
        "rank_deficient_count": int(rank_deficient_count),
        "duplicate_u_sample_count": int(duplicate_u_sample_count),
        "max_condition_number": float(np.max(condition_number_out)) if sample_count else math.nan,
        "min_sigma_min": float(np.min(sigma_min_out)) if sample_count else math.nan,
        "min_width": float(np.min(min_width_out)) if sample_count else math.nan,
        "max_width": float(np.max(max_width_out)) if sample_count else math.nan,
        "max_width_sum_error": float(np.max(width_sum_error_out)) if sample_count else math.nan,
        "identity_counts": dict(identity_counts),
    }


def process_episode_with_progress(episode_dir: Path, cfg: GenerationConfig, progress_queue: Any) -> dict[str, Any]:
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
        elif event_type == "episode_write_start":
            completed = int(event["completed_samples"])
            bar.n = min(completed, bar.total or completed)
            bar.set_description(f"Worker {slot + 1}: writing {event['target']}")
            bar.set_postfix(samples=completed)
            bar.refresh()
        elif event_type == "episode_write_progress":
            completed = int(event["completed_samples"])
            bar.n = min(completed, bar.total or completed)
            bar.set_description(f"Worker {slot + 1}: writing {event['target']}")
            bar.set_postfix(samples=completed)
            bar.refresh()


def drain_progress(progress_queue: Any, renderer: WorkerProgressRenderer) -> None:
    while True:
        try:
            renderer.handle_event(progress_queue.get_nowait())
        except Empty:
            break


def process_all(cfg: GenerationConfig, episode_dirs: list[Path]) -> list[dict[str, Any]]:
    if cfg.num_workers == 1:
        renderer = WorkerProgressRenderer(1)
        results = []
        try:
            for episode_dir in tqdm(episode_dirs, desc="Generate episodes", unit="episode", dynamic_ncols=True):
                def callback(event: dict[str, Any]) -> None:
                    renderer.handle_event({"worker_id": os.getpid(), **event})

                results.append(process_episode(episode_dir, cfg, callback))
        finally:
            renderer.close()
        return results

    from multiprocessing import Manager

    manager = Manager()
    progress_queue = manager.Queue()
    renderer = WorkerProgressRenderer(cfg.num_workers)
    results = []
    with ProcessPoolExecutor(max_workers=cfg.num_workers) as executor:
        pending = {executor.submit(process_episode_with_progress, episode_dir, cfg, progress_queue): episode_dir for episode_dir in episode_dirs}
        with tqdm(total=len(pending), desc="Generate episodes", unit="episode", dynamic_ncols=True, position=0) as overall:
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


def write_run_summary(cfg: GenerationConfig, results: list[dict[str, Any]]) -> None:
    output_root = cfg.dataset_root / "metadata" / "bspline_point_action_target_generation"
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    summary_path = output_root / f"summary_{run_id}.json"
    csv_path = output_root / f"per_episode_{run_id}.csv"

    frame = pd.DataFrame([{k: v for k, v in row.items() if k != "identity_counts"} for row in results])
    frame.to_csv(csv_path, index=False)
    processed = frame[frame["status"] == "processed"] if "status" in frame else frame

    summary = {
        "dataset_root": str(cfg.dataset_root),
        "source_npz_name": cfg.local_target_npz_name,
        "target_npz_name": cfg.target_npz_name,
        "target_index_name": cfg.target_index_name,
        "episodes": int(len(results)),
        "processed_episodes": int((frame["status"] == "processed").sum()) if "status" in frame else int(len(results)),
        "skipped_existing_episodes": int((frame["status"] == "skipped_existing").sum()) if "status" in frame else 0,
        "known_samples": int(frame.loc[frame["num_samples"] >= 0, "num_samples"].sum()) if "num_samples" in frame else 0,
        "rank_deficient_count": int(processed.get("rank_deficient_count", pd.Series(dtype=np.int64)).sum()),
        "duplicate_u_sample_count": int(processed.get("duplicate_u_sample_count", pd.Series(dtype=np.int64)).sum()),
        "max_condition_number": float(processed["max_condition_number"].max()) if "max_condition_number" in processed and len(processed) else math.nan,
        "min_sigma_min": float(processed["min_sigma_min"].min()) if "min_sigma_min" in processed and len(processed) else math.nan,
        "min_width": float(processed["min_width"].min()) if "min_width" in processed and len(processed) else math.nan,
        "max_width": float(processed["max_width"].max()) if "max_width" in processed and len(processed) else math.nan,
        "max_width_sum_error": float(processed["max_width_sum_error"].max()) if "max_width_sum_error" in processed and len(processed) else math.nan,
        "config": asdict(cfg) | {
            "dataset_root": str(cfg.dataset_root),
            "scratch_dir": str(cfg.scratch_dir),
            "raw": cfg.raw,
        },
        "per_episode_csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")

    print(f"Run summary         : {summary_path}")
    print(f"Per-episode summary: {csv_path}")
    print(f"Processed episodes : {summary['processed_episodes']}")
    print(f"Skipped episodes   : {summary['skipped_existing_episodes']}")
    print(f"Known samples      : {summary['known_samples']}")
    print(f"Rank deficient     : {summary['rank_deficient_count']}")
    print(f"Duplicate u samples: {summary['duplicate_u_sample_count']}")
    print(f"Condition max      : {summary['max_condition_number']:.6g}")
    print(f"Sigma min          : {summary['min_sigma_min']:.6g}")
    print(f"Width min/max      : {summary['min_width']:.6g} / {summary['max_width']:.6g}")
    print(f"Max width sum err  : {summary['max_width_sum_error']:.6g}")


def main() -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    args = parse_args()
    cfg = load_config(args)

    print("B-spline point action target generation")
    print(f"  dataset_root      : {cfg.dataset_root}")
    print(f"  input npz         : {cfg.local_target_npz_name}")
    print(f"  input index       : {cfg.local_target_index_name}")
    print(f"  output npz        : {cfg.target_npz_name}")
    print(f"  output index      : {cfg.target_index_name}")
    print(f"  workers           : {cfg.num_workers}")
    print(f"  expected layout   : degree={cfg.degree} cps={cfg.expected_control_points} spans={cfg.expected_knot_spans}")
    print(f"  phase points      : {cfg.expected_control_points} Greville + mid spans {list(cfg.midpoint_spans_1based)}")
    print(f"  sort phase points : {cfg.sort_phase_points}")
    print(f"  overwrite         : {cfg.overwrite}")
    print(f"  skip_existing     : {cfg.skip_existing}")

    episode_dirs = list_episode_dirs(cfg)
    if not episode_dirs:
        raise FileNotFoundError(f"No episodes with {cfg.local_target_npz_name} found under {cfg.dataset_root}")
    print(f"  episodes planned  : {len(episode_dirs)}")

    cfg.scratch_dir.mkdir(parents=True, exist_ok=True)
    try:
        results = process_all(cfg, episode_dirs)
        write_run_summary(cfg, results)
    finally:
        shutil.rmtree(cfg.scratch_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
