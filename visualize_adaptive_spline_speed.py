"""Render normal and knot-compressed videos from fitted reached-state splines.

This is intentionally separate from ``create_global_reached_state_splines.py``.
It reads that script's existing output, using the selected internal-knot frame
indices as adaptive-video anchors; it never refits a spline.

One adaptive output frame is emitted for every consecutive anchor pair.  At a
fixed output FPS, the local speed is the source-time gap covered by that pair
divided by one output-frame duration.  With uniform source timing and output
FPS equal to source FPS, frame anchors 10 -> 14 therefore display as 4.0x.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tqdm.auto import tqdm

try:
    import cv2
except ImportError as exc:  # pragma: no cover - exercised only without optional dependency
    raise SystemExit(
        "OpenCV is required for video rendering. Install dependencies with "
        "`pip install -r requirements.txt`."
    ) from exc


DEFAULT_CONFIG = Path(__file__).with_name("config_adaptive_spline_speed_visualization.yaml")


@dataclass(frozen=True)
class Config:
    spline_output_dir: Path
    source_dataset_root: Path
    output_dir: Path
    episodes_subdir: str
    arrays_subdir: str
    episode_uids: tuple[str, ...]
    spline_npz_name: str
    video_relative_path: Path
    output_fps: str | float
    codec: str
    save_normal_video: bool
    save_adaptive_video: bool
    save_inverse_video: bool
    save_timeline: bool
    normal_video_name: str
    adaptive_video_name: str
    inverse_video_name: str
    anchor_mapping_name: str
    summary_name: str
    timeline_name: str
    include_endpoints: bool
    inverse_base_speed: str | float
    inverse_base_speed_tolerance_x: float
    inverse_compressed_segment_speed_x: float
    overwrite: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--episode",
        action="append",
        default=None,
        help="Episode UID to render. Repeat to override the config's episodes list.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing configured outputs.")
    return parser.parse_args()


def discover_episode_uids(
    spline_output_dir: Path,
    episodes_subdir: str,
    arrays_subdir: str,
    spline_npz_name: str,
) -> tuple[str, ...]:
    """Find every episode that has the configured fitted-spline output."""
    episode_root = spline_output_dir / episodes_subdir
    if not episode_root.is_dir():
        raise FileNotFoundError(f"Spline episode directory not found: {episode_root}")
    episode_uids = tuple(
        sorted(
            episode_dir.name
            for episode_dir in episode_root.iterdir()
            if episode_dir.is_dir() and (episode_dir / arrays_subdir / spline_npz_name).is_file()
        )
    )
    if not episode_uids:
        raise FileNotFoundError(
            f"No episode spline files named {spline_npz_name!r} found under {episode_root}."
        )
    return episode_uids


def load_config(config_path: Path, args: argparse.Namespace) -> Config:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    paths = raw.get("paths", {})
    render = raw.get("render", {})
    output = raw.get("output", {})
    anchors = raw.get("anchors", {})
    inverse = raw.get("inverse", {})
    spline_output_dir = Path(paths["spline_output_dir"])
    episodes_subdir = str(paths.get("episodes_subdir", "episodes"))
    arrays_subdir = str(paths.get("arrays_subdir", "arrays"))
    spline_npz_name = str(paths.get("spline_npz_name", "global_reached_state_spline.npz"))
    episode_selection = args.episode if args.episode is not None else raw.get("episodes", [])
    select_all = episode_selection == "all" or (
        isinstance(episode_selection, list)
        and len(episode_selection) == 1
        and str(episode_selection[0]).casefold() == "all"
    )
    if select_all:
        episode_uids = discover_episode_uids(
            spline_output_dir,
            episodes_subdir,
            arrays_subdir,
            spline_npz_name,
        )
    else:
        episode_uids = tuple(episode_selection)
    if not episode_uids:
        raise ValueError("Configure at least one episode under `episodes`, set `episodes: all`, or pass --episode.")

    output_fps: str | float = render.get("output_fps", "source")
    if output_fps != "source":
        output_fps = float(output_fps)
        if output_fps <= 0:
            raise ValueError("render.output_fps must be `source` or a positive number.")

    codec = str(render.get("codec", "mp4v"))
    if len(codec) != 4:
        raise ValueError("render.codec must contain exactly four characters, for example `mp4v`.")

    inverse_base_speed: str | float = inverse.get("base_segment_speed_x", "adaptive_average")
    if inverse_base_speed != "adaptive_average":
        inverse_base_speed = float(inverse_base_speed)
        if inverse_base_speed <= 0:
            raise ValueError("inverse.base_segment_speed_x must be `adaptive_average` or a positive number.")
    inverse_base_speed_tolerance_x = float(inverse.get("base_speed_tolerance_x", 0.05))
    inverse_compressed_segment_speed_x = float(inverse.get("compressed_segment_speed_x", 1.0))
    if inverse_base_speed_tolerance_x < 0 or inverse_compressed_segment_speed_x <= 0:
        raise ValueError("Inverse speed tolerance must be non-negative and compressed_segment_speed_x must be positive.")

    return Config(
        spline_output_dir=spline_output_dir,
        source_dataset_root=Path(paths["source_dataset_root"]),
        output_dir=Path(paths["output_dir"]),
        episodes_subdir=episodes_subdir,
        arrays_subdir=arrays_subdir,
        episode_uids=episode_uids,
        spline_npz_name=spline_npz_name,
        video_relative_path=Path(render.get("video_relative_path", "videos/head_left.mp4")),
        output_fps=output_fps,
        codec=codec,
        save_normal_video=bool(output.get("save_normal_video", True)),
        save_adaptive_video=bool(output.get("save_adaptive_video", True)),
        save_inverse_video=bool(output.get("save_inverse_video", True)),
        save_timeline=bool(output.get("save_timeline", True)),
        normal_video_name=str(output.get("normal_video_name", "normal_1x.mp4")),
        adaptive_video_name=str(output.get("adaptive_video_name", "adaptive_knot_speed.mp4")),
        inverse_video_name=str(output.get("inverse_video_name", "inverse_complement_speed.mp4")),
        anchor_mapping_name=str(output.get("anchor_mapping_name", "anchor_mapping.csv")),
        summary_name=str(output.get("summary_name", "summary.json")),
        timeline_name=str(output.get("timeline_name", "knot_speed_timeline.png")),
        include_endpoints=bool(anchors.get("include_episode_endpoints", True)),
        inverse_base_speed=inverse_base_speed,
        inverse_base_speed_tolerance_x=inverse_base_speed_tolerance_x,
        inverse_compressed_segment_speed_x=inverse_compressed_segment_speed_x,
        overwrite=bool(output.get("overwrite", False) or args.overwrite),
    )


def paths_for_episode(episode_uid: str, cfg: Config) -> tuple[Path, Path, Path]:
    spline_path = cfg.spline_output_dir / cfg.episodes_subdir / episode_uid / cfg.arrays_subdir / cfg.spline_npz_name
    source_episode_dir = cfg.source_dataset_root / cfg.episodes_subdir / episode_uid
    video_path = source_episode_dir / cfg.video_relative_path
    return spline_path, source_episode_dir, video_path


def load_anchors(spline_path: Path, include_endpoints: bool) -> tuple[np.ndarray, np.ndarray | None, int]:
    with np.load(spline_path, allow_pickle=False) as data:
        required = {"frame_indices", "internal_knot_frame_indices"}
        missing = sorted(required.difference(data.files))
        if missing:
            raise KeyError(f"{spline_path}: missing keys {missing}")
        frame_indices = np.asarray(data["frame_indices"], dtype=np.int64)
        internal = np.asarray(data["internal_knot_frame_indices"], dtype=np.int64)
        timestamps = np.asarray(data["timestamps"], dtype=np.float64) if "timestamps" in data.files else None

    if frame_indices.ndim != 1 or len(frame_indices) < 2:
        raise ValueError(f"{spline_path}: frame_indices must contain at least two frames.")
    if not np.array_equal(frame_indices, np.arange(len(frame_indices), dtype=np.int64)):
        raise ValueError(
            f"{spline_path}: this visualizer currently requires contiguous zero-based frame_indices."
        )
    if timestamps is not None and (timestamps.ndim != 1 or len(timestamps) != len(frame_indices)):
        raise ValueError(f"{spline_path}: timestamps must have the same length as frame_indices.")

    anchors = internal[(internal > 0) & (internal < len(frame_indices) - 1)]
    if include_endpoints:
        anchors = np.concatenate(([0], anchors, [len(frame_indices) - 1]))
    anchors = np.unique(anchors)
    if len(anchors) < 2:
        raise ValueError(f"{spline_path}: need at least two unique anchor frames.")
    return anchors.astype(np.int64), timestamps, len(frame_indices)


def resolve_output_fps(cap: Any, configured_fps: str | float) -> float:
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Video reports an invalid FPS; set a valid source video before rendering.")
    return source_fps if configured_fps == "source" else float(configured_fps)


def make_speed_rows(
    anchors: np.ndarray,
    timestamps: np.ndarray | None,
    source_fps: float,
    output_fps: float,
) -> list[dict[str, float | int | None]]:
    rows: list[dict[str, float | int | None]] = []
    output_interval_seconds = 1.0 / output_fps
    for anchor_index, frame_index in enumerate(anchors):
        is_last = anchor_index == len(anchors) - 1
        next_frame = None if is_last else int(anchors[anchor_index + 1])
        timestamp = float(timestamps[frame_index]) if timestamps is not None else None
        next_timestamp = float(timestamps[next_frame]) if timestamps is not None and next_frame is not None else None
        source_intervals = None if next_frame is None else next_frame - int(frame_index)
        source_duration = None
        if next_frame is not None:
            source_duration = (
                next_timestamp - timestamp if timestamps is not None else source_intervals / source_fps
            )
            if source_duration <= 0:
                raise ValueError(f"Non-positive source duration between anchor frames {frame_index} and {next_frame}.")
        speed = None if source_duration is None else source_duration / output_interval_seconds
        rows.append(
            {
                "anchor_index": anchor_index,
                "source_frame_index": int(frame_index),
                "source_timestamp_seconds": timestamp,
                "next_source_frame_index": next_frame,
                "next_source_timestamp_seconds": next_timestamp,
                "source_frame_intervals": source_intervals,
                "source_duration_seconds": source_duration,
                "output_step_duration_seconds": output_interval_seconds if next_frame is not None else None,
                "local_speed_x": speed,
            }
        )
    return rows


def marker_label(row: dict[str, float | int | None], fallback_speed: float) -> str:
    speed = row["local_speed_x"]
    return f"{float(speed if speed is not None else fallback_speed):.1f}x"


def nearest_frame_indices(source_times: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    right = np.searchsorted(source_times, target_times, side="left")
    right = np.clip(right, 0, len(source_times) - 1)
    left = np.clip(right - 1, 0, len(source_times) - 1)
    use_left = np.abs(target_times - source_times[left]) <= np.abs(source_times[right] - target_times)
    return np.where(use_left, left, right).astype(np.int64)


def make_inverse_samples(
    rows: list[dict[str, float | int | None]],
    timestamps: np.ndarray | None,
    num_source_frames: int,
    source_fps: float,
    output_fps: float,
    base_speed: str | float,
    base_speed_tolerance_x: float,
    compressed_segment_speed_x: float,
) -> tuple[list[dict[str, float | int]], dict[str, float | int]]:
    """Build a constant-FPS sampling schedule for the complementary speed map.

    A source segment whose adaptive speed is approximately 1x is sped up by
    the episode-average adaptive speed (or an explicit configured replacement).
    Every already-compressed segment plays back at ``compressed_segment_speed_x``.
    Cumulative timing avoids rounding each short segment independently.
    """
    segment_rows = rows[:-1]
    adaptive_speeds = np.asarray([float(row["local_speed_x"]) for row in segment_rows], dtype=np.float64)
    adaptive_average_speed = float(np.mean(adaptive_speeds))
    base_segment_speed = adaptive_average_speed if base_speed == "adaptive_average" else float(base_speed)
    inverse_speeds = np.where(
        np.abs(adaptive_speeds - 1.0) <= base_speed_tolerance_x,
        base_segment_speed,
        compressed_segment_speed_x,
    )
    source_times = (
        np.asarray(timestamps, dtype=np.float64)
        if timestamps is not None
        else np.arange(num_source_frames, dtype=np.float64) / source_fps
    )
    source_durations = np.asarray([float(row["source_duration_seconds"]) for row in segment_rows], dtype=np.float64)
    inverse_durations = source_durations / inverse_speeds
    output_boundaries = np.concatenate(([0.0], np.cumsum(inverse_durations)))
    inverse_duration = float(output_boundaries[-1])
    sample_times = np.arange(0.0, inverse_duration, 1.0 / output_fps, dtype=np.float64)
    if len(sample_times) == 0 or not np.isclose(sample_times[-1], inverse_duration):
        sample_times = np.append(sample_times, inverse_duration)
    segment_indices = np.searchsorted(output_boundaries, sample_times, side="right") - 1
    segment_indices = np.clip(segment_indices, 0, len(segment_rows) - 1)
    segment_offsets = sample_times - output_boundaries[segment_indices]
    source_segment_starts = np.asarray(
        [source_times[int(row["source_frame_index"])] for row in segment_rows], dtype=np.float64
    )
    source_time_samples = source_segment_starts[segment_indices] + segment_offsets * inverse_speeds[segment_indices]
    source_time_samples[-1] = source_times[-1]
    source_frame_samples = nearest_frame_indices(source_times, source_time_samples)
    samples = [
        {
            "source_frame_index": int(source_frame),
            "inverse_speed_x": float(inverse_speeds[segment_index]),
            "segment_index": int(segment_index),
        }
        for source_frame, segment_index in zip(source_frame_samples, segment_indices, strict=True)
    ]
    base_interval_count = int(np.count_nonzero(np.abs(adaptive_speeds - 1.0) <= base_speed_tolerance_x))
    source_duration = float(source_times[-1] - source_times[0])
    return samples, {
        "inverse_target_base_speed_x": base_segment_speed,
        "inverse_base_interval_count": base_interval_count,
        "inverse_restored_interval_count": int(len(segment_rows) - base_interval_count),
        "inverse_duration_seconds": inverse_duration,
        "inverse_overall_speed_x": source_duration / inverse_duration,
    }


def add_speed_marker(frame: np.ndarray, title: str, speed_label: str) -> np.ndarray:
    result = frame.copy()
    height, width = result.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    title_scale = max(0.45, min(0.8, width / 1200.0))
    speed_scale = max(0.6, min(1.15, width / 850.0))
    margin = max(12, width // 80)
    title_size, _ = cv2.getTextSize(title, font, title_scale, 1)
    speed_size, _ = cv2.getTextSize(speed_label, font, speed_scale, 2)
    box_width = max(title_size[0], speed_size[0]) + margin * 2
    box_height = title_size[1] + speed_size[1] + margin * 3
    x0 = width - box_width - margin
    y0 = margin
    cv2.rectangle(result, (x0, y0), (width - margin, y0 + box_height), (20, 20, 20), thickness=-1)
    cv2.putText(result, title, (x0 + margin, y0 + margin + title_size[1]), font, title_scale, (225, 225, 225), 1, cv2.LINE_AA)
    cv2.putText(
        result,
        speed_label,
        (x0 + margin, y0 + margin * 2 + title_size[1] + speed_size[1]),
        font,
        speed_scale,
        (80, 220, 255),
        2,
        cv2.LINE_AA,
    )
    return result


def write_timeline(path: Path, num_source_frames: int, rows: list[dict[str, float | int | None]]) -> None:
    width, height, pad = 1600, 300, 90
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    y = 150
    cv2.line(canvas, (pad, y), (width - pad, y), (70, 70, 70), 2)
    cv2.putText(canvas, "Source frame timeline and adaptive knot anchors", (pad, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"0", (pad - 10, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{num_source_frames - 1}", (width - pad - 24, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1, cv2.LINE_AA)
    for row in rows[:-1]:
        frame = int(row["source_frame_index"])
        next_frame = int(row["next_source_frame_index"])
        x = int(round(pad + (width - 2 * pad) * frame / max(1, num_source_frames - 1)))
        x_next = int(round(pad + (width - 2 * pad) * next_frame / max(1, num_source_frames - 1)))
        speed = row["local_speed_x"]
        speed_value = float(speed) if speed is not None else 1.0
        color = (70, 170, 70) if speed_value <= 1.5 else ((0, 190, 255) if speed_value <= 3.5 else (30, 100, 230))
        cv2.line(canvas, (x, y), (max(x + 1, x_next), y), color, 14)
        cv2.line(canvas, (x, y - 26), (x, y + 26), (60, 60, 60), 1)
    last_frame = int(rows[-1]["source_frame_index"])
    last_x = int(round(pad + (width - 2 * pad) * last_frame / max(1, num_source_frames - 1)))
    cv2.line(canvas, (last_x, y - 26), (last_x, y + 26), (60, 60, 60), 1)
    cv2.putText(canvas, "green: <= 1.5x", (pad, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 170, 70), 1, cv2.LINE_AA)
    cv2.putText(canvas, "amber: <= 3.5x", (pad + 220, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 150, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, "orange: > 3.5x", (pad + 460, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 100, 230), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def ensure_outputs_available(episode_output_dir: Path, cfg: Config) -> None:
    requested = [episode_output_dir / cfg.anchor_mapping_name, episode_output_dir / cfg.summary_name]
    if cfg.save_normal_video:
        requested.append(episode_output_dir / cfg.normal_video_name)
    if cfg.save_adaptive_video:
        requested.append(episode_output_dir / cfg.adaptive_video_name)
    if cfg.save_inverse_video:
        requested.append(episode_output_dir / cfg.inverse_video_name)
    if cfg.save_timeline:
        requested.append(episode_output_dir / cfg.timeline_name)
    existing = [path for path in requested if path.exists()]
    if existing and not cfg.overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing output(s): {names}. Set output.overwrite: true or pass --overwrite.")


def render_episode(episode_uid: str, cfg: Config) -> dict[str, Any]:
    spline_path, _source_episode_dir, video_path = paths_for_episode(episode_uid, cfg)
    if not spline_path.is_file():
        raise FileNotFoundError(f"Spline output not found: {spline_path}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    episode_output_dir = cfg.output_dir / episode_uid
    ensure_outputs_available(episode_output_dir, cfg)
    anchors, timestamps, num_source_frames = load_anchors(spline_path, cfg.include_endpoints)
    episode_output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    normal_writer: Any | None = None
    adaptive_writer: Any | None = None
    inverse_writer: Any | None = None
    try:
        output_fps = resolve_output_fps(cap, cfg.output_fps)
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise ValueError(f"Video reports invalid dimensions: {width}x{height}")
        rows = make_speed_rows(anchors, timestamps, source_fps, output_fps)
        speeds = [float(row["local_speed_x"]) for row in rows if row["local_speed_x"] is not None]
        fallback_speed = speeds[-1] if speeds else 1.0
        inverse_samples, inverse_summary = make_inverse_samples(
            rows,
            timestamps,
            num_source_frames,
            source_fps,
            output_fps,
            cfg.inverse_base_speed,
            cfg.inverse_base_speed_tolerance_x,
            cfg.inverse_compressed_segment_speed_x,
        )
        fourcc = cv2.VideoWriter_fourcc(*cfg.codec)
        if cfg.save_normal_video:
            normal_writer = cv2.VideoWriter(str(episode_output_dir / cfg.normal_video_name), fourcc, output_fps, (width, height))
            if not normal_writer.isOpened():
                raise RuntimeError("Could not create normal-speed video writer. Try render.codec: mp4v.")
        if cfg.save_adaptive_video:
            adaptive_writer = cv2.VideoWriter(str(episode_output_dir / cfg.adaptive_video_name), fourcc, output_fps, (width, height))
            if not adaptive_writer.isOpened():
                raise RuntimeError("Could not create adaptive-speed video writer. Try render.codec: mp4v.")
        if cfg.save_inverse_video:
            inverse_writer = cv2.VideoWriter(str(episode_output_dir / cfg.inverse_video_name), fourcc, output_fps, (width, height))
            if not inverse_writer.isOpened():
                raise RuntimeError("Could not create inverse-speed video writer. Try render.codec: mp4v.")

        anchor_cursor = 0
        # The normal video retains every source frame at the source FPS. Track
        # which anchor interval each source frame belongs to so its overlay can
        # show the speed that the adaptive video applies to that same interval.
        normal_segment_cursor = 0
        inverse_cursor = 0
        with tqdm(total=num_source_frames, desc=f"Render states: {episode_uid}", unit="frame", dynamic_ncols=True) as frame_progress, tqdm(
            total=len(anchors), desc=f"Adaptive anchors: {episode_uid}", unit="anchor", dynamic_ncols=True, leave=False
        ) as anchor_progress, tqdm(
            total=len(inverse_samples), desc=f"Inverse samples: {episode_uid}", unit="frame", dynamic_ncols=True, leave=False
        ) as inverse_progress:
            for source_frame in range(num_source_frames):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(
                        f"{video_path}: ended at video frame {source_frame}, but the spline has {num_source_frames} state frames."
                    )
                if normal_writer is not None:
                    while (
                        normal_segment_cursor < len(rows) - 2
                        and source_frame >= int(rows[normal_segment_cursor]["next_source_frame_index"])
                    ):
                        normal_segment_cursor += 1
                    normal_writer.write(
                        add_speed_marker(
                            frame,
                            "NORMAL 1x",
                            f"Adaptive: {marker_label(rows[normal_segment_cursor], fallback_speed)}",
                        )
                    )
                if anchor_cursor < len(anchors) and source_frame == int(anchors[anchor_cursor]):
                    if adaptive_writer is not None:
                        adaptive_writer.write(add_speed_marker(frame, "ADAPTIVE", marker_label(rows[anchor_cursor], fallback_speed)))
                    anchor_cursor += 1
                    anchor_progress.update(1)
                while inverse_cursor < len(inverse_samples) and source_frame == inverse_samples[inverse_cursor]["source_frame_index"]:
                    if inverse_writer is not None:
                        inverse_writer.write(
                            add_speed_marker(
                                frame,
                                "INVERSE",
                                f"{float(inverse_samples[inverse_cursor]['inverse_speed_x']):.1f}x",
                            )
                        )
                    inverse_cursor += 1
                    inverse_progress.update(1)
                frame_progress.update(1)
        if anchor_cursor != len(anchors):
            raise RuntimeError(f"Only rendered {anchor_cursor}/{len(anchors)} requested anchors.")
        if inverse_cursor != len(inverse_samples):
            raise RuntimeError(f"Only rendered {inverse_cursor}/{len(inverse_samples)} inverse samples.")
    finally:
        cap.release()
        if normal_writer is not None:
            normal_writer.release()
        if adaptive_writer is not None:
            adaptive_writer.release()
        if inverse_writer is not None:
            inverse_writer.release()

    mapping_path = episode_output_dir / cfg.anchor_mapping_name
    with mapping_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    if cfg.save_timeline:
        write_timeline(episode_output_dir / cfg.timeline_name, num_source_frames, rows)

    source_duration_seconds = (
        float(timestamps[-1] - timestamps[0]) if timestamps is not None else (num_source_frames - 1) / source_fps
    )
    compressed_duration_seconds = (len(anchors) - 1) / output_fps
    summary = {
        "episode_uid": episode_uid,
        "spline_path": str(spline_path),
        "video_path": str(video_path),
        "num_source_state_frames": num_source_frames,
        "num_adaptive_anchor_frames": int(len(anchors)),
        "num_adaptive_intervals": int(len(anchors) - 1),
        "source_duration_seconds": source_duration_seconds,
        "adaptive_duration_seconds": compressed_duration_seconds,
        "overall_speed_x": source_duration_seconds / compressed_duration_seconds,
        "min_local_speed_x": min(speeds),
        "mean_local_speed_x": float(np.mean(speeds)),
        "max_local_speed_x": max(speeds),
        "output_fps": output_fps,
        "anchor_mode": "internal_knot_frame_indices_with_episode_endpoints",
        "local_speed_definition": "source_duration_between_consecutive_anchors / one_output_frame_duration",
    }
    summary.update(inverse_summary)
    (episode_output_dir / cfg.summary_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    with tqdm(cfg.episode_uids, desc="Episodes", unit="episode", dynamic_ncols=True) as episode_progress:
        for episode_uid in episode_progress:
            summary = render_episode(episode_uid, cfg)
            summaries.append(summary)
            episode_progress.set_postfix(avg_speed=f"{summary['overall_speed_x']:.2f}x")
            tqdm.write(
                f"{episode_uid}: {summary['num_source_state_frames']} source frames -> "
                f"{summary['num_adaptive_anchor_frames']} anchors "
                f"({summary['overall_speed_x']:.2f}x overall)"
            )
    (cfg.output_dir / "run_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
