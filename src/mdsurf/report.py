"""Portable numeric exports and static plots."""

import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .geometry import surface_normals
from .models import AnalysisResult, WindowResult


def _csv_number(number: float) -> float | str:
    return float(number) if math.isfinite(number) else ""


def _summary(windows: list[WindowResult]) -> dict[str, int | float | str | None]:
    complete = [w for w in windows if w.complete]
    summary: dict[str, int | float | str | None] = {
        "n_windows_total": len(windows),
        "n_windows_for_stats": len(complete),
    }
    for key in (
        "area_upper_nm2", "area_lower_nm2", "adsorption_upper_nm2", "adsorption_lower_nm2",
        "area_upper_frame_mean_nm2", "area_lower_frame_mean_nm2",
        "adsorption_upper_frame_mean_nm2", "adsorption_lower_frame_mean_nm2",
        "micelles_mean_per_frame", "micellar_molecules_mean",
    ):
        values = np.asarray([getattr(w, key) for w in complete], dtype=float)
        values = values[np.isfinite(values)]
        summary[f"{key}_n"] = len(values)
        summary[f"{key}_mean"] = float(np.mean(values)) if len(values) else None
        summary[f"{key}_sem"] = (
            float(np.std(values, ddof=1) / np.sqrt(len(values)))
            if len(values) > 1 else None
        )
    return summary


def _save_plot(windows: list[WindowResult], output: Path, metric: str, ylabel: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for side, color in (("upper", "tab:red"), ("lower", "tab:blue")):
        field = f"{metric}_{side}_nm2"
        x = [w.start_ns for w in windows]
        y = [getattr(w, field) for w in windows]
        ax.plot(x, y, marker="o", markersize=3, color=color, label=f"{side}: mean surface")
        frame_field = f"{metric}_{side}_frame_mean_nm2"
        ax.plot(x, [getattr(w, frame_field) for w in windows], marker=".", markersize=3,
                linestyle="--", color=color, label=f"{side}: mean of frames")
        incomplete = [w for w in windows if not w.complete]
        if incomplete:
            ax.scatter(
                [w.start_ns for w in incomplete], [getattr(w, field) for w in incomplete],
                color=color, marker="x", s=55,
            )
    ax.set(xlabel="Window start (ns)", ylabel=ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def write_report(result: AnalysisResult, output_dir: str | Path, *, progress: bool = False) -> Path:
    """Export results; an X on plots marks an incomplete window."""
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    fields = [
        "window_index", "start_ns", "end_ns", "complete", "n_frames",
        "area_upper_nm2", "area_lower_nm2", "molecules_upper", "molecules_lower",
        "adsorption_upper_nm2", "adsorption_lower_nm2",
        "area_upper_frame_mean_nm2", "area_lower_frame_mean_nm2",
        "adsorption_upper_frame_mean_nm2", "adsorption_lower_frame_mean_nm2",
        "valid_area_frames_upper", "valid_area_frames_lower",
        "micelles_mean_per_frame", "micellar_molecules_mean",
    ]
    with (target / "windows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for window in result.windows:
            writer.writerow({
                "window_index": window.index,
                "start_ns": window.start_ns,
                "end_ns": window.end_ns,
                "complete": window.complete,
                "n_frames": window.n_frames,
                "area_upper_nm2": _csv_number(window.area_upper_nm2),
                "area_lower_nm2": _csv_number(window.area_lower_nm2),
                "molecules_upper": window.molecules_upper,
                "molecules_lower": window.molecules_lower,
                "adsorption_upper_nm2": _csv_number(window.adsorption_upper_nm2),
                "adsorption_lower_nm2": _csv_number(window.adsorption_lower_nm2),
                "area_upper_frame_mean_nm2": _csv_number(window.area_upper_frame_mean_nm2),
                "area_lower_frame_mean_nm2": _csv_number(window.area_lower_frame_mean_nm2),
                "adsorption_upper_frame_mean_nm2": _csv_number(window.adsorption_upper_frame_mean_nm2),
                "adsorption_lower_frame_mean_nm2": _csv_number(window.adsorption_lower_frame_mean_nm2),
                "valid_area_frames_upper": window.valid_area_frames_upper,
                "valid_area_frames_lower": window.valid_area_frames_lower,
                "micelles_mean_per_frame": _csv_number(window.micelles_mean_per_frame),
                "micellar_molecules_mean": _csv_number(window.micellar_molecules_mean),
            })

    frame_fields = [
        "frame_index", "time_ns", "window_index", "molecules_upper", "molecules_lower",
        "area_upper_nm2", "area_lower_nm2", "adsorption_upper_nm2", "adsorption_lower_nm2",
        "micelle_count", "micellar_molecules", "monomer_count", "subaggregate_count",
    ]
    with (target / "frames.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=frame_fields)
        writer.writeheader()
        for frame in result.frame_metrics:
            writer.writerow({
                key: _csv_number(getattr(frame, key)) if key.startswith(("area_", "adsorption_"))
                else getattr(frame, key)
                for key in frame_fields
            })

    with (target / "aggregates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame_index", "time_ns", "window_index", "aggregate_id", "kind",
            "n_molecules", "member_indices", "member_resids",
        ])
        for aggregate in result.aggregates:
            writer.writerow([
                aggregate.frame_index, aggregate.time_ns, aggregate.window_index,
                aggregate.aggregate_id, aggregate.kind, aggregate.n_molecules,
                ";".join(str(int(i)) for i in aggregate.member_indices),
                ";".join(str(int(i)) for i in aggregate.member_resids),
            ])

    with gzip.open(target / "membership.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame_index", "time_ns", "window_index", "residue_index", "resid",
            "side", "cluster_label", "status", "x_nm", "y_nm", "z_nm",
            "aggregate_id", "aggregate_kind",
        ])
        for frame in tqdm(
            result.memberships,
            desc="Writing membership",
            unit="frame",
            disable=not progress,
        ):
            for i in range(len(frame.residue_indices)):
                label = int(frame.cluster_label[i])
                status = "inlier" if frame.inlier[i] else ("noise" if label == -1 else "other_cluster")
                writer.writerow([
                    frame.frame_index, frame.time_ns, frame.window_index,
                    int(frame.residue_indices[i]), int(frame.resids[i]),
                    "upper" if frame.side[i] else "lower", label, status,
                    *(float(v) for v in frame.positions_nm[i]),
                    (int(frame.aggregate_id[i]) if frame.aggregate_id is not None
                     and frame.aggregate_id[i] >= 0 else ""),
                    (str(frame.aggregate_kind[i]) if frame.aggregate_kind is not None else ""),
                ])

    np.savez_compressed(
        target / "surfaces.npz",
        grid_x_nm=result.grid_x_nm,
        grid_y_nm=result.grid_y_nm,
        window_index=np.asarray([w.index for w in result.windows], dtype=np.int32),
        upper_nm=np.stack([w.upper_surface_nm for w in result.windows]),
        lower_nm=np.stack([w.lower_surface_nm for w in result.windows]),
        upper_normals=np.stack([
            w.upper_normals if w.upper_normals is not None
            else surface_normals(result.grid_x_nm, result.grid_y_nm, w.upper_surface_nm, side="upper")
            for w in result.windows
        ]),
        lower_normals=np.stack([
            w.lower_normals if w.lower_normals is not None
            else surface_normals(result.grid_x_nm, result.grid_y_nm, w.lower_surface_nm, side="lower")
            for w in result.windows
        ]),
        box_nm=result.box_nm,
    )
    summary = _summary(result.windows)
    summary["window_ns"] = result.config.window_ns
    summary["time_origin_ns"] = result.time_origin_ns
    summary["sample_interval_ns"] = result.sample_interval_ns
    summary["periodic_xy_com"] = "minimum_image_around_first_residue_atom"
    summary["periodic_xy_smoothing"] = "unique_grid_then_close_seam"
    summary["periodic_z"] = "unsupported"
    summary["aggregate_cutoff_nm"] = result.config.aggregate_cutoff_nm
    summary["min_micelle_size"] = result.config.min_micelle_size
    summary["n_aggregate_records"] = len(result.aggregates)
    summary["n_micelle_records"] = sum(a.kind == "micelle" for a in result.aggregates)
    summary["n_frames_with_micelles"] = sum(f.micelle_count > 0 for f in result.frame_metrics)
    summary["max_micelle_size"] = max(
        (a.n_molecules for a in result.aggregates if a.kind == "micelle"), default=0
    )
    summary["smoothing_width_nm"] = result.config.smoothing_width_nm
    summary["smoothing_sigma_cells"] = result.config.smoothing_sigma if result.config.smoothing_width_nm is None else None
    summary["smoothing_effective_width_x_nm"] = (
        result.config.smoothing_width_nm if result.config.smoothing_width_nm is not None
        else result.config.smoothing_sigma * float(result.grid_x_nm[0, 1] - result.grid_x_nm[0, 0])
    )
    summary["smoothing_effective_width_y_nm"] = (
        result.config.smoothing_width_nm if result.config.smoothing_width_nm is not None
        else result.config.smoothing_sigma * float(result.grid_y_nm[1, 0] - result.grid_y_nm[0, 0])
    )
    with (target / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    _save_plot(result.windows, target / "areas.png", "area", "Area (nm²)")
    _save_plot(result.windows, target / "adsorption.png", "adsorption", "Molecules / nm²")
    return target
