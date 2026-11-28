"""Write windowed analysis results to disk"""

import csv
import gzip
import json
import math
from itertools import chain
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.io import netcdf_file
from tqdm import tqdm

from .geometry import surface_normals
from .models import AnalysisResult, FrameSurface, WindowResult


def _csv_number(number: float) -> float | str:
    return float(number) if math.isfinite(number) else ""


def _summarize_windows(windows: list[WindowResult]) -> dict[str, int | float | str | None]:
    complete = [w for w in windows if w.complete]
    summary: dict[str, int | float | str | None] = {
        "n_windows_total": len(windows),
        "n_windows_for_stats": len(complete),
    }
    for key in (
        "area_upper", "area_lower", "adsorption_upper", "adsorption_lower",
        "area_upper_frame_mean", "area_lower_frame_mean",
        "adsorption_upper_frame_mean", "adsorption_lower_frame_mean",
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


def _plot_window_metric(
    windows: list[WindowResult], output: Path, metric: str, ylabel: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for side, color in (("upper", "tab:red"), ("lower", "tab:blue")):
        field = f"{metric}_{side}"
        x = [w.start for w in windows]
        y = [getattr(w, field) for w in windows]
        ax.plot(x, y, marker="o", markersize=3, color=color, label=f"{side}: mean surface")
        frame_field = f"{metric}_{side}_frame_mean"
        ax.plot(x, [getattr(w, frame_field) for w in windows], marker=".", markersize=3,
                linestyle="--", color=color, label=f"{side}: mean of frames")
        incomplete = [w for w in windows if not w.complete]
        if incomplete:
            ax.scatter(
                [w.start for w in incomplete], [getattr(w, field) for w in incomplete],
                color=color, marker="x", s=55,
            )
    ax.set(xlabel="Window start (ns)", ylabel=ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def write_report(result: AnalysisResult, output_dir: str | Path, *, progress: bool = False) -> Path:
    """Save tables, surfaces, metadata, and plots for a windowed analysis"""
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    fields = [
        "window_index", "start", "end", "complete", "n_frames",
        "area_upper", "area_lower", "molecules_upper", "molecules_lower",
        "adsorption_upper", "adsorption_lower",
        "area_upper_frame_mean", "area_lower_frame_mean",
        "adsorption_upper_frame_mean", "adsorption_lower_frame_mean",
        "valid_area_frames_upper", "valid_area_frames_lower",
        "micelles_mean_per_frame", "micellar_molecules_mean",
    ]
    with (target / "windows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for window in result.windows:
            row = {name: getattr(window, name) for name in fields[1:]}
            row = {name: _csv_number(value) if isinstance(value, float) else value
                   for name, value in row.items()}
            writer.writerow({"window_index": window.index, **row})

    frame_fields = [
        "frame_index", "time", "window_index", "molecules_upper", "molecules_lower",
        "area_upper", "area_lower", "adsorption_upper", "adsorption_lower",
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
            "frame_index", "time", "window_index", "aggregate_id", "kind",
            "n_molecules", "member_indices", "member_resids",
        ])
        for aggregate in result.aggregates:
            writer.writerow([
                aggregate.frame_index, aggregate.time, aggregate.window_index,
                aggregate.aggregate_id, aggregate.kind, aggregate.n_molecules,
                ";".join(str(int(i)) for i in aggregate.member_indices),
                ";".join(str(int(i)) for i in aggregate.member_resids),
            ])

    with gzip.open(target / "membership.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame_index", "time", "window_index", "residue_index", "resid",
            "side", "cluster_label", "status", "x", "y", "z",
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
                    frame.frame_index, frame.time, frame.window_index,
                    int(frame.residue_indices[i]), int(frame.resids[i]),
                    "upper" if frame.side[i] else "lower", label, status,
                    *(float(v) for v in frame.positions[i]),
                    (int(frame.aggregate_id[i]) if frame.aggregate_id is not None
                     and frame.aggregate_id[i] >= 0 else ""),
                    (str(frame.aggregate_kind[i]) if frame.aggregate_kind is not None else ""),
                ])

    np.savez_compressed(
        target / "surfaces.npz",
        grid_x=result.grid_x,
        grid_y=result.grid_y,
        window_index=np.asarray([w.index for w in result.windows], dtype=np.int32),
        upper=np.stack([w.upper_surface for w in result.windows]),
        lower=np.stack([w.lower_surface for w in result.windows]),
        upper_normals=np.stack([
            w.upper_normals if w.upper_normals is not None
            else surface_normals(result.grid_x, result.grid_y, w.upper_surface, side="upper")
            for w in result.windows
        ]),
        lower_normals=np.stack([
            w.lower_normals if w.lower_normals is not None
            else surface_normals(result.grid_x, result.grid_y, w.lower_surface, side="lower")
            for w in result.windows
        ]),
        box=result.box,
    )
    summary = _summarize_windows(result.windows)
    summary["units"] = {
        "time": "ns", "length": "nm", "area": "nm2",
        "adsorption": "molecules/nm2", "normal": "dimensionless",
    }
    summary["window"] = result.config.window
    summary["time_origin"] = result.time_origin
    summary["sample_interval"] = result.sample_interval
    summary["periodic_com"] = "minimum_image_around_first_residue_atom_in_xyz"
    summary["periodic_xy_smoothing"] = "unique_grid_then_close_seam"
    summary["periodic_z"] = "molecule_com_and_off_layer_aggregates; height_fields_need_clear_z_seam"
    summary["aggregate_cutoff"] = result.config.aggregate_cutoff
    summary["min_micelle_size"] = result.config.min_micelle_size
    summary["n_aggregate_records"] = len(result.aggregates)
    summary["n_micelle_records"] = sum(a.kind == "micelle" for a in result.aggregates)
    summary["n_frames_with_micelles"] = sum(f.micelle_count > 0 for f in result.frame_metrics)
    summary["max_micelle_size"] = max(
        (a.n_molecules for a in result.aggregates if a.kind == "micelle"), default=0
    )
    summary["smoothing_width"] = result.config.smoothing_width
    summary["smoothing_effective_width_x"] = result.config.smoothing_width
    summary["smoothing_effective_width_y"] = result.config.smoothing_width
    with (target / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    _plot_window_metric(result.windows, target / "areas.png", "area", "Area (nm²)")
    _plot_window_metric(result.windows, target / "adsorption.png", "adsorption", "Molecules / nm²")
    return target


def write_frames_netcdf(frames: Iterator[FrameSurface], output: str | Path) -> Path:
    """Write surface fields as NetCDF-3, one frame at a time"""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    iterator = iter(frames)
    try:
        first = next(iterator)
    except StopIteration as exc:
        raise ValueError("no frames selected") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with netcdf_file(str(temporary), "w", version=2) as nc:
            nc.createDimension("frame", None)
            nc.createDimension("y", len(first.y))
            nc.createDimension("x", len(first.x))
            for name, values in (("x", first.x), ("y", first.y)):
                var = nc.createVariable(name, "d", ("x",) if name == "x" else ("y",))
                var[:] = values
                var.units = "nm"
            names = ("upper_height", "lower_height", "upper_nx", "upper_ny",
                     "upper_nz", "lower_nx", "lower_ny", "lower_nz",
                     "upper_vertex_area", "lower_vertex_area")
            variables = {name: nc.createVariable(name, "f", ("frame", "y", "x"))
                         for name in names}
            for name, var in variables.items():
                var.units = ("nm" if name.endswith("height") else
                             "nm2" if name.endswith("area") else "1")
            times = nc.createVariable("time", "d", ("frame",))
            times.units = "ps"
            upper_area = nc.createVariable("upper_area", "d", ("frame",))
            lower_area = nc.createVariable("lower_area", "d", ("frame",))
            upper_area.units = lower_area.units = "nm2"
            for index, frame in enumerate(chain((first,), iterator)):
                if not np.array_equal(frame.x, first.x) or not np.array_equal(frame.y, first.y):
                    raise ValueError("XY grid changed between frames")
                times[index] = frame.time
                upper_area[index] = frame.upper_area
                lower_area[index] = frame.lower_area
                fields = {
                    "upper_height": frame.upper_height,
                    "lower_height": frame.lower_height,
                    "upper_nx": frame.upper_normals[..., 0],
                    "upper_ny": frame.upper_normals[..., 1],
                    "upper_nz": frame.upper_normals[..., 2],
                    "lower_nx": frame.lower_normals[..., 0],
                    "lower_ny": frame.lower_normals[..., 1],
                    "lower_nz": frame.lower_normals[..., 2],
                    "upper_vertex_area": frame.upper_vertex_area,
                    "lower_vertex_area": frame.lower_vertex_area,
                }
                for name, value in fields.items():
                    variables[name][index] = value.astype(np.float32)
            nc.box_lx, nc.box_ly, nc.box_lz = first.box
            nc.length_units = "nm"
        temporary.replace(output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    return output
