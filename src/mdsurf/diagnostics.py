"""Held-out COM prediction and area sensitivity versus smoothing bandwidth."""

import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm

from .geometry import interpolate_surface, surface_area_nm2
from .models import AnalysisResult


def _calculate_diagnostics(
    result: AnalysisResult,
    widths_nm: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5),
    *,
    sample_frames: int = 5,
    holdout_fraction: float = 0.2,
    seed: int = 271828,
    progress: bool = False,
) -> tuple[list[dict[str, float | int | str]], list[dict[str, float | int | str]]]:
    """Cross-validate COM heights on selected frames; no bandwidth is auto-selected.

    For each sampled frame and layer, the same random 20% of inlier COMs are
    withheld for every candidate width. RMSE is pooled over finite held-out
    predictions. Mean area is calculated on the 80% training surfaces; it is
    a sensitivity check, not the production area from all molecules.
    """
    if sample_frames < 1 or not 0 < holdout_fraction < 1:
        raise ValueError("sample_frames must be positive and holdout_fraction in (0, 1)")
    if not widths_nm or any(not np.isfinite(w) or w < 0 for w in widths_nm):
        raise ValueError("widths_nm must contain finite, nonnegative values")
    if not result.memberships:
        raise ValueError("result has no frame memberships")
    selected = np.unique(np.rint(np.linspace(
        0, len(result.memberships) - 1, min(sample_frames, len(result.memberships))
    )).astype(int))
    x = result.grid_x_nm[0]
    y = result.grid_y_nm[:, 0]
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    rows: list[dict[str, float | int | str]] = []
    frame_rows: list[dict[str, float | int | str]] = []
    for width in tqdm(widths_nm, desc="Smoothing validation", unit="width", disable=not progress):
        row: dict[str, float | int | str] = {
            "width_nm": float(width),
            "sampled_frame_indices": ";".join(str(result.memberships[i].frame_index) for i in selected),
            "holdout_fraction": holdout_fraction,
            "seed": seed,
        }
        for side_name, side_value in (("upper", 1), ("lower", 0)):
            squared_errors: list[np.ndarray] = []
            areas: list[float] = []
            for frame_i in selected:
                frame = result.memberships[frame_i]
                points = np.asarray(frame.positions_nm[(frame.side == side_value) & frame.inlier], dtype=float)
                if len(points) < 5:
                    continue
                rng = np.random.default_rng(seed + int(frame.frame_index) * 2 + side_value)
                perm = rng.permutation(len(points))
                n_test = max(1, int(round(len(points) * holdout_fraction)))
                train, test = points[perm[n_test:]], points[perm[:n_test]]
                if len(train) < 3:
                    continue
                surface = interpolate_surface(
                    train, result.box_nm, result.grid_x_nm, result.grid_y_nm,
                    (width / dy, width / dx),
                )
                area = surface_area_nm2(result.grid_x_nm, result.grid_y_nm, surface)
                if np.isfinite(area):
                    areas.append(area)
                if np.any(np.isfinite(surface)):
                    predicted = RegularGridInterpolator(
                        (y, x), surface, bounds_error=False, fill_value=np.nan
                    )(np.column_stack((np.mod(test[:, 1], result.box_nm[1]),
                                       np.mod(test[:, 0], result.box_nm[0]))))
                else:
                    predicted = np.full(len(test), np.nan)
                valid = np.isfinite(predicted)
                errors = (predicted[valid] - test[valid, 2]) ** 2
                if np.any(valid):
                    squared_errors.append(errors)
                frame_rows.append({
                    "width_nm": float(width),
                    "frame_index": int(frame.frame_index),
                    "time_ns": float(frame.time_ns),
                    "side": side_name,
                    "heldout_rmse_nm": float(np.sqrt(np.mean(errors))) if len(errors) else float("nan"),
                    "heldout_points": int(len(errors)),
                    "train_area_nm2": area,
                })
            errors = np.concatenate(squared_errors) if squared_errors else np.array([])
            row[f"{side_name}_heldout_rmse_nm"] = (
                float(np.sqrt(np.mean(errors))) if len(errors) else float("nan")
            )
            row[f"{side_name}_heldout_points"] = int(len(errors))
            row[f"{side_name}_train_area_mean_nm2"] = (
                float(np.mean(areas)) if areas else float("nan")
            )
            row[f"{side_name}_valid_surfaces"] = len(areas)
        rows.append(row)
    return rows, frame_rows


def smoothing_diagnostics(
    result: AnalysisResult,
    widths_nm: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5),
    *,
    sample_frames: int = 5,
    holdout_fraction: float = 0.2,
    seed: int = 271828,
    progress: bool = False,
) -> list[dict[str, float | int | str]]:
    """Summarize held-out COM error and area sensitivity across sampled frames."""
    rows, _ = _calculate_diagnostics(
        result, widths_nm, sample_frames=sample_frames,
        holdout_fraction=holdout_fraction, seed=seed, progress=progress,
    )
    return rows


def write_smoothing_diagnostics(
    result: AnalysisResult, output_dir: str | Path, **kwargs: object
) -> Path:
    """Write held-out RMSE and area-vs-bandwidth tables and plots."""
    rows, frame_rows = _calculate_diagnostics(result, **kwargs)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "smoothing_diagnostics.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "smoothing_by_frame.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["width_nm", "frame_index", "time_ns", "side", "heldout_rmse_nm",
                  "heldout_points", "train_area_nm2"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(frame_rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for side, color in (("upper", "tab:red"), ("lower", "tab:blue")):
        widths = [row["width_nm"] for row in rows]
        axes[0].plot(widths, [row[f"{side}_heldout_rmse_nm"] for row in rows],
                     "o-", color=color, label=side)
        axes[1].plot(widths, [row[f"{side}_train_area_mean_nm2"] for row in rows],
                     "o-", color=color, label=side)
    for ax in axes:
        ax.set_xlabel("Gaussian width (nm)")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Held-out COM height RMSE (nm)")
    axes[1].set_ylabel("Mean training-surface area (nm²)")
    fig.tight_layout()
    fig.savefig(output / "smoothing_diagnostics.png", dpi=160)
    plt.close(fig)
    return path
