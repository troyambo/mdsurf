"""Reusable parameter-convergence study for :mod:`mdsurf`."""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import MDAnalysis as mda
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm

from .analysis import (_residue_centers_nm, _validate_box, _window_complete,
                       _window_index)
from .clustering import classify_frame, cluster_aggregates
from .geometry import (interpolate_surface, smooth_surface, surface_area_nm2,
                       surface_normals)
from .models import (AggregateRecord, AnalysisConfig, AnalysisResult,
                     FrameMembership, FrameMetrics, WindowResult)


def _default_scan() -> tuple[float, ...]:
    return tuple(float(x) for x in np.round(np.arange(0.6, 1.41, 0.1), 1))


@dataclass(frozen=True, slots=True)
class ConvergenceConfig:
    grid_sizes: tuple[int, ...] = (50, 75, 100, 150, 200)
    smoothing_widths_nm: tuple[float, ...] = tuple(np.round(np.arange(0, 1.01, .1), 1))
    dbscan_eps_nm: tuple[float, ...] = _default_scan()
    aggregate_cutoff_nm: tuple[float, ...] = _default_scan()
    sample_frames: int = 25
    holdout_fraction: float = 0.2
    seed: int = 271828
    area_tolerance: float = 0.02
    membership_tolerance: float = 0.005
    retention_threshold: float = 0.99
    rmse_tolerance: float = 0.05
    plateau_points: int = 3

    def __post_init__(self) -> None:
        if not self.grid_sizes or min(self.grid_sizes) < 2:
            raise ValueError("grid_sizes must contain values >= 2")
        for name in ("smoothing_widths_nm", "dbscan_eps_nm", "aggregate_cutoff_nm"):
            values = getattr(self, name)
            if not values or any(not np.isfinite(x) or x < 0 for x in values):
                raise ValueError(f"{name} contains an invalid value")
        if min(self.dbscan_eps_nm) <= 0 or min(self.aggregate_cutoff_nm) <= 0:
            raise ValueError("distance scans must be positive")
        if self.sample_frames < 1 or not 0 < self.holdout_fraction < 1:
            raise ValueError("sample_frames must be positive and holdout_fraction in (0, 1)")


@dataclass(slots=True)
class ConvergenceResult:
    output_dir: Path
    recommended_config: AnalysisConfig
    selected_config: AnalysisConfig
    convergence: dict[str, bool]
    summary: dict[str, Any]
    analysis: AnalysisResult


@dataclass(slots=True)
class _TrajectoryCache:
    topology: Path
    trajectory: Path
    positions: np.ndarray
    times_ns: np.ndarray
    box_nm: np.ndarray
    resids: np.ndarray
    origin_ns: float
    interval_ns: float | None


def select_even_frames(n_frames: int, count: int) -> np.ndarray:
    """Return deterministic, unique, evenly distributed frame indices."""
    if n_frames < 1 or count < 1:
        raise ValueError("n_frames and count must be positive")
    return np.unique(np.rint(np.linspace(0, n_frames - 1, min(count, n_frames))).astype(int))


def _load_cache(topology: str | Path, trajectory: str | Path, progress: bool) -> _TrajectoryCache:
    top, traj = Path(topology).expanduser().resolve(), Path(trajectory).expanduser().resolve()
    for path in (top, traj):
        if not path.is_file():
            raise FileNotFoundError(f"input file not found: {path}")
    universe = mda.Universe(str(top), str(traj))
    masses = np.asarray(universe.atoms.masses, dtype=float)
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("all atoms need positive finite masses")
    first = universe.trajectory[0]
    initial_box = _validate_box(first.dimensions, None)
    origin = float(first.time / 1000)
    atom_resindices = np.asarray(universe.atoms.resindices, dtype=np.int32)
    anchors = np.array([r.atoms.indices[0] for r in universe.residues], dtype=np.int32)
    positions, times = [], []
    for i, ts in enumerate(tqdm(universe.trajectory, desc="Loading molecular COM",
                                unit="frame", disable=not progress)):
        _validate_box(ts.dimensions, initial_box)
        times.append(float(ts.time / 1000 - origin))
        positions.append(_residue_centers_nm(universe.atoms.positions, masses,
                                             atom_resindices, anchors, initial_box[:3]))
    times_a = np.asarray(times)
    interval = None if len(times_a) < 2 else float(np.median(np.diff(times_a)))
    if len(times_a) > 1 and not np.allclose(np.diff(times_a), interval, rtol=1e-4, atol=1e-7):
        raise ValueError("irregular trajectory sampling is not supported")
    return _TrajectoryCache(top, traj, np.asarray(positions), times_a, initial_box[:3] * .1,
                            np.asarray(universe.residues.resids), origin, interval)


def _state(side: np.ndarray, inlier: np.ndarray) -> np.ndarray:
    return np.where(inlier, side, 2).astype(np.int8)


def _runs(mask: list[bool]) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, value in enumerate(mask + [False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i - 1)); start = None
    return runs


def _write_rows(path: Path, rows: list[dict[str, Any]], *, gzip_output: bool = False) -> None:
    if not rows:
        return
    opener = gzip.open if gzip_output else open
    fields = list(rows[0])
    fields.extend(key for row in rows for key in row if key not in fields)
    with opener(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _classify(cache: _TrajectoryCache, eps: float, min_samples: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return [classify_frame(p, cache.box_nm, eps, min_samples) for p in cache.positions]


def _select_eps(rows: list[dict[str, Any]], cfg: ConvergenceConfig) -> tuple[float | None, bool]:
    good = [r["retention_min"] >= cfg.retention_threshold and
            np.isfinite(r["transition_p95_to_next"]) and
            r["transition_p95_to_next"] < cfg.membership_tolerance for r in rows]
    candidates = [(a, b) for a, b in _runs(good) if b - a + 1 >= cfg.plateau_points]
    return (float(rows[candidates[0][0]]["eps_nm"]), True) if candidates else (None, False)


def _aggregate_scan(cache: _TrajectoryCache, classifications: dict[float, list],
                    cfg: ConvergenceConfig, min_micelle_size: int,
                    progress: bool = False) -> tuple[list[dict], list[dict]]:
    summary, details = [], []
    for eps in tqdm(cfg.dbscan_eps_nm, desc="Aggregate distance scan", unit="eps",
                    disable=not progress):
        prior_categories = None
        for cutoff in cfg.aggregate_cutoff_nm:
            category_frames, micelles, off_counts = [], [], []
            for fi, (side, labels, inlier) in enumerate(classifications[eps]):
                _, kind, comps = cluster_aggregates(cache.positions[fi], cache.box_nm, ~inlier,
                                                    cutoff, min_micelle_size)
                code = np.zeros(len(inlier), dtype=np.int8)
                code[kind == "monomer"] = 1; code[kind == "subaggregate"] = 2; code[kind == "micelle"] = 3
                category_frames.append(code)
                nm = sum(len(c) >= min_micelle_size for c in comps)
                micelles.append(nm); off_counts.append(int((~inlier).sum()))
                details.append({"eps_nm": eps, "cutoff_nm": cutoff, "frame_index": fi,
                                "off_layer_molecules": off_counts[-1], "micelle_count": nm,
                                "micellar_molecules": int((kind == "micelle").sum())})
            cats = np.asarray(category_frames)
            if prior_categories is None:
                changed = float("nan"); same_micelles = float("nan")
            else:
                relevant = (cats > 0) | (prior_categories[0] > 0)
                denom = relevant.sum(axis=1)
                fractions = np.divide((cats != prior_categories[0]).sum(axis=1), denom,
                                      out=np.zeros(len(cats)), where=denom > 0)
                changed = float(np.quantile(fractions, .95))
                same_micelles = float(np.mean(np.asarray(micelles) == prior_categories[1]))
            summary.append({"eps_nm": eps, "cutoff_nm": cutoff,
                            "off_layer_mean": float(np.mean(off_counts)),
                            "micelle_count_mean": float(np.mean(micelles)),
                            "category_change_p95_from_previous": changed,
                            "micelle_count_same_fraction_from_previous": same_micelles})
            prior_categories = (cats, np.asarray(micelles))
    return summary, details


def _select_cutoff(rows: list[dict], eps: float, cfg: ConvergenceConfig) -> tuple[float | None, bool]:
    subset = [r for r in rows if np.isclose(r["eps_nm"], eps)]
    values = [r["cutoff_nm"] for r in subset]
    stable_edges = [False] + [r["category_change_p95_from_previous"] < cfg.membership_tolerance and
                              r["micelle_count_same_fraction_from_previous"] >= .95
                              for r in subset[1:]]
    # Preferred local triplet 0.9/1.0/1.1 has two stable edges.
    try:
        i = next(i for i, x in enumerate(values) if np.isclose(x, 1.0))
        if i > 0 and i + 1 < len(values) and stable_edges[i] and stable_edges[i + 1]:
            return 1.0, True
    except StopIteration:
        pass
    point_good = [False] * len(values)
    for i in range(len(values)):
        point_good[i] = ((i == 0 or stable_edges[i]) and
                         (i == len(values) - 1 or stable_edges[i + 1]))
    candidates = [(a, b) for a, b in _runs(point_good) if b - a + 1 >= cfg.plateau_points]
    if not candidates:
        return None, False
    a, b = max(candidates, key=lambda ab: (ab[1] - ab[0], -ab[0]))
    return float(values[(a + b) // 2]), True


def _surface_scan(cache: _TrajectoryCache, classification: list, cfg: ConvergenceConfig,
                  selected: np.ndarray) -> tuple[list[dict], list[dict], list[dict]]:
    summary, frame_rows, holdout_rows = [], [], []
    for grid_size in cfg.grid_sizes:
        x = np.linspace(0, cache.box_nm[0], grid_size); y = np.linspace(0, cache.box_nm[1], grid_size)
        gx, gy = np.meshgrid(x, y); dx, dy = x[1] - x[0], y[1] - y[0]
        base: dict[tuple[int, int], np.ndarray] = {}
        train_base: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for fi in selected:
            side, _, inlier = classification[int(fi)]
            for side_value in (0, 1):
                points = cache.positions[fi][(side == side_value) & inlier]
                base[(int(fi), side_value)] = interpolate_surface(points, cache.box_nm, gx, gy, 0)
                if grid_size == max(cfg.grid_sizes) and len(points) >= 5:
                    rng = np.random.default_rng(cfg.seed + int(fi) * 2 + side_value)
                    perm = rng.permutation(len(points)); ntest = max(1, int(round(len(points) * cfg.holdout_fraction)))
                    train, test = points[perm[ntest:]], points[perm[:ntest]]
                    train_base[(int(fi), side_value)] = (
                        interpolate_surface(train, cache.box_nm, gx, gy, 0), test)
        for width in cfg.smoothing_widths_nm:
            side_values: dict[int, list[float]] = {0: [], 1: []}
            side_ads: dict[int, list[float]] = {0: [], 1: []}
            side_angles: dict[int, list[float]] = {0: [], 1: []}
            errors: dict[int, list[np.ndarray]] = {0: [], 1: []}
            for fi in selected:
                side, _, inlier = classification[int(fi)]
                for side_value in (0, 1):
                    surface = smooth_surface(base[(int(fi), side_value)], (width / dy, width / dx))
                    area = surface_area_nm2(gx, gy, surface)
                    count = int(((side == side_value) & inlier).sum())
                    normals = surface_normals(gx, gy, surface,
                                              side="upper" if side_value else "lower")
                    nz = np.abs(normals[..., 2]); angles = np.degrees(np.arccos(np.clip(nz, 0, 1)))
                    angle_mean = float(np.nanmean(angles)) if np.any(np.isfinite(angles)) else float("nan")
                    side_values[side_value].append(area)
                    side_ads[side_value].append(count / area if np.isfinite(area) and area > 0 else np.nan)
                    side_angles[side_value].append(angle_mean)
                    frame_rows.append({"grid_size": grid_size, "width_nm": width,
                                       "frame_index": int(fi), "time_ns": cache.times_ns[fi],
                                       "side": "upper" if side_value else "lower", "area_nm2": area,
                                       "adsorption_nm2": side_ads[side_value][-1],
                                       "normal_angle_mean_deg": angle_mean})
                    if grid_size == max(cfg.grid_sizes) and (int(fi), side_value) in train_base:
                        train_surface, test = train_base[(int(fi), side_value)]
                        fitted = smooth_surface(train_surface, (width / dy, width / dx))
                        pred = RegularGridInterpolator((y, x), fitted, bounds_error=False,
                                                       fill_value=np.nan)(np.c_[np.mod(test[:, 1], cache.box_nm[1]),
                                                                              np.mod(test[:, 0], cache.box_nm[0])])
                        valid = np.isfinite(pred)
                        if valid.any(): errors[side_value].append((pred[valid] - test[valid, 2]) ** 2)
            row = {"grid_size": grid_size, "width_nm": width}
            for sv, name in ((1, "upper"), (0, "lower")):
                vals = np.asarray(side_values[sv]); ads = np.asarray(side_ads[sv]); ang = np.asarray(side_angles[sv])
                row[f"{name}_area_mean_nm2"] = float(np.nanmean(vals))
                row[f"{name}_adsorption_mean_nm2"] = float(np.nanmean(ads))
                row[f"{name}_normal_angle_mean_deg"] = float(np.nanmean(ang))
                if grid_size == max(cfg.grid_sizes):
                    err = np.concatenate(errors[sv]) if errors[sv] else np.array([])
                    row[f"{name}_heldout_rmse_nm"] = float(np.sqrt(np.mean(err))) if len(err) else np.nan
            summary.append(row)
            if grid_size == max(cfg.grid_sizes):
                holdout_rows.append({k: v for k, v in row.items() if k in
                                     ("width_nm", "upper_heldout_rmse_nm", "lower_heldout_rmse_nm")})
    return summary, frame_rows, holdout_rows


def _select_width(surface_rows: list[dict], cfg: ConvergenceConfig) -> tuple[float | None, bool]:
    max_grid = max(cfg.grid_sizes); rows = [r for r in surface_rows if r["grid_size"] == max_grid]
    mins = {s: min(r[f"{s}_heldout_rmse_nm"] for r in rows) for s in ("upper", "lower")}
    for i in range(len(rows) - 2):
        base = rows[i]
        plateau = all(abs(rows[j][f"{s}_area_mean_nm2"] / base[f"{s}_area_mean_nm2"] - 1) <= cfg.area_tolerance
                      for j in (i + 1, i + 2) for s in ("upper", "lower"))
        guard = all(base[f"{s}_heldout_rmse_nm"] <= (1 + cfg.rmse_tolerance) * mins[s]
                    for s in ("upper", "lower"))
        if plateau and guard: return float(base["width_nm"]), True
    return None, False


def _select_grid(frame_rows: list[dict], width: float, cfg: ConvergenceConfig) -> tuple[int | None, bool, dict[int, dict[str, float]]]:
    max_grid = max(cfg.grid_sizes); stats: dict[int, dict[str, float]] = {}
    ref = {(r["frame_index"], r["side"]): r for r in frame_rows
           if r["grid_size"] == max_grid and np.isclose(r["width_nm"], width)}
    for grid in cfg.grid_sizes:
        area_errors = {"upper": [], "lower": []}
        adsorption_errors = {"upper": [], "lower": []}
        angle_errors = {"upper": [], "lower": []}
        for r in frame_rows:
            if r["grid_size"] == grid and np.isclose(r["width_nm"], width):
                rr = ref[(r["frame_index"], r["side"])]
                for field, target in (("area_nm2", area_errors),
                                      ("adsorption_nm2", adsorption_errors)):
                    rv = rr[field]
                    if np.isfinite(rv) and rv > 0 and np.isfinite(r[field]):
                        target[r["side"]].append(abs(r[field] / rv - 1))
                if np.isfinite(rr["normal_angle_mean_deg"]) and np.isfinite(r["normal_angle_mean_deg"]):
                    angle_errors[r["side"]].append(abs(r["normal_angle_mean_deg"] - rr["normal_angle_mean_deg"]))
        stats[grid] = {}
        for s in ("upper", "lower"):
            stats[grid][f"{s}_area_relative_error_p95"] = float(np.quantile(area_errors[s], .95)) if area_errors[s] else np.nan
            stats[grid][f"{s}_adsorption_relative_error_p95"] = float(np.quantile(adsorption_errors[s], .95)) if adsorption_errors[s] else np.nan
            stats[grid][f"{s}_normal_angle_error_p95_deg"] = float(np.quantile(angle_errors[s], .95)) if angle_errors[s] else np.nan
    for grid in cfg.grid_sizes:
        if all(stats[grid][f"{s}_area_relative_error_p95"] <= cfg.area_tolerance
               for s in ("upper", "lower")):
            return grid, True, stats
    return None, False, stats


def _analysis_from_cache(cache: _TrajectoryCache, config: AnalysisConfig,
                         classification: list | None = None, progress: bool = False) -> AnalysisResult:
    """Run the standard calculation from cached COM coordinates."""
    classification = classification or _classify(cache, config.dbscan_eps_nm, config.dbscan_min_samples)
    x = np.linspace(0, cache.box_nm[0], config.grid_size); y = np.linspace(0, cache.box_nm[1], config.grid_size)
    gx, gy = np.meshgrid(x, y); sigma = ((config.smoothing_width_nm / (y[1]-y[0]),
                                         config.smoothing_width_nm / (x[1]-x[0]))
                                        if config.smoothing_width_nm is not None else config.smoothing_sigma)
    memberships, metrics, aggregates = [], [], []
    windows: dict[int, dict[str, Any]] = {}
    residue_indices = np.arange(len(cache.resids), dtype=np.int32)
    for fi in tqdm(range(len(cache.positions)), desc="Selected full analysis", unit="frame", disable=not progress):
        positions = cache.positions[fi]; time = float(cache.times_ns[fi]); wi = _window_index(time, config.window_ns)
        side, labels, inlier = classification[fi]
        aid, kind, comps = cluster_aggregates(positions, cache.box_nm, ~inlier,
                                              config.aggregate_cutoff_nm, config.min_micelle_size)
        memberships.append(FrameMembership(fi, time, wi, residue_indices, cache.resids,
                                           positions.astype(np.float32), side, labels, inlier, aid, kind))
        for members in comps:
            aggregates.append(AggregateRecord(fi, time, wi, int(aid[members[0]]), str(kind[members[0]]),
                                               len(members), residue_indices[members].copy(), cache.resids[members].copy()))
        d = windows.setdefault(wi, {"surfaces": {0: [], 1: []}, "counts": {0: [], 1: []},
                                    "areas": {0: [], 1: []}, "ads": {0: [], 1: []},
                                    "micelles": [], "micellar": []})
        fa, fc, fad = {}, {}, {}
        for sv in (0, 1):
            selected = positions[(side == sv) & inlier]; surface = interpolate_surface(selected, cache.box_nm, gx, gy, sigma)
            area = surface_area_nm2(gx, gy, surface); ads = len(selected)/area if np.isfinite(area) and area > 0 else np.nan
            d["surfaces"][sv].append(surface); d["counts"][sv].append(len(selected)); d["areas"][sv].append(area); d["ads"][sv].append(ads)
            fa[sv], fc[sv], fad[sv] = area, len(selected), ads
        nmic = sum(len(c) >= config.min_micelle_size for c in comps); mm = sum(len(c) for c in comps if len(c) >= config.min_micelle_size)
        d["micelles"].append(nmic); d["micellar"].append(mm)
        metrics.append(FrameMetrics(fi, time, wi, fc[1], fc[0], fa[1], fa[0], fad[1], fad[0], nmic, mm,
                                    sum(len(c)==1 for c in comps), sum(1 < len(c) < config.min_micelle_size for c in comps)))
    sampled_end = cache.times_ns[-1] + (cache.interval_ns or 0)
    results = []
    for wi, d in sorted(windows.items()):
        means = {sv: np.nanmean(np.asarray(d["surfaces"][sv]), axis=0) for sv in (0, 1)}
        area = {sv: surface_area_nm2(gx, gy, means[sv]) for sv in (0, 1)}
        count = {sv: float(np.mean(d["counts"][sv])) for sv in (0, 1)}
        finite_mean = lambda v: float(np.nanmean(v)) if np.any(np.isfinite(v)) else np.nan
        results.append(WindowResult(wi, wi*config.window_ns, (wi+1)*config.window_ns,
                     _window_complete(wi, config.window_ns, sampled_end), len(d["counts"][0]),
                     means[1], means[0], area[1], area[0], count[1], count[0], count[1]/area[1], count[0]/area[0],
                     finite_mean(d["areas"][1]), finite_mean(d["areas"][0]), finite_mean(d["ads"][1]), finite_mean(d["ads"][0]),
                     int(np.isfinite(d["areas"][1]).sum()), int(np.isfinite(d["areas"][0]).sum()),
                     surface_normals(gx, gy, means[1], side="upper"), surface_normals(gx, gy, means[0], side="lower"),
                     float(np.mean(d["micelles"])), float(np.mean(d["micellar"]))))
    return AnalysisResult(config, cache.topology, cache.trajectory, cache.box_nm, gx, gy, cache.origin_ns,
                          cache.interval_ns, results, memberships, metrics, aggregates)


def _plots(output: Path, dbscan: list[dict], aggregates: list[dict], surfaces: list[dict],
           width: float, eps: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eps_values = [r["eps_nm"] for r in dbscan]
    fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(eps_values, [r["retention_mean"] for r in dbscan], "o-")
    ax.axhline(.99, color="k", ls="--"); ax.set(xlabel="DBSCAN eps (nm)", ylabel="Layer retention"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(output/"layer_retention.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    subset=[r for r in aggregates if np.isclose(r["eps_nm"], eps)]
    ax.plot([r["cutoff_nm"] for r in subset], [r["micelle_count_mean"] for r in subset], "o-")
    ax.set(xlabel="Aggregate cutoff (nm)", ylabel="Mean micelles/frame"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(output/"aggregate_sensitivity.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for side, color in (("upper", "tab:red"), ("lower", "tab:blue")):
        rows=[r for r in surfaces if r["grid_size"]==max(x["grid_size"] for x in surfaces)]
        axes[0].plot([r["width_nm"] for r in rows], [r[f"{side}_area_mean_nm2"] for r in rows], "o-", color=color, label=side)
        axes[1].plot([r["width_nm"] for r in rows], [r[f"{side}_heldout_rmse_nm"] for r in rows], "o-", color=color, label=side)
    axes[0].set_ylabel("Mean area (nm²)"); axes[1].set_ylabel("Held-out RMSE (nm)")
    for ax in axes: ax.set_xlabel("Smoothing width (nm)"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(output/"area_and_rmse.png", dpi=160); plt.close(fig)
    grids=sorted(set(r["grid_size"] for r in surfaces)); widths=sorted(set(r["width_nm"] for r in surfaces))
    arr=np.array([[next(r["upper_area_mean_nm2"] for r in surfaces if r["grid_size"]==g and np.isclose(r["width_nm"],w)) for w in widths] for g in grids])
    fig, ax=plt.subplots(figsize=(8,4)); im=ax.imshow(arr, aspect="auto", origin="lower", extent=[min(widths),max(widths),min(grids),max(grids)])
    ax.set(xlabel="Smoothing width (nm)", ylabel="Grid size", title="Upper mean area (nm²)"); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(output/"grid_smoothing_heatmap.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for side, color in (("upper", "tab:red"), ("lower", "tab:blue")):
        chosen = [r for r in surfaces if np.isclose(r["width_nm"], width)]
        axes[0].plot([r["grid_size"] for r in chosen],
                     [r[f"{side}_adsorption_mean_nm2"] for r in chosen], "o-", color=color, label=side)
        axes[1].plot([r["grid_size"] for r in chosen],
                     [r[f"{side}_normal_angle_mean_deg"] for r in chosen], "o-", color=color, label=side)
    axes[0].set_ylabel("Mean adsorption (molecules/nm²)")
    axes[1].set_ylabel("Mean normal tilt (degrees)")
    for ax in axes: ax.set_xlabel("Grid size"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(output/"adsorption_and_normals_convergence.png", dpi=160); plt.close(fig)


def _write_markdown_report(output: Path, summary: dict[str, Any]) -> None:
    choices = summary["formal_choices"]; converged = summary["converged"]
    lines = ["# mdsurf convergence report", "", f"Frames: {summary['n_frames']}; sampled surface frames: {len(summary['sampled_frame_indices'])}.", "",
             "## Parameter decisions", ""]
    for key in ("dbscan_eps_nm", "aggregate_cutoff_nm", "smoothing_width_nm", "grid_size"):
        state = "converged" if converged[key] else "not formally converged (provisional fallback used)"
        lines.append(f"- `{key}`: **{choices[key]}** — {state}.")
    lines += ["", "## Numerical diagnostics", "", "```json",
              json.dumps(summary["selection_diagnostics"], indent=2, default=_json_default), "```", "",
              f"The selected full analysis contains {summary['n_windows']} windows: "
              f"{summary['n_complete_windows']} complete windows contribute to mean/SEM. The incomplete final window is retained but excluded.", ""]
    (output / "CONVERGENCE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_convergence(topology: str | Path, trajectory: str | Path,
                    analysis_config: AnalysisConfig | None = None,
                    convergence_config: ConvergenceConfig | None = None, *,
                    output_dir: str | Path = "convergence_results", progress: bool = True) -> ConvergenceResult:
    """Scan clustering and surface parameters, select them, and run a cached full analysis."""
    ac = analysis_config or AnalysisConfig(); cc = convergence_config or ConvergenceConfig()
    output = Path(output_dir).expanduser().resolve(); output.mkdir(parents=True, exist_ok=True)
    cache = _load_cache(topology, trajectory, progress)
    classifications: dict[float, list] = {}
    dbscan_rows, dbscan_frames = [], []
    previous = None
    for eps in tqdm(cc.dbscan_eps_nm, desc="DBSCAN distance scan", unit="eps", disable=not progress):
        classes = _classify(cache, eps, ac.dbscan_min_samples); classifications[eps] = classes
        states = np.asarray([_state(s, i) for s, _, i in classes])
        retention = np.mean(states != 2, axis=1)
        transition = np.zeros(len(states)) if previous is None else np.mean(states != previous, axis=1)
        for fi in range(len(states)):
            dbscan_frames.append({"eps_nm": eps, "frame_index": fi, "time_ns": cache.times_ns[fi],
                                  "retention": retention[fi], "changed_from_previous": transition[fi]})
        dbscan_rows.append({"eps_nm": eps, "retention_mean": float(np.mean(retention)),
                            "retention_min": float(np.min(retention)),
                            "transition_p95_from_previous":
                                float(np.quantile(transition, .95)) if previous is not None else np.nan})
        previous = states
    for i, row in enumerate(dbscan_rows):
        row["transition_p95_to_next"] = (
            dbscan_rows[i + 1]["transition_p95_from_previous"]
            if i + 1 < len(dbscan_rows) else np.nan
        )
    eps_choice, eps_ok = _select_eps(dbscan_rows, cc)
    aggregate_rows, aggregate_details = _aggregate_scan(
        cache, classifications, cc, ac.min_micelle_size, progress
    )
    effective_eps = eps_choice if eps_ok else 1.0
    if effective_eps not in classifications: classifications[effective_eps] = _classify(cache, effective_eps, ac.dbscan_min_samples)
    cutoff_choice, cutoff_ok = _select_cutoff(aggregate_rows, effective_eps, cc)
    effective_cutoff = cutoff_choice if cutoff_ok else 1.0
    sampled = select_even_frames(len(cache.positions), cc.sample_frames)
    surface_rows, surface_frames, holdout = _surface_scan(cache, classifications[effective_eps], cc, sampled)
    width_choice, width_ok = _select_width(surface_rows, cc)
    if width_ok: effective_width = width_choice
    else:
        effective_width = min(holdout, key=lambda r: r["upper_heldout_rmse_nm"]**2 + r["lower_heldout_rmse_nm"]**2)["width_nm"]
    grid_choice, grid_ok, grid_stats = _select_grid(surface_frames, effective_width, cc)
    effective_grid = grid_choice if grid_ok else max(cc.grid_sizes)
    selected_config = replace(ac, dbscan_eps_nm=effective_eps, aggregate_cutoff_nm=effective_cutoff,
                              smoothing_width_nm=float(effective_width), grid_size=int(effective_grid))
    convergence = {"dbscan_eps_nm": eps_ok, "aggregate_cutoff_nm": cutoff_ok,
                   "smoothing_width_nm": width_ok, "grid_size": grid_ok}
    recommended = replace(ac, dbscan_eps_nm=eps_choice or ac.dbscan_eps_nm,
                          aggregate_cutoff_nm=cutoff_choice or ac.aggregate_cutoff_nm,
                          smoothing_width_nm=width_choice, grid_size=grid_choice or max(cc.grid_sizes))
    _write_rows(output/"dbscan_scan.csv", dbscan_rows); _write_rows(output/"dbscan_by_frame.csv.gz", dbscan_frames, gzip_output=True)
    _write_rows(output/"aggregate_distance_scan.csv", aggregate_rows); _write_rows(output/"aggregate_distance_by_frame.csv.gz", aggregate_details, gzip_output=True)
    _write_rows(output/"surface_convergence.csv", surface_rows); _write_rows(output/"surface_convergence_by_frame.csv.gz", surface_frames, gzip_output=True)
    _write_rows(output/"smoothing_holdout.csv", holdout)
    analysis = _analysis_from_cache(cache, selected_config, classifications[effective_eps], progress)
    analysis.write_report(output/"selected_analysis", progress=progress)
    selected_db = next(r for r in dbscan_rows if np.isclose(r["eps_nm"], effective_eps))
    selected_ag = [r for r in aggregate_rows if np.isclose(r["eps_nm"], effective_eps)]
    selected_surface = next(r for r in surface_rows if r["grid_size"] == max(cc.grid_sizes)
                            and np.isclose(r["width_nm"], effective_width))
    next_surfaces = [r for r in surface_rows if r["grid_size"] == max(cc.grid_sizes)
                     and r["width_nm"] > effective_width][:2]
    rmse_min = {s: min(r[f"{s}_heldout_rmse_nm"] for r in surface_rows
                       if r["grid_size"] == max(cc.grid_sizes)) for s in ("upper", "lower")}
    diagnostics = {
        "dbscan_retention_min": selected_db["retention_min"],
        "dbscan_transition_p95_to_next": selected_db["transition_p95_to_next"],
        "aggregate_neighbor_edges": [r for r in selected_ag if any(
            np.isclose(r["cutoff_nm"], x) for x in (effective_cutoff, effective_cutoff + .1))],
        "heldout_rmse_nm": {s: selected_surface[f"{s}_heldout_rmse_nm"] for s in ("upper", "lower")},
        "heldout_rmse_ratio_to_minimum": {s: selected_surface[f"{s}_heldout_rmse_nm"] / rmse_min[s]
                                           for s in ("upper", "lower")},
        "smoothing_area_relative_change": {
            s: [{"width_nm": r["width_nm"], "relative_change":
                 abs(r[f"{s}_area_mean_nm2"] / selected_surface[f"{s}_area_mean_nm2"] - 1)}
                for r in next_surfaces] for s in ("upper", "lower")
        },
        "selected_grid_errors": grid_stats[effective_grid],
    }
    summary = {"n_frames": len(cache.positions), "sampled_frame_indices": sampled.tolist(),
               "converged": convergence, "formal_choices": {"dbscan_eps_nm": eps_choice,
               "aggregate_cutoff_nm": cutoff_choice, "smoothing_width_nm": width_choice,
               "grid_size": grid_choice}, "selected_for_full_run": asdict(selected_config),
               "provisional": not all(convergence.values()), "grid_error_p95": grid_stats,
               "selection_diagnostics": diagnostics,
               "n_windows": len(analysis.windows), "n_complete_windows": sum(w.complete for w in analysis.windows)}
    with (output/"convergence_summary.json").open("w", encoding="utf-8") as f: json.dump(summary, f, indent=2, allow_nan=False, default=_json_default); f.write("\n")
    rec = asdict(recommended); rec["converged"] = convergence
    with (output/"recommended_config.json").open("w", encoding="utf-8") as f: json.dump(rec, f, indent=2, allow_nan=False, default=_json_default); f.write("\n")
    _plots(output, dbscan_rows, aggregate_rows, surface_rows, effective_width, effective_eps)
    _write_markdown_report(output, summary)
    return ConvergenceResult(output, recommended, selected_config, convergence, summary, analysis)
