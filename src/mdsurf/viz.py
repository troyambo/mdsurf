"""Optional interactive Plotly figures and GIF rendering (install mdsurf[viz])."""

from io import BytesIO
from pathlib import Path

import numpy as np

from .geometry import surface_normals
from .models import AnalysisResult, WindowResult


def _go():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError("Install mdsurf[viz] for 3D visualizations") from exc
    return go


def _window(result: AnalysisResult, index: int) -> WindowResult:
    for window in result.windows:
        if window.index == index:
            return window
    raise ValueError(f"window {index} is not in this result")


def _representative_frame(result: AnalysisResult, window: WindowResult):
    frames = [frame for frame in result.memberships if frame.window_index == window.index]
    if not frames:
        return None
    midpoint = (frames[0].time_ns + frames[-1].time_ns) / 2
    return min(frames, key=lambda frame: (abs(frame.time_ns - midpoint), frame.frame_index))


def _title(result: AnalysisResult, window: WindowResult) -> str:
    frame = _representative_frame(result, window)
    suffix = f"; COM frame {frame.frame_index} at {frame.time_ns:g} ns" if frame else ""
    return f"Mean surfaces {window.start_ns:g}-{window.end_ns:g} ns{suffix}"


def _normal_trace(result: AnalysisResult, window: WindowResult, side: str, stride: int):
    go = _go()
    normals = window.upper_normals if side == "upper" else window.lower_normals
    surface = window.upper_surface_nm if side == "upper" else window.lower_surface_nm
    if normals is None:
        normals = surface_normals(result.grid_x_nm, result.grid_y_nm, surface, side=side)
    sl = np.s_[:-1:stride, :-1:stride]
    selected = normals[sl]
    valid = np.all(np.isfinite(selected), axis=-1) & np.isfinite(surface[sl])
    color = "firebrick" if side == "upper" else "royalblue"
    return go.Cone(
        x=result.grid_x_nm[sl][valid], y=result.grid_y_nm[sl][valid], z=surface[sl][valid],
        u=selected[..., 0][valid], v=selected[..., 1][valid], w=selected[..., 2][valid],
        sizemode="absolute", sizeref=0.45, anchor="tail", showscale=False,
        colorscale=[[0, color], [1, color]], name=f"{side} normals",
    )


def _traces(
    result: AnalysisResult, window: WindowResult, *,
    show_aggregates: bool = True, show_normals: bool = False, normal_stride: int = 10,
):
    go = _go()
    traces = [
        go.Surface(x=result.grid_x_nm, y=result.grid_y_nm, z=window.lower_surface_nm,
                   colorscale="Blues", opacity=0.85, showscale=False, name="lower"),
        go.Surface(x=result.grid_x_nm, y=result.grid_y_nm, z=window.upper_surface_nm,
                   colorscale="Reds", opacity=0.85, showscale=False, name="upper"),
    ]
    if show_aggregates:
        frame = _representative_frame(result, window)
        sizes = {
            aggregate.aggregate_id: aggregate.n_molecules
            for aggregate in result.aggregates
            if frame is not None and aggregate.frame_index == frame.frame_index
        }
        for kind, name, color in (
            ("monomer", "monomers", "orange"),
            ("subaggregate", "small aggregates", "purple"),
            ("micelle", "micelles", "black"),
        ):
            if frame is None:
                points = np.empty((0, 3))
                custom = np.empty((0, 3), dtype=object)
            else:
                kinds = frame.aggregate_kind
                if kinds is None:
                    kinds = np.where(frame.inlier, "", "monomer")
                mask = (~frame.inlier) & (kinds == kind)
                points = frame.positions_nm[mask]
                ids = (
                    frame.aggregate_id[mask] if frame.aggregate_id is not None
                    else np.full(len(points), -1)
                )
                custom = np.column_stack((
                    frame.residue_indices[mask], ids,
                    [sizes.get(int(aggregate_id), 1) for aggregate_id in ids],
                ))
            traces.append(go.Scatter3d(
                x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
                marker=dict(size=4 if kind == "micelle" else 3, color=color), name=name,
                customdata=custom,
                hovertemplate=("residue index: %{customdata[0]}<br>"
                               "aggregate ID: %{customdata[1]}<br>"
                               "molecules: %{customdata[2]}<extra></extra>"),
            ))
    if show_normals:
        traces.extend([
            _normal_trace(result, window, "lower", normal_stride),
            _normal_trace(result, window, "upper", normal_stride),
        ])
    return traces


def _layout(result: AnalysisResult, title: str):
    go = _go()
    x, y, z = result.box_nm
    return go.Layout(
        title=title,
        scene=dict(
            xaxis=dict(title="X (nm)", range=[0, x]),
            yaxis=dict(title="Y (nm)", range=[0, y]),
            zaxis=dict(title="Z (nm)", range=[0, z]),
            aspectmode="data", camera=dict(projection=dict(type="orthographic")),
        ),
        width=900, height=700,
    )


def make_surface_figure(
    result: AnalysisResult, *, show_normals: bool = False, normal_stride: int = 10
):
    """Build a window slider with mean surfaces and one representative COM frame."""
    if normal_stride < 1:
        raise ValueError("normal_stride must be at least 1")
    if not result.windows:
        raise ValueError("result has no windows to visualize")
    go = _go()
    frames = [
        go.Frame(
            name=str(window.index),
            data=_traces(result, window, show_normals=show_normals,
                         normal_stride=normal_stride),
            layout=go.Layout(title=_title(result, window)),
        )
        for window in result.windows
    ]
    first = result.windows[0]
    fig = go.Figure(data=frames[0].data, frames=frames,
                    layout=_layout(result, _title(result, first)))
    fig.update_layout(
        updatemenus=[dict(type="buttons", buttons=[dict(
            label="Play", method="animate",
            args=[None, {"frame": {"duration": 400, "redraw": True}}],
        )])],
        sliders=[dict(steps=[dict(
            method="animate", label=f"{window.start_ns:g}-{window.end_ns:g}",
            args=[[str(window.index)], {"mode": "immediate", "frame": {"duration": 0}}],
        ) for window in result.windows])],
    )
    return fig


def make_atom_figure(result: AnalysisResult, window_index: int):
    """Overlay a window's surfaces with circular-mean XY atom positions."""
    go = _go()
    import MDAnalysis as mda

    window = _window(result, window_index)
    frame_indices = [f.frame_index for f in result.memberships if f.window_index == window_index]
    if not frame_indices:
        raise ValueError(f"window {window_index} has no frames")
    universe = mda.Universe(str(result.topology), str(result.trajectory))
    n_atoms = len(universe.atoms)
    sin_sum = np.zeros((n_atoms, 2))
    cos_sum = np.zeros((n_atoms, 2))
    z_sum = np.zeros(n_atoms)
    for index in frame_indices:
        positions_nm = universe.trajectory[index].positions * 0.1
        theta = 2 * np.pi * np.mod(positions_nm[:, :2], result.box_nm[:2]) / result.box_nm[:2]
        sin_sum += np.sin(theta)
        cos_sum += np.cos(theta)
        z_sum += positions_nm[:, 2]
    mean_xy = np.mod(np.arctan2(sin_sum, cos_sum), 2 * np.pi) * result.box_nm[:2] / (2 * np.pi)
    names = np.asarray(universe.atoms.names).astype(str)
    colors = np.full(n_atoms, "silver", dtype=object)
    colors[np.char.startswith(names, "C")] = "orange"
    colors[np.char.startswith(names, "O")] = "limegreen"
    colors[names == "OH"] = "red"
    atoms = go.Scatter3d(
        x=mean_xy[:, 0], y=mean_xy[:, 1], z=z_sum / len(frame_indices),
        mode="markers", marker=dict(size=2, color=colors), name="averaged atoms",
    )
    return go.Figure(
        data=[atoms, *_traces(result, window, show_aggregates=False)],
        layout=_layout(result, f"Averaged atoms and surfaces: {window.start_ns:g}-{window.end_ns:g} ns"),
    )


def save_gif(result: AnalysisResult, path: str | Path, fps: float = 2.0) -> Path:
    """Render window surfaces as a GIF; requires a working Kaleido renderer."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    go = _go()
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise ImportError("Install mdsurf[viz] for GIF rendering") from exc
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(target, mode="I", duration=1.0 / fps) as writer:
        for window in result.windows:
            fig = go.Figure(data=_traces(result, window),
                            layout=_layout(result, _title(result, window)))
            try:
                png = fig.to_image(format="png", width=900, height=700, scale=1)
            except Exception as exc:
                raise RuntimeError("Plotly image export failed; check Kaleido/browser installation") from exc
            writer.append_data(imageio.imread(BytesIO(png)))
    return target
