"""Interactive views of the two reconstructed surfaces"""

from io import BytesIO
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from .geometry import surface_normals
from .models import AnalysisResult, WindowResult


def _middle_frame(result: AnalysisResult, window: WindowResult):
    frames = [frame for frame in result.memberships if frame.window_index == window.index]
    if not frames:
        return None
    midpoint = (frames[0].time + frames[-1].time) / 2
    return min(frames, key=lambda frame: (abs(frame.time - midpoint), frame.frame_index))


def _window_title(window: WindowResult) -> str:
    return (f"{window.start:g}-{window.end:g} ns | "
            f"upper {window.area_upper:.1f}, lower {window.area_lower:.1f} nm²")


def _box_trace(box):
    x, y, z = box
    corners = [(0, 0), (x, 0), (x, y), (0, y), (0, 0)]
    bx, by, bz = [], [], []
    for height in (0, z):
        bx += [p[0] for p in corners] + [None]
        by += [p[1] for p in corners] + [None]
        bz += [height] * 5 + [None]
    for cx, cy in corners[:-1]:
        bx += [cx, cx, None]
        by += [cy, cy, None]
        bz += [0, z, None]
    return go.Scatter3d(x=bx, y=by, z=bz, mode="lines",
                        line=dict(color="black", width=3),
                        name="simulation box", showlegend=False)


def _normal_trace(result: AnalysisResult, window: WindowResult, side: str, stride: int):
    normals = window.upper_normals if side == "upper" else window.lower_normals
    surface = window.upper_surface if side == "upper" else window.lower_surface
    if normals is None:
        normals = surface_normals(result.grid_x, result.grid_y, surface, side=side)
    sl = np.s_[:-1:stride, :-1:stride]
    selected = normals[sl]
    valid = np.all(np.isfinite(selected), axis=-1) & np.isfinite(surface[sl])
    color = "firebrick" if side == "upper" else "royalblue"
    return go.Cone(
        x=result.grid_x[sl][valid], y=result.grid_y[sl][valid], z=surface[sl][valid],
        u=selected[..., 0][valid], v=selected[..., 1][valid], w=selected[..., 2][valid],
        sizemode="absolute", sizeref=0.45, anchor="tail", showscale=False,
        colorscale=[[0, color], [1, color]], name=f"{side} normals",
    )


def _surface_traces(
    result: AnalysisResult, window: WindowResult, *,
    show_aggregates: bool = True, show_normals: bool = False, normal_stride: int = 10,
):
    traces = [
        go.Surface(x=result.grid_x, y=result.grid_y, z=window.lower_surface,
                   colorscale="Blues", opacity=0.9, showscale=False, name="lower"),
        go.Surface(x=result.grid_x, y=result.grid_y, z=window.upper_surface,
                   colorscale="Reds", opacity=0.9, showscale=False, name="upper"),
    ]
    if show_aggregates:
        frame = _middle_frame(result, window)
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
                points = frame.positions[mask]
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
    traces.append(_box_trace(result.box))
    return traces


def _figure_layout(result: AnalysisResult, title: str):
    x, y, z = result.box
    return go.Layout(
        annotations=[dict(text=f"<b>{title}</b>", x=0.5, y=0.03,
                          xref="paper", yref="paper", showarrow=False,
                          font=dict(size=18, color="black"))],
        paper_bgcolor="white",
        scene=dict(
            xaxis=dict(visible=False, range=[0, x]),
            yaxis=dict(visible=False, range=[0, y]),
            zaxis=dict(visible=False, range=[0, z]),
            bgcolor="white",
            aspectmode="manual",
            aspectratio=dict(x=0.2, y=0.2, z=0.2*z/x),
            camera=dict(eye=dict(x=1.2, y=2.2, z=0.8),
                        up=dict(x=0, y=0, z=1),
                        projection=dict(type="orthographic")),
        ),
        width=700, height=1100, margin=dict(l=0, r=0, t=0, b=70),
    )


def make_surface_figure(
    result: AnalysisResult, *, show_normals: bool = False,
    show_aggregates: bool = True, normal_stride: int = 10
):
    """Show complete time windows with a slider; optionally add normal arrows"""
    if normal_stride < 1:
        raise ValueError("normal_stride must be at least 1")
    windows = [window for window in result.windows if window.complete]
    if not windows:
        raise ValueError("result has no complete windows to visualize")
    frames = [
        go.Frame(
            name=str(window.index),
            data=_surface_traces(result, window, show_aggregates=show_aggregates,
                                 show_normals=show_normals, normal_stride=normal_stride),
            layout=go.Layout(annotations=_figure_layout(result, _window_title(window)).annotations),
        )
        for window in windows
    ]
    first = windows[0]
    fig = go.Figure(data=frames[0].data, frames=frames,
                    layout=_figure_layout(result, _window_title(first)))
    fig.update_layout(
        updatemenus=[dict(type="buttons", showactive=False, buttons=[
            dict(label="Play", method="animate",
                 args=[None, {"frame": {"duration": 500, "redraw": True},
                              "fromcurrent": True}]),
            dict(label="Pause", method="animate",
                 args=[[None], {"mode": "immediate", "frame": {"duration": 0}}]),
        ])],
        sliders=[dict(steps=[dict(
            method="animate", label=f"{window.start:g}-{window.end:g}",
            args=[[str(window.index)], {"mode": "immediate", "frame": {"duration": 0},
                                        "transition": {"duration": 0}}],
        ) for window in windows], currentvalue={"prefix": "Window (ns): "})],
    )
    return fig


def save_gif(result: AnalysisResult, path: str | Path, fps: float = 2.0) -> Path:
    """Render the window sequence as a GIF (requires Kaleido)"""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise ImportError("Install mdsurf[viz] for GIF rendering") from exc
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(target, mode="I", duration=1.0 / fps) as writer:
        for window in (w for w in result.windows if w.complete):
            fig = go.Figure(data=_surface_traces(result, window),
                            layout=_figure_layout(result, _window_title(window)))
            try:
                png = fig.to_image(format="png", width=900, height=700, scale=1)
            except Exception as exc:
                raise RuntimeError("Plotly image export failed; check Kaleido/browser installation") from exc
            writer.append_data(imageio.imread(BytesIO(png)))
    return target
