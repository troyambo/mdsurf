# mdsurf

`mdsurf` reconstructs two surfactant monolayer height fields from molecular-dynamics trajectories. It provides periodic XY surfaces, unit normals, triangulated areas, molecule membership, and windowed adsorption reports. Framewise mode exports instantaneous surfaces without temporal averaging. **It does not calculate stress or interfacial tension.**

## Install

Python 3.11+ is required. From this repository:

```bash
python -m pip install -e .
python -m pip install -e '.[viz]'  # optional Plotly figures
```

Input trajectories are not distributed. Topology and trajectory must describe the same atoms in the same order, with one surfactant molecule per residue. The topology must provide correct masses; guessed GRO bead masses may produce wrong centers of mass. Check masses against your force field.

## Windowed analysis

```bash
mdsurf analyze --topology surfactants.tpr --trajectory surfactants.xtc \
  --output-dir analysis --window-ns 1 --eps-nm 1.1 \
  --grid-size 132 --smoothing-width-nm 0.5
mdsurf converge --topology surfactants.tpr --trajectory surfactants.xtc \
  --output-dir convergence
```

```python
from mdsurf import AnalysisConfig, analyze

result = analyze("surfactants.tpr", "surfactants.xtc",
                 AnalysisConfig(window_ns=1, smoothing_width_nm=0.5))
print(result.windows[0].upper_normals.shape)
result.write_report("analysis")
```

Reports include `windows.csv`, `frames.csv`, `membership.csv.gz`, `surfaces.npz`, `summary.json`, and trend plots. Window surfaces are *height-averaged* before their areas and normals are computed. Their area differs from the mean instantaneous area. Lengths are in nm, areas in nm², times in ns, and adsorption in molecules/nm². Incomplete windows are recorded but excluded from complete-window statistics. Use `mdsurf analyze --help` for all options.

## Instantaneous surfaces

```bash
mdsurf frames --topology surfactants.tpr --trajectory surfactants.xtc \
  --output surfaces.nc --stride 10 --grid-size 132 \
  --eps-nm 1.1 --min-samples 5 --smoothing-width-nm 0.5
```

`--stride 10` selects every tenth *source frame*, not necessarily every 10 ps. `--start-ps` is inclusive and `--stop-ps` exclusive; both use absolute trajectory times. `--z-shift-nm` changes the temporary Z seam for reconstruction; heights are returned to original box coordinates. Select this only after checking your geometry. Missing, crossing, or seam-spanning surfaces cause an error, and output files are never overwritten.

```python
from mdsurf import FrameConfig, iter_surfaces, write_frames_netcdf

frames = iter_surfaces("surfactants.tpr", "surfactants.xtc",
                       FrameConfig(smoothing_width_nm=0.5, grid_size=132), stride=10)
write_frames_netcdf(frames, "surfaces.nc")
```

NetCDF contains absolute `time_ps`, unique periodic `x_nm`/`y_nm` nodes, upper/lower heights, three normal components per surface, vertex-area weights, and total surface areas. `grid_size=132` yields 131×131 unique nodes; the repeated edge is omitted. Area weights sum to the triangulated area. Frames are streamed rather than accumulated in memory.

Gaussian smoothing width is a model parameter, not a universal constant. Validate it using held-out COM height error, area and normal sensitivity, and grid refinement. The C10E6-specific 0.5 nm is an example, not a default.

## Scope and limitations

The method assumes two roughly planar interfaces representable as single-valued heights `z(x,y)`. It cannot represent overhangs, closed surfaces, or arbitrary curved membranes. Only constant orthorhombic boxes are supported. XY is periodic; Z periodicity needs a seam that does not intersect a surface. Molecules are reconstructed across XY boundaries for mass-weighted COM calculation. Normals point toward +Z for the upper and −Z for the lower surface. Stress integration and its choice of path, width, and reference plane are separate scientific analyses.

## Development and citation

Run `python -m unittest discover -s tests -v`. Build distributions with `python -m build`, then install the wheel in a clean environment and run `mdsurf --help` outside this source tree. Please cite the software using [`CITATION.cff`](CITATION.cff). MIT license: [`LICENSE`](LICENSE).

`python examples/synthetic_geometry.py` demonstrates a periodic wavy surface without any trajectory data. `examples/quickstart.py` accepts your own topology, trajectory, and output directory.
