# mdsurf

`mdsurf` reconstructs the upper and lower surfactant monolayers from an MD trajectory. It treats each interface as a periodic height field, then calculates its normals and triangulated area. You can reconstruct individual frames or average the height fields over time windows. The package also records which molecules belong to each layer and reports adsorption. It does not calculate stress or interfacial tension.

## Install

Python 3.11 or newer is required. From the repository root:

```bash
python -m pip install -e .
python -m pip install -e '.[viz]'  # optional Plotly figures
```

The `examples/` directory includes small surfactant-only C10E6 and C13E5 trajectories. The topology and trajectory must contain the same atoms in the same order, with one surfactant molecule per residue. For quantitative work, use a topology with the bead masses from your force field. GRO files do not carry these masses; the C13E5 example therefore has a clear mass limitation.

## Windowed analysis

```bash
mdsurf analyze --top surfactants.tpr --traj surfactants.xtc \
  --out_dir analysis --window 1 --eps 1.1 \
  --grid-size 132 --smooth-width 0.5
mdsurf converge --top surfactants.tpr --traj surfactants.xtc \
  --out_dir convergence
```

```python
from mdsurf import AnalysisConfig, analyze

result = analyze("surfactants.tpr", "surfactants.xtc",
                 AnalysisConfig(window=1, smoothing_width=0.5))
print(result.windows[0].upper_normals.shape)
result.write_report("analysis")
```

The report contains `windows.csv`, `frames.csv`, `membership.csv.gz`, `surfaces.npz`, `summary.json`, and plots. For each window, heights are averaged first; normals and area are calculated from that mean surface. The mean instantaneous area is also reported. A short final window remains in the report but is excluded from summary statistics and interactive plots.

Names of fields and output keys do not include units. In the Python API, `window`, `start`, `end`, `time_origin`, `sample_interval`, and the times in the windowed CSV files are in **ns**. `box`, `grid_x`, `grid_y`, heights, `dbscan_eps`, `aggregate_cutoff`, and `smoothing_width` are in **nm**. Areas are in **nm²**, adsorption in **molecules/nm²**, and normals have unit length. The `units` entry in `summary.json` records these units.

`mdsurf converge` scans the DBSCAN radius on all frames, then checks aggregate distances at the selected radius. It tests smoothing widths on the finest grid and compares grid sizes at the selected width. The parameters used for its final full analysis are in `convergence_summary.json` under `selected_for_full_run`; `converged` marks provisional choices. CSV files contain the scan data and four PNG files show the main trends. The grid is selected by area stability; normal-angle differences are reported for you to inspect separately. Use a new output directory for each run.

## Instantaneous surfaces

```bash
mdsurf frames --top surfactants.tpr --traj surfactants.xtc \
  --output surfaces.nc --stride 10 --grid-size 132 \
  --eps 1.1 --min-samples 5 --smooth-width 0.5
```

`--stride 10` means every tenth frame in the source trajectory, not necessarily every 10 ps. `--start` includes its boundary; `--stop` excludes it. Both refer to absolute trajectory times in **ps**. Each surface must lie away from the periodic Z seam; incomplete or implausibly broad height fields are rejected. An existing NetCDF file will not be overwritten.

```python
from mdsurf import FrameConfig, iter_surf, write_frames_netcdf

frames = iter_surf("surfactants.tpr", "surfactants.xtc",
                   FrameConfig(smoothing_width=0.5, grid_size=132), stride=10)
write_frames_netcdf(frames, "surfaces.nc")
```

The NetCDF file stores absolute `time` in **ps**, unique periodic `x` and `y` nodes and heights in **nm**, all six dimensionless normal components, and vertex-area weights and total areas in **nm²**. Each NetCDF variable has a `units` attribute. With `grid_size=132`, the stored grid has 131×131 unique nodes; the repeated periodic edge is left out. Vertex-area weights sum to the triangulated area. Frames are written as they are processed rather than held in memory.

Smoothing width affects both the apparent roughness and the area. The windowed analysis defaults to 0.8 nm, matching the included notebooks. Choose it for a new system with `mdsurf converge`, which checks held-out COM height error and how areas and normals change with width and grid spacing. The 0.5 nm shown in the commands is only an example.

## Scope and limitations

The method assumes two interfaces that can each be written as a single height `z(x,y)`. It cannot describe overhangs or closed surfaces. The box must be orthorhombic and constant in size. Molecules split across periodic X, Y, or Z edges are joined for the mass-weighted COM; off-layer aggregates also use periodic 3D distances. Each surface still needs a Z seam away from it. Upper normals point toward +Z and lower normals toward −Z. Stress integration is a separate calculation.

## Development and citation

Run the tests with `python -m unittest discover -s tests -v`. To check a release build, run `python -m build`, install the wheel in a clean environment, and try `mdsurf --help` outside the source tree. Citation details are in [`CITATION.cff`](CITATION.cff); the code is under the [MIT license](LICENSE).

`examples/quickstart.py` runs the windowed analysis on files you supply. The [C10E6 notebook](examples/C10E6_50ns/C10E6_50ns.ipynb) and [C13E5 notebook](examples/C13E5_200ns/C13E5_200ns.ipynb) use the Python API directly and show interactive surfaces and normals. C13E5 also shows off-layer micelle groups.
