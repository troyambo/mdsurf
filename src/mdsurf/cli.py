"""Command-line interface for windowed and per-frame reconstruction"""

import argparse

from .analysis import analyze, iter_surf
from .models import AnalysisConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mdsurf", description="Reconstruct surfactant monolayers from an MD trajectory"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("analyze", help="average surfaces in time windows and write a report")
    run.add_argument("--top", required=True, help="topology containing the surfactant atoms")
    run.add_argument("--traj", required=True, help="trajectory with matching atoms and order")
    run.add_argument("--out_dir", required=True)
    run.add_argument("--window", type=float, default=3.0, help="window length in ns")
    run.add_argument("--eps", type=float, default=1.0, help="DBSCAN radius in nm")
    run.add_argument("--min-samples", type=int, default=5)
    run.add_argument("--aggregate-cutoff", type=float, default=1.0,
                     help="COM contact radius for off-layer aggregates (default: 1.0 nm)")
    run.add_argument("--min_micelle", type=int, default=5,
                     help="minimum molecules in an operational micelle (default: 5)")
    run.add_argument("--grid-size", type=int, default=100)
    run.add_argument("--smooth-width", dest="smoothing_width", type=float, default=0.8,
                     help="Gaussian width in nm (default: 0.8)")
    run.add_argument("--no-progress", action="store_true", help="hide frame progress")
    converge = sub.add_parser("converge", help="scan parameters and run the selected analysis")
    converge.add_argument("--top", required=True, help="topology containing the surfactant atoms")
    converge.add_argument("--traj", required=True, help="trajectory with matching atoms and order")
    converge.add_argument("--out_dir", required=True)
    converge.add_argument("--window", type=float, default=3.0, help="window length in ns")
    converge.add_argument("--min-samples", type=int, default=5)
    converge.add_argument("--min_micelle", type=int, default=5)
    converge.add_argument("--sample-frames", type=int, default=25)
    converge.add_argument("--no-progress", action="store_true", help="hide progress bars")
    frame = sub.add_parser("frames", help="export instantaneous surfaces to NetCDF")
    frame.add_argument("--top", required=True)
    frame.add_argument("--traj", required=True)
    frame.add_argument("--output", required=True)
    frame.add_argument("--smooth-width", dest="smoothing_width", required=True, type=float)
    frame.add_argument("--grid-size", type=int, default=100)
    frame.add_argument("--eps", type=float, default=1.0, help="DBSCAN radius in nm")
    frame.add_argument("--min-samples", type=int, default=5)
    frame.add_argument("--stride", type=int, default=1, help="keep every Nth source frame")
    frame.add_argument("--start", type=float, help="inclusive absolute start time in ps")
    frame.add_argument("--stop", type=float, help="exclusive absolute end time in ps")
    args = parser.parse_args(argv)
    try:
        if args.command == "frames":
            from .models import FrameConfig
            from .report import write_frames_netcdf
            cfg = FrameConfig(args.smoothing_width, args.grid_size, args.eps,
                              args.min_samples)
            frames = iter_surf(args.top, args.traj, cfg,
                               stride=args.stride, start=args.start,
                               stop=args.stop)
            print(f"Surfaces: {write_frames_netcdf(frames, args.output)}")
            return 0
        if args.command == "converge":
            from .convergence import ConvergenceConfig, run_conv

            result = run_conv(
                args.top, args.traj,
                AnalysisConfig(window=args.window, dbscan_min_samples=args.min_samples,
                               min_micelle_size=args.min_micelle),
                ConvergenceConfig(sample_frames=args.sample_frames),
                output_dir=args.out_dir, progress=not args.no_progress,
            )
            status = "converged" if all(result.convergence.values()) else "provisional"
            print(f"Convergence study complete ({status}). Report: {result.output_dir}")
            return 0
        config = AnalysisConfig(
            window=args.window,
            dbscan_eps=args.eps,
            dbscan_min_samples=args.min_samples,
            aggregate_cutoff=args.aggregate_cutoff,
            min_micelle_size=args.min_micelle,
            grid_size=args.grid_size,
            smoothing_width=args.smoothing_width,
        )
        result = analyze(args.top, args.traj, config, progress=not args.no_progress)
        output = result.write_report(args.out_dir, progress=not args.no_progress)
    except (ValueError, FileNotFoundError, OSError) as exc:
        parser.exit(2, f"mdsurf: {exc}\n")
    print(f"Analyzed {len(result.memberships)} frames in {len(result.windows)} windows. Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
