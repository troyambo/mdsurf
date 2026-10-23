"""Command line entry point."""

import argparse

from .analysis import analyze
from .models import AnalysisConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mdsurf", description="MD surfactant surface analysis")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("analyze", help="analyze GRO/XTC and write a report")
    run.add_argument("--topology", required=True, help="surfactant-only GRO topology")
    run.add_argument("--trajectory", required=True, help="matching XTC trajectory")
    run.add_argument("--output-dir", required=True)
    run.add_argument("--window-ns", type=float, default=3.0)
    run.add_argument("--eps-nm", type=float, default=1.0)
    run.add_argument("--min-samples", type=int, default=5)
    run.add_argument("--aggregate-cutoff-nm", type=float, default=1.0,
                     help="COM contact radius for off-layer aggregates (default: 1.0 nm)")
    run.add_argument("--min-micelle-size", type=int, default=5,
                     help="minimum molecules in an operational micelle (default: 5)")
    run.add_argument("--grid-size", type=int, default=100)
    run.add_argument("--smoothing-sigma", type=float, default=1.5,
                     help="legacy Gaussian width in grid cells (default: 1.5)")
    run.add_argument("--smoothing-width-nm", type=float,
                     help="Gaussian width in nm; overrides --smoothing-sigma")
    run.add_argument("--validate-smoothing", action="store_true",
                     help="held-out COM test and area sensitivity across widths")
    run.add_argument("--no-progress", action="store_true", help="hide frame progress")
    converge = sub.add_parser("converge", help="scan parameters and run the selected analysis")
    converge.add_argument("--topology", required=True, help="surfactant-only GRO topology")
    converge.add_argument("--trajectory", required=True, help="matching XTC trajectory")
    converge.add_argument("--output-dir", required=True)
    converge.add_argument("--window-ns", type=float, default=3.0)
    converge.add_argument("--min-samples", type=int, default=5)
    converge.add_argument("--min-micelle-size", type=int, default=5)
    converge.add_argument("--sample-frames", type=int, default=25)
    converge.add_argument("--no-progress", action="store_true", help="hide progress bars")
    frame = sub.add_parser("frames", help="export instantaneous surfaces to NetCDF")
    frame.add_argument("--topology", required=True)
    frame.add_argument("--trajectory", required=True)
    frame.add_argument("--output", required=True)
    frame.add_argument("--smoothing-width-nm", required=True, type=float)
    frame.add_argument("--grid-size", type=int, default=100)
    frame.add_argument("--eps-nm", type=float, default=1.0)
    frame.add_argument("--min-samples", type=int, default=5)
    frame.add_argument("--z-shift-nm", type=float, default=0.0)
    frame.add_argument("--stride", type=int, default=1, help="keep every Nth source frame")
    frame.add_argument("--start-ps", type=float)
    frame.add_argument("--stop-ps", type=float, help="exclusive absolute end time")
    args = parser.parse_args(argv)
    try:
        if args.command == "frames":
            from .framewise import FrameConfig, iter_surfaces, write_frames_netcdf
            cfg = FrameConfig(args.smoothing_width_nm, args.grid_size, args.eps_nm,
                              args.min_samples, args.z_shift_nm)
            frames = iter_surfaces(args.topology, args.trajectory, cfg,
                                   stride=args.stride, start_ps=args.start_ps,
                                   stop_ps=args.stop_ps)
            print(f"Surfaces: {write_frames_netcdf(frames, args.output)}")
            return 0
        if args.command == "converge":
            from .convergence import ConvergenceConfig, run_convergence

            result = run_convergence(
                args.topology, args.trajectory,
                AnalysisConfig(window_ns=args.window_ns, dbscan_min_samples=args.min_samples,
                               min_micelle_size=args.min_micelle_size),
                ConvergenceConfig(sample_frames=args.sample_frames),
                output_dir=args.output_dir, progress=not args.no_progress,
            )
            status = "converged" if all(result.convergence.values()) else "provisional"
            print(f"Convergence study complete ({status}). Report: {result.output_dir}")
            return 0
        config = AnalysisConfig(
            window_ns=args.window_ns,
            dbscan_eps_nm=args.eps_nm,
            dbscan_min_samples=args.min_samples,
            aggregate_cutoff_nm=args.aggregate_cutoff_nm,
            min_micelle_size=args.min_micelle_size,
            grid_size=args.grid_size,
            smoothing_sigma=args.smoothing_sigma,
            smoothing_width_nm=args.smoothing_width_nm,
        )
        result = analyze(args.topology, args.trajectory, config, progress=not args.no_progress)
        output = result.write_report(args.output_dir, progress=not args.no_progress,
                                     validate_smoothing=args.validate_smoothing)
    except (ValueError, FileNotFoundError, OSError) as exc:
        parser.exit(2, f"mdsurf: {exc}\n")
    print(f"Analyzed {len(result.memberships)} frames in {len(result.windows)} windows. Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
