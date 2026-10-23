"""Run mdsurf on a user-provided surfactant-only topology and trajectory."""

import argparse

from mdsurf import AnalysisConfig, analyze


parser = argparse.ArgumentParser()
parser.add_argument("topology")
parser.add_argument("trajectory")
parser.add_argument("output_dir")
args = parser.parse_args()

result = analyze(args.topology, args.trajectory,
                 AnalysisConfig(window_ns=1.0, smoothing_width_nm=0.5), progress=True)
result.write_report(args.output_dir)
