"""Run a one-nanosecond window analysis on your own trajectory

Example:
    python examples/quickstart.py surfactants.tpr surfactants.xtc analysis_out

The topology and trajectory must contain the same surfactant atoms in the same
order. Use a topology with the correct bead masses for molecular COMs
"""

import argparse

from mdsurf import AnalysisConfig, analyze  # Public configuration and analysis API


# Read the input paths and the destination for the report from the command line
parser = argparse.ArgumentParser()
parser.add_argument("topology")    # For example, a surfactant-only TPR
parser.add_argument("trajectory")  # A matching XTC, with atoms in topology order
parser.add_argument("output_dir")  # New or existing directory for report files
args = parser.parse_args()

# Average heights over 1 ns windows. The 0.5 nm spatial smoothing width is an
# example, not a universal setting; check its sensitivity for your system
config = AnalysisConfig(window=1.0, smoothing_width=0.5)

# Process the trajectory. This returns results in memory and shows frame progress
result = analyze(args.topology, args.trajectory, config, progress=True)

# Save tables, reconstructed surfaces, summary data, and plots to output_dir
result.write_report(args.output_dir)
