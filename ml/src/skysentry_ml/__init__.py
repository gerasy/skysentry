"""skysentry-ml: windowed anomaly detection for fused drone telemetry.

The package consumes windows produced by skysentry-core (protobuf `Window`
records, either live across the PyO3 boundary or captured to disk), extracts
features, trains two detectors, and calibrates their operating thresholds.
"""

__version__ = "0.1.0"
