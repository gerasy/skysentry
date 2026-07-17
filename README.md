# SkySentry

Streaming anomaly detection for drone telemetry: PX4 flight logs replayed as
MAVLink over UDP, ingested by a Rust service that windows the stream and calls
a Python ML scorer (IsolationForest + LSTM autoencoder) in-process via PyO3.

Work in progress. See `make help` once the build lands.
