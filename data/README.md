# Flight data

All flight logs are real, public PX4 ULog files.

| file | source | duration | role |
|---|---|---|---|
| `mic_train_deb9e967.ulg` | [Flight Review `deb9e967`](https://review.px4.io/plot_app?log=deb9e967-af45-454e-882c-e3441d8315e7) | 599 s | training + calibration tail |
| `mic_train2_4f1bc6e0.ulg` | [Flight Review `4f1bc6e0`](https://review.px4.io/plot_app?log=4f1bc6e0-bc6c-4b70-ba55-81e61a6a356a) | 581 s | training + calibration tail |
| `mic_demo_b0b601a4.ulg` | [Flight Review `b0b601a4`](https://review.px4.io/plot_app?log=b0b601a4-1aa4-4c10-b394-beb9e74af460) | 214 s | held-out demo flight (faults injected at replay) |
| `fr_check_092ff134.ulg` | [Flight Review `092ff134`](https://review.px4.io/plot_app?log=092ff134-384f-4bc1-aeda-9b87bfeeb1a1) | 337 s | cross-airframe drift check only |
| `sample_appended.ulg` | [PX4/pyulog test data](https://github.com/PX4/pyulog/tree/main/test) (BSD-3) | 115 s | committed sample: replay smoke tests without downloads |

The three `mic_*` logs are one MicoAir H743 quadcopter (PX4 v1.17.0) flying
the same automated routine on different flights - the closest thing the
public database offers to a "fleet" of comparable flights, which is what a
per-platform anomaly model actually needs. `fr_check_092ff134.ulg` is a
different airframe on purpose: the calibration report uses it to show how
badly thresholds transfer across platforms.

`tools/get_data.sh` downloads the four Flight Review logs (~72 MB) and
verifies pinned SHA-256 checksums. Flight Review serves each log exactly as
uploaded, so the pins are stable. Uploaders shared these logs publicly via
Flight Review's public-access option.

`data/capture/` (gitignored) holds windowed captures produced by
`skysentry-core --dump-windows` during `make train`.
