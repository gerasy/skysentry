#!/usr/bin/env bash
# Fetch the public PX4 flight logs used for training and the demo.
#
# All logs come from the PX4 Flight Review public database
# (https://review.px4.io/browse) where uploaders shared them publicly.
# Checksums pin the exact files this project was built against.
#
# ~72 MB total, one-time. Everything else in the pipeline runs offline.

set -euo pipefail

DEST="${1:-data}"
BASE="https://review.px4.io/download_log?log="
mkdir -p "$DEST"

fetch() {
    local id="$1" out="$DEST/$2" sha="$3"
    if [[ -f "$out" ]] && echo "$sha  $out" | shasum -a 256 -c - >/dev/null 2>&1; then
        echo "ok       $out (cached)"
        return
    fi
    echo "fetching $out ..."
    curl -fsSL --retry 3 -o "$out.tmp" "${BASE}${id}"
    echo "$sha  $out.tmp" | shasum -a 256 -c - >/dev/null
    mv "$out.tmp" "$out"
    echo "ok       $out"
}

# MicoAir H743 quadcopter, PX4 v1.17.0 - one vehicle, three flights of a
# similar automated routine (train x2, demo x1).
fetch deb9e967-af45-454e-882c-e3441d8315e7 mic_train_deb9e967.ulg \
    15e364a98010d0d90ecd993d2f040b41b0d4d544d8d6da481d1a468660c83285
fetch 4f1bc6e0-bc6c-4b70-ba55-81e61a6a356a mic_train2_4f1bc6e0.ulg \
    2bd97c32a7f096319d94fadd74cd35f19f514c0f564ea9b4f8c854cce2fae14c
fetch b0b601a4-1aa4-4c10-b394-beb9e74af460 mic_demo_b0b601a4.ulg \
    f892b09c1ac7d2221ad21de08dcf41ff523cdc3d173f4f98b7dfb47661e05e1a

# A different airframe (FMU_V6C generic quadcopter, v1.17.0): used only as a
# cross-platform drift check during calibration, never for training.
fetch 092ff134-384f-4bc1-aeda-9b87bfeeb1a1 fr_check_092ff134.ulg \
    c02399a46ad0164c2906068e13518d2081657600541de7611d019781731fed26

echo "all flight logs present in $DEST/"
