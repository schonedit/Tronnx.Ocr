#!/usr/bin/env bash
# Letölti a PP-OCR ONNX modelleket (v5 mobile detektor, v6 small felismerő) a Tronnx.Ocr.Models.Latin projekt models/ mappájába,
# és SHA-256 ellenőrzőösszeggel ellenőrzi őket. (macOS régi bash 3.2-vel is fut.)
# Forrás: a PaddleOCR (Apache 2.0) modelljeinek ONNX-változata, a Tronnx saját "models-v3" release-éből.
# A TRONNX_MODELS_URL felülírja (pl. saját tükörhöz vagy internet nélküli környezethez).
set -euo pipefail

if [[ -n "${TRONNX_MODELS_URL:-}" ]]; then
  URLS=("$TRONNX_MODELS_URL")
else
  URLS=("https://github.com/schonedit/Tronnx.Ocr/releases/download/models-v3")
fi
DEST="$(cd "$(dirname "$0")/.." && pwd)/src/Tronnx.Ocr.Models.Latin/models"
mkdir -p "$DEST"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

for entry in \
  "pp-ocrv5_mobile_det.onnx:1eb7b4f7ab657ebd1c66d5f79bca7497f29768a2e3c15e52daecbba1a8e4a039" \
  "pp-ocrv6_small_rec_latin.onnx:d1fa479cc656acf7dbb146527353dab09d2a304dab235d31a06f3552f3a2044c" \
  "ppocrv6_latin_dict.txt:843004e187d3ede7d33defca17472349af4916f195da9277bc0c94874940f2fe"
do
  f="${entry%%:*}"
  expected="${entry##*:}"
  target="$DEST/$f"
  if [[ ! -f "$target" ]]; then
    for base in "${URLS[@]}"; do
      echo "Downloading $f from $base ..."
      if curl -fsSL -o "$target" "$base/$f"; then break; fi
      rm -f "$target"
    done
    if [[ ! -f "$target" ]]; then echo "Could not download $f" >&2; exit 1; fi
  fi
  actual="$(sha256 "$target")"
  if [[ "$actual" != "$expected" ]]; then
    echo "Checksum mismatch for $f (got $actual)" >&2
    rm -f "$target"
    exit 1
  fi
  echo "OK  $f"
done
