# Changelog

## 2.1.0

### Changed
- The bundled recognizer is now **PP-OCRv6 small** (detection stays PP-OCRv5 mobile). On our Hungarian and English test images:
  - Hungarian ő/ű errors roughly halved;
  - dense or bold lines no longer lose letters, even before the retry;
  - recognition is about as fast as before.
- `RetryConfidenceThreshold` default: 0.95 → 0.98, because PP-OCRv6 reports higher confidences than v5.
- `Tronnx.Ocr.Models.Latin` grows from about 12 MB to about 26 MB. `LatinModelPack.Name` is now `latin-ppocrv6-small`.
- Recognized text can differ slightly from 2.0.x. To keep the 2.0 results, load the v5 models with `FileModelPack` and set `RetryConfidenceThreshold = 0.95`.
- `tools/download-models.*` download from the Tronnx `models-v2` release.

## 2.0.1

Documentation and build maintenance. There are no API or behaviour changes.

- README: a quick start for scanned PDF → searchable PDF, a "when to use something else" section, and acknowledgements of the projects Tronnx.Ocr builds on.
- XML documentation is complete (no more missing `param` warnings).
- `tools/download-models.*` download the models from the Tronnx `models-v1` release first, with the original source as a fallback.
- CI: GitHub Actions updated to the Node 24 versions.

## 2.0.0

A complete rewrite of the 1.x proof of concept.

### New
- PP-OCRv5 models: detection plus Latin-script recognition for 32 languages, including Hungarian with ő/ű.
- Runs on Windows, Linux (including Docker) and macOS, with no native OpenCV dependency. The geometry is written in C#.
- `OcrEngine` returns lines and words, each with a rotated bounding box and a confidence score, plus per-step timings.
- Lines with low confidence are re-read with horizontal stretching, which fixes dropped letters on dense or bold scans.
- `Tronnx.Ocr.Pdf`:
  - creates a searchable PDF from images, or makes an existing scanned PDF searchable;
  - adds an invisible Unicode text layer with correct word spacing;
  - highlights search terms on scanned and digital pages.
- `IOcrModelPack` lets you plug in your own or future language models.
- Licensed under Apache 2.0, with no AGPL dependencies.

### Compatibility
- `TronnxOCR.GetText`, `ToSearchablePdf`, `GetTextAndPdf` and `GetHighlightedPdf` keep their 1.x signatures.
- Target framework: .NET 8.
- The models are no longer extracted to temporary files at startup.
