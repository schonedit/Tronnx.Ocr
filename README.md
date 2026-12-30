# Tronnx.Ocr

Free, fully offline OCR for .NET that turns scanned documents into **searchable PDFs**, with highlighting, in a few lines of code. It is built on ONNX Runtime and the PaddleOCR models (PP-OCRv6 recognition since 2.1).

```csharp
using Tronnx.Ocr;
using Tronnx.Ocr.Models;
using Tronnx.Ocr.Pdf;

using var engine = OcrEngine.Create(new LatinModelPack());
PdfOcr.MakeSearchable(engine, "scan.pdf", "searchable.pdf", highlight: new[] { "invoice" });
```

- **Scanned PDF → searchable PDF.** The original page images are kept. An invisible Unicode text layer is added with correct word spacing, so search, copy and screen readers work, including Hungarian ő/ű. Pages that already contain text are left untouched.
- **Highlighting.** Search terms are marked on scanned and on digital pages.
- **Offline and private.** Inference runs locally. There is no network access and no telemetry.
- **Cross-platform.** Runs on Windows, Linux (including Docker) and macOS. It has no native OpenCV dependency and no AGPL dependencies.
- **32 Latin-script languages**, including English, German, French, Spanish, Polish, Czech and Hungarian.
- **Detailed results.** Each line and word comes with a rotated bounding box and a confidence score.

> **2.0** is a complete rewrite of the 1.x proof of concept. The 1.x `TronnxOCR` API is kept for compatibility. See the [changelog](CHANGELOG.md).

## Install

```
dotnet add package Tronnx.Ocr
```

## Usage

```csharp
using Tronnx.Ocr;
using Tronnx.Ocr.Models;

// Create the engine once and reuse it. It is thread-safe.
using var engine = OcrEngine.Create(new LatinModelPack());

OcrPage page = engine.Recognize("scan.png");
Console.WriteLine(page.Text);

foreach (var line in page.Lines)
    Console.WriteLine($"{line.Confidence:P0} {line.Text} @ {line.Box.Left},{line.Box.Top}");
```

### Searchable PDF

```csharp
using Tronnx.Ocr.Pdf;

// Images → searchable PDF, highlighting two terms
var result = PdfOcr.CreateFromImages(engine, new[] { "page1.jpg", "page2.jpg" }, "out.pdf",
    highlight: new[] { "invoice", "12 345" });

// Scanned PDF → searchable PDF (pages that already have text are kept as they are),
// highlighting works on scanned and on digital pages
PdfOcr.MakeSearchable(engine, "scan.pdf", "scan-searchable.pdf", highlight: new[] { "invoice" });
```

1.x-style code still works, including `ToSearchablePdf`, `GetTextAndPdf` and `GetHighlightedPdf`:

```csharp
using var ocr = new TronnxOCR();
string text = ocr.GetText("scan.png");
```

### Options

```csharp
var options = new OcrEngineOptions
{
    DetectionMaxSideLength = 1280, // raise this for very small print
    IntraOpThreads = 4,
    MinLineConfidence = 0.6f,
};
```

### Measuring

`page.Timings` reports where the time went: `DetectionMs`, `RecognitionMs` and `TotalMs`, and since 2.2 also how much of that was spent running the models (`DetectionInferenceMs`, `RecognitionInferenceMs`) and decoding (`RecognitionDecodeMs`). The sample CLI prints the same breakdown with `--bench N`.

## Using Tronnx.Ocr in a web service

Three rules keep response times low and predictable:

1. **Create one engine for the whole application.** Loading the models takes about 0.2 s, and the engine is thread-safe, so every request can share it. Never create an engine per request, and never start a new process (for example the CLI) per request.
2. **Warm it up at startup.** The first recognition is slower, because ONNX Runtime allocates its memory and .NET compiles the code on first use. On a laptop CPU (Ryzen 5 5600H) this costs about 0.2 s on one image and about 2 s on a 4-page PDF. Run one page at startup so that your first real user does not pay for it.
3. **Limit concurrent OCR jobs.** One recognition already uses all CPU cores. Ten jobs at once do not finish sooner, but each of them becomes slower, and that is how requests run into gateway timeouts. Let a small number run at a time and queue the rest.

A minimal ASP.NET Core example:

```csharp
using Tronnx.Ocr;
using Tronnx.Ocr.Models;

var builder = WebApplication.CreateBuilder(args);

// 1. One engine for the whole application.
builder.Services.AddSingleton(_ => OcrEngine.Create(new LatinModelPack()));
// 3. At most two OCR jobs at a time; tune this for your server.
builder.Services.AddSingleton(new SemaphoreSlim(2));
// 2. Warm-up at startup.
builder.Services.AddHostedService<OcrWarmUp>();

var app = builder.Build();

app.MapPost("/ocr", async (IFormFile file, OcrEngine engine, SemaphoreSlim gate, CancellationToken ct) =>
{
    using var image = new MemoryStream();
    await file.CopyToAsync(image, ct);
    image.Position = 0;

    await gate.WaitAsync(ct);
    try
    {
        var page = await Task.Run(() => engine.Recognize(image), ct);
        return Results.Ok(new { page.Text, page.Timings.TotalMs });
    }
    finally
    {
        gate.Release();
    }
}).DisableAntiforgery();

app.Run();

sealed class OcrWarmUp(OcrEngine engine) : IHostedService
{
    // Any typical page you ship with the app; a blank image would not warm up the recognizer.
    public Task StartAsync(CancellationToken ct) => Task.Run(() => engine.Recognize("warmup.png"), ct);
    public Task StopAsync(CancellationToken ct) => Task.CompletedTask;
}
```

In serverless hosting (Azure Functions, AWS Lambda) every cold start pays the model loading and the warm-up again. Keep an instance warm, or use an always-on plan, if your requests have a tight time limit.

## Known limitations

- Highlights are drawn as opaque yellow: on scanned pages they are burned into the page image, on digital pages they are drawn underneath the text.
- The invisible text layer is horizontal. On skewed scans and on pages with `/Rotate` 90/270 it may not follow the line exactly. Search and copy still work.
- Vertical text, multi-column reading order and upside-down scans are not handled yet.
- The bundled model still occasionally reads Hungarian ű as ü or ú, and a capital Ő at the start of a line as Ö (2.1 roughly halved these errors compared with 2.0). A fine-tuned Hungarian model is planned for Tronnx.Ocr.Pro.

## When to use Tronnx.Ocr, and when something else

- **Use Tronnx.Ocr** when you want the whole document workflow in one package: images or scanned PDFs in, a searchable (and optionally highlighted) PDF or plain text out, with sensible defaults.
- **Use [RapidOcrNet](https://github.com/BobLd/RapidOcrNet)** when you need only the OCR engine and want more control over it, for example a choice of PP-OCRv5 and PP-OCRv6 models, character-level boxes or an async API. It does not create PDFs.
- **Use a commercial SDK or a cloud service** when you need handwriting, table or form understanding, or a support contract today. Tronnx.Ocr.Pro is planned for the support and higher accuracy part of this.

## Acknowledgements

Tronnx.Ocr stands on the shoulders of these open-source projects:

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR): the PP-OCRv5 detection and PP-OCRv6 recognition models.
- [PdfPig](https://github.com/UglyToad/PdfPig): reads and writes the PDFs, including the text layer and highlights.
- [PDFium](https://pdfium.googlesource.com/pdfium/), via [bblanchon/pdfium-binaries](https://github.com/bblanchon/pdfium-binaries): renders scanned PDF pages for OCR.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) and [SkiaSharp](https://github.com/mono/SkiaSharp): inference and image decoding.
- [DejaVu fonts](https://dejavu-fonts.github.io/): the embedded font of the invisible text layer.

## Building from source

```
.\tools\download-models.ps1      # Windows PowerShell or pwsh; on Linux/macOS: bash tools/download-models.sh
dotnet build
dotnet test
dotnet run --project samples/Tronnx.Ocr.Cli -- path/to/image.png --bench 10
```

## Roadmap

- [x] PP-OCRv5 detection and PP-OCRv6 recognition with pure-C# geometry (no OpenCV)
- [x] Word-level boxes
- [x] Searchable PDF and highlighting (`Tronnx.Ocr.Pdf`)
- [x] PDF input (OCR of scanned PDFs)
- [x] Highlighting on scanned and digital PDF pages
- [ ] **Tronnx.Ocr.Pro** (commercial): a fine-tuned Hungarian model with higher accuracy on ő/ű, GPU acceleration, more European language packs, and priority support

## License

[Apache License 2.0](LICENSE). The bundled PaddleOCR models are also Apache 2.0, and the PDF stack (PdfPig, PDFium) is permissively licensed, with no AGPL dependencies. See [NOTICE](NOTICE).
The Tronnx.Ocr.Pro add-on will be sold under a separate commercial license.
