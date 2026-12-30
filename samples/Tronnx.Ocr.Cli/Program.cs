using System.Diagnostics;
using Tronnx.Ocr;
using Tronnx.Ocr.Imaging;
using Tronnx.Ocr.Models;
using Tronnx.Ocr.Pdf;

// Használat:
//   tronnx-ocr <kép>                  → szöveg kiírása
//   tronnx-ocr <kép> --boxes          → soronként bizonyosság + doboz
//   tronnx-ocr <kép> --bench 10       → 10 futás, átlagos idők (bemelegítés után)
//   tronnx-ocr <kép> --threads 4      → ONNX Runtime szálak száma modellhívásonként
//   tronnx-ocr <kép> --parallel 6     → 6 köteg párhuzamosan (alap: 1 = soros; 0 = ahány logikai processzor)
//   tronnx-ocr <kép> --batch 2        → sorok modellhívásonként (alap: 4)
//   tronnx-ocr <kép> --retry 0        → újrapróba kikapcsolva (alap: 0.98; a gyenge sorokat nyújtva újraolvassa)
//   tronnx-ocr <kép> --quiet          → csak a felismert szöveg (pl. fájlba irányításhoz)
//   tronnx-ocr <kép> --out szoveg.txt → a felismert szöveg UTF-8 fájlba (konzolbeállítástól független)
//   tronnx-ocr <kép|pdf> --pdf ki.pdf → kereshető PDF (képből újat, PDF-ből a szkennelt oldalakat OCR-ezi)
//   tronnx-ocr <kép|pdf> --pdf ki.pdf --highlight 'szerződés,12 345' → kiemelt kifejezések (vesszővel elválasztva;
//                                     PowerShellben egyszeres idézőjellel, ha $ is van benne: '$21.00')

// Windows-konzolon az alapértelmezett kódlap nem UTF-8 (magyar rendszeren CP852/CP1250),
// ezért az ékezetek "HajdĂş" formában jelennének meg. A felismert szöveg ettől még helyes.
Console.OutputEncoding = System.Text.Encoding.UTF8;

if (args.Length == 0)
{
    Console.WriteLine("usage: tronnx-ocr <image> [--boxes] [--bench N] [--threads N] [--parallel N] [--batch N] [--retry X] [--det-size N] [--quiet] [--out FILE] [--pdf FILE] [--highlight \"a,b\"]");
    return 1;
}

string path = args[0];
if (!File.Exists(path))
{
    Console.WriteLine($"File not found: {path}");
    return 1;
}
string? outPath = StrArg("--out");
string? pdfPath = StrArg("--pdf");
string? highlightArg = StrArg("--highlight");
bool showBoxes = args.Contains("--boxes");
bool quiet = args.Contains("--quiet");
int bench = IntArg("--bench", 0);
var options = new OcrEngineOptions
{
    IntraOpThreads = IntArg("--threads", 0),
    RecognitionParallelism = IntArg("--parallel", 1),
    RecognitionBatchSize = IntArg("--batch", 4),
    RetryConfidenceThreshold = FloatArg("--retry", 0.98f),
    DetectionMaxSideLength = IntArg("--det-size", 960),
};

var sw = Stopwatch.StartNew();
using var engine = OcrEngine.Create(new LatinModelPack(), options);
Log($"Models loaded in {sw.ElapsedMilliseconds} ms ({engine.Models.Name})");

if (pdfPath != null)
{
    sw.Restart();
    var targets = highlightArg?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    PdfOcrResult pdf = Path.GetExtension(path).Equals(".pdf", StringComparison.OrdinalIgnoreCase)
        ? PdfOcr.MakeSearchable(engine, path, pdfPath, highlight: targets)
        : PdfOcr.CreateFromImages(engine, new[] { path }, pdfPath, highlight: targets);
    if (outPath != null) File.WriteAllText(outPath, pdf.Text, new System.Text.UTF8Encoding(false));
    else if (quiet) Console.WriteLine(pdf.Text);
    int skipped = pdf.Pages.Count(pg => pg.SkippedExistingText);
    Log($"PDF written to {pdfPath} in {sw.ElapsedMilliseconds} ms: {pdf.Pages.Count} pages ({skipped} already had text), {pdf.Highlights} highlighted words");
    return 0;
}

sw.Restart();
BgrImage image = ImageLoader.Load(path);
Log($"Image {image.Width}x{image.Height} decoded in {sw.ElapsedMilliseconds} ms");

var page = engine.Recognize(image); // az első futás bemelegítés is (ORT lazy init)

if (bench > 0)
{
    double det = 0, detModel = 0, rec = 0, recModel = 0, recDecode = 0, total = 0;
    for (int i = 0; i < bench; i++)
    {
        var t = engine.Recognize(image).Timings;
        det += t.DetectionMs; detModel += t.DetectionInferenceMs;
        rec += t.RecognitionMs; recModel += t.RecognitionInferenceMs; recDecode += t.RecognitionDecodeMs;
        total += t.TotalMs;
    }
    Console.WriteLine($"{bench} runs, avg: detection {det / bench:F0} ms, recognition {rec / bench:F0} ms, total {total / bench:F0} ms, lines {page.Lines.Count}");
    Console.WriteLine($"  detection:   model {detModel / bench:F0} ms + pre/post-processing {(det - detModel) / bench:F0} ms");
    Console.WriteLine($"  recognition: model {recModel / bench:F0} ms + CTC decoding {recDecode / bench:F0} ms + sampling/other {(rec - recModel - recDecode) / bench:F0} ms");
    return 0;
}

if (showBoxes)
{
    foreach (var line in page.Lines)
    {
        var b = line.Box;
        Console.WriteLine($"{line.Confidence:F2}  [{b.Left:F0},{b.Top:F0} {b.Width:F0}x{b.Height:F0} {b.AngleDegrees:F1}°]  {line.Text}");
    }
}
else if (outPath != null)
{
    File.WriteAllText(outPath, page.Text, new System.Text.UTF8Encoding(false));
    Log($"Text written to {outPath}");
}
else
{
    Console.WriteLine(page.Text);
}
Log($"detection {page.Timings.DetectionMs:F0} ms, recognition {page.Timings.RecognitionMs:F0} ms, {page.Lines.Count} lines");
return 0;

// A diagnosztika a normál kimenetre megy: a Windows PowerShell a hibakimenetre írt sorokat
// natív programnál hibaként (NativeCommandError) jelenítené meg. --quiet esetén elhallgat.
void Log(string message)
{
    if (!quiet) Console.WriteLine(message);
}

string? StrArg(string name)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
}

float FloatArg(string name, float fallback)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length
        && float.TryParse(args[i + 1].Replace(',', '.'), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float v)
        ? v : fallback;
}

int IntArg(string name, int fallback)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length && int.TryParse(args[i + 1], out int v) ? v : fallback;
}
