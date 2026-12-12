using Tronnx.Ocr.Models;
using Tronnx.Ocr.Pdf;

namespace Tronnx.Ocr;

/// <summary>
/// Az 1.x-es API megtartva, hogy a meglévő felhasználók kódja frissítés után is forduljon.
/// Új kódhoz az <see cref="OcrEngine"/>-t és a <see cref="PdfOcr"/>-t ajánljuk
/// (dobozok, szavak, bizonyosság, PDF bemenet, beállítások).
/// </summary>
public class TronnxOCR : IDisposable
{
    private readonly OcrEngine _engine;

    public TronnxOCR() : this(null)
    {
    }

    public TronnxOCR(OcrEngineOptions? options)
    {
        _engine = OcrEngine.Create(new LatinModelPack(), options);
    }

    /// <summary>A mögöttes motor, ha a részletes eredmény is kell.</summary>
    public OcrEngine Engine => _engine;

    /// <summary>A képen felismert teljes szöveg.</summary>
    public string GetText(string imagePath) => _engine.GetText(imagePath);

    /// <summary>Képekből kereshető PDF (oldalanként egy kép, mögötte láthatatlan szöveg).</summary>
    public void ToSearchablePdf(IEnumerable<string> imagePaths, string outputPdfPath)
        => PdfOcr.CreateFromImages(_engine, imagePaths, outputPdfPath);

    /// <summary>Képekből kereshető PDF, és visszaadja a felismert szöveget.</summary>
    public string GetTextAndPdf(IEnumerable<string> imagePaths, string outputPdfPath)
        => PdfOcr.CreateFromImages(_engine, imagePaths, outputPdfPath).Text;

    /// <summary>
    /// Képekből kereshető PDF, amelyben a <paramref name="targets"/> kifejezései sárgával ki vannak emelve.
    /// Visszaadja a felismert szöveget.
    /// </summary>
    public string GetHighlightedPdf(IEnumerable<string> imagePaths, IEnumerable<string> targets, string outputPdfPath)
        => PdfOcr.CreateFromImages(_engine, imagePaths, outputPdfPath, highlight: targets).Text;

    public void Dispose()
    {
        _engine.Dispose();
        GC.SuppressFinalize(this);
    }
}
