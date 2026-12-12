using Tronnx.Ocr.Imaging;
using UglyToad.PdfPig;
using UglyToad.PdfPig.Core;
using UglyToad.PdfPig.DocumentLayoutAnalysis.TextExtractor;
using UglyToad.PdfPig.Writer;

namespace Tronnx.Ocr.Pdf;

/// <summary>
/// Kereshető PDF készítése. Két bemenet:
/// <list type="bullet">
/// <item><see cref="CreateFromImages"/>: képek (szkennelt oldalak, fotók) → oldalanként egy kép + láthatatlan szövegréteg,
/// opcionálisan kiemelt kifejezésekkel.</item>
/// <item><see cref="MakeSearchable"/>: meglévő PDF → az eredeti oldalak változatlanul, a szkennelt oldalakra szövegréteg kerül.</item>
/// </list>
/// </summary>
/// <example>
/// <code>
/// using var engine = OcrEngine.Create(new LatinModelPack());
/// using var output = File.Create("kereshető.pdf");
/// var result = PdfOcr.CreateFromImages(engine, new[] { "oldal1.jpg", "oldal2.jpg" }, output);
/// Console.WriteLine(result.Text);
/// </code>
/// </example>
public static class PdfOcr
{
    private const double A4LongSidePt = 841.89;

    /// <summary>Képekből kereshető PDF; a <paramref name="highlight"/> kifejezéseit sárgával kiemeli.</summary>
    public static PdfOcrResult CreateFromImages(
        OcrEngine engine, IEnumerable<string> imagePaths, Stream output,
        IEnumerable<string>? highlight = null, PdfOcrOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(imagePaths);
        ArgumentNullException.ThrowIfNull(output);
        options ??= new PdfOcrOptions();
        var highlighter = highlight is null ? null : new Highlighter(highlight);
        if (highlighter is { IsEmpty: true }) highlighter = null;

        using var builder = new PdfDocumentBuilder();
        var textLayer = new TextLayerWriter(builder);
        var pages = new List<PdfPageResult>();

        foreach (var path in imagePaths)
        {
            byte[] fileBytes = File.ReadAllBytes(path);
            BgrImage image;
            using (var ms = new MemoryStream(fileBytes, writable: false))
                image = ImageLoader.Load(ms);

            var ocr = engine.Recognize(image);

            // Kiemelés: a kép másolatára festjük, az OCR az eredetin futott.
            int highlights = 0;
            bool reuseOriginal = ImageEncoder.CanEmbedOriginalJpeg(fileBytes);
            if (highlighter != null)
            {
                var boxes = highlighter.FindMatches(ocr);
                highlights = boxes.Count;
                if (boxes.Count > 0)
                {
                    image = Highlighter.Burn(image, boxes);
                    reuseOriginal = false;
                }
            }

            // Oldalméret pontban (1 pt = 1/72 hüvelyk).
            double ptPerPx = options.ImageDpi is float dpi && dpi > 0
                ? 72.0 / dpi
                : A4LongSidePt / Math.Max(image.Width, image.Height);
            double wPt = image.Width * ptPerPx, hPt = image.Height * ptPerPx;

            var page = builder.AddPage(wPt, hPt);
            byte[] jpeg = reuseOriginal ? fileBytes : ImageEncoder.ToJpeg(image, options.JpegQuality);
            page.AddJpeg(jpeg, new PdfRectangle(0, 0, wPt, hPt));
            textLayer.Write(page, ocr, PageTransform.ForImagePage(hPt, ptPerPx));

            pages.Add(new PdfPageResult(pages.Count + 1, ocr, ocr.Text, highlights));
        }

        if (pages.Count == 0)
            throw new ArgumentException("At least one image is required.", nameof(imagePaths));

        var bytes = builder.Build();
        output.Write(bytes, 0, bytes.Length);
        return new PdfOcrResult(pages, textLayer.SkippedWords);
    }

    /// <summary>Képekből kereshető PDF fájlba.</summary>
    public static PdfOcrResult CreateFromImages(
        OcrEngine engine, IEnumerable<string> imagePaths, string outputPath,
        IEnumerable<string>? highlight = null, PdfOcrOptions? options = null)
    {
        using var output = File.Create(outputPath);
        return CreateFromImages(engine, imagePaths, output, highlight, options);
    }

    /// <summary>
    /// Meglévő (szkennelt) PDF kereshetővé tétele. Az eredeti oldalak tartalma változatlan marad
    /// (a beszkennelt kép nem tömörül újra); a szöveg nélküli oldalakra láthatatlan szövegréteg kerül.
    /// Korlát: elforgatott (/Rotate 90/270) oldalaknál a szövegréteg vízszintes marad.
    /// </summary>
    public static PdfOcrResult MakeSearchable(OcrEngine engine, Stream inputPdf, Stream output, PdfOcrOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(inputPdf);
        ArgumentNullException.ThrowIfNull(output);
        options ??= new PdfOcrOptions();

        byte[] pdfBytes;
        using (var ms = new MemoryStream())
        {
            inputPdf.CopyTo(ms);
            pdfBytes = ms.ToArray();
        }

        using var source = PdfDocument.Open(pdfBytes);
        using var renderer = PdfiumDocument.Open(pdfBytes);
        using var builder = new PdfDocumentBuilder();
        var textLayer = new TextLayerWriter(builder);
        var pages = new List<PdfPageResult>();

        for (int n = 1; n <= source.NumberOfPages; n++)
        {
            var page = builder.AddPage(source, n);
            var sourcePage = source.GetPage(n);

            if (options.SkipPagesWithText && sourcePage.Letters.Count >= options.MinExistingLetters)
            {
                pages.Add(new PdfPageResult(n, null, ContentOrderTextExtractor.GetText(sourcePage), 0));
                continue;
            }

            var (image, transform) = renderer.Render(n - 1, options.RenderDpi);
            var ocr = engine.Recognize(image);
            textLayer.Write(page, ocr, transform);
            pages.Add(new PdfPageResult(n, ocr, ocr.Text, 0));
        }

        var bytes = builder.Build();
        output.Write(bytes, 0, bytes.Length);
        return new PdfOcrResult(pages, textLayer.SkippedWords);
    }

    /// <summary>Meglévő PDF kereshetővé tétele, fájlból fájlba.</summary>
    public static PdfOcrResult MakeSearchable(OcrEngine engine, string inputPath, string outputPath, PdfOcrOptions? options = null)
    {
        using var input = File.OpenRead(inputPath);
        using var output = File.Create(outputPath);
        return MakeSearchable(engine, input, output, options);
    }
}
