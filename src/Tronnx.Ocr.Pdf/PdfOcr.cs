using Tronnx.Ocr.Imaging;
using UglyToad.PdfPig;
using UglyToad.PdfPig.Core;
using UglyToad.PdfPig.DocumentLayoutAnalysis.TextExtractor;
using UglyToad.PdfPig.Writer;

namespace Tronnx.Ocr.Pdf;

/// <summary>
/// Kereshető PDF készítése. Két bemenet:
/// <list type="bullet">
/// <item><c>CreateFromImages</c>: képek (szkennelt oldalak, fotók) → oldalanként egy kép + láthatatlan szövegréteg,
/// opcionálisan kiemelt kifejezésekkel.</item>
/// <item><c>MakeSearchable</c>: meglévő PDF → a szkennelt oldalakra szövegréteg kerül, a szöveges oldalak változatlanok;
/// mindkettőn kiemelhetők kifejezések.</item>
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
    /// Meglévő (szkennelt) PDF kereshetővé tétele; a <paramref name="highlight"/> kifejezéseit sárgával kiemeli.
    /// <list type="bullet">
    /// <item>Szöveg nélküli (szkennelt) oldal: láthatatlan szövegréteg kerül rá, az eredeti kép nem tömörül újra.
    /// Ha az oldalon van kiemelendő szó, az oldal helyére a kiemelt kép kerül (a PdfPig nem tud átlátszó
    /// rajzolást, és a beszkennelt kép bármit eltakarna, ami alá kerül).</item>
    /// <item>Szöveges oldal: változatlan marad (nem alakítjuk képpé); a kiemelés sárga téglalapként az
    /// eredeti tartalom alá kerül, így a szöveg felette olvasható marad.</item>
    /// </list>
    /// Korlát: elforgatott (/Rotate 90/270) oldalaknál a szövegréteg vízszintes marad (kiemelt szkennelt
    /// oldalnál nem, mert az új oldal már a megjelenített tájolásban készül).
    /// </summary>
    public static PdfOcrResult MakeSearchable(
        OcrEngine engine, Stream inputPdf, Stream output,
        IEnumerable<string>? highlight = null, PdfOcrOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(inputPdf);
        ArgumentNullException.ThrowIfNull(output);
        options ??= new PdfOcrOptions();
        var highlighter = highlight is null ? null : new Highlighter(highlight);
        if (highlighter is { IsEmpty: true }) highlighter = null;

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
            var sourcePage = source.GetPage(n);
            bool hasText = sourcePage.Letters.Count >= options.MinExistingLetters;

            if (hasText)
            {
                // Digitális oldal: az eredeti tartalom megmarad, OCR csak kérésre.
                var page = builder.AddPage(source, n);
                OcrPage? ocr = null;
                if (!options.SkipPagesWithText)
                {
                    var r = renderer.Render(n - 1, options.RenderDpi);
                    ocr = engine.Recognize(r.Image);
                    textLayer.Write(page, ocr, r.Transform);
                }
                int marked = highlighter is null ? 0 : HighlightExistingText(page, sourcePage, highlighter);
                pages.Add(new PdfPageResult(n, ocr, ocr?.Text ?? ContentOrderTextExtractor.GetText(sourcePage), marked));
                continue;
            }

            // Szkennelt oldal: OCR a renderelt képen.
            var rendered = renderer.Render(n - 1, options.RenderDpi);
            var pageOcr = engine.Recognize(rendered.Image);
            var boxes = highlighter?.FindMatches(pageOcr) ?? new List<Quad>();

            if (boxes.Count == 0)
            {
                var page = builder.AddPage(source, n);
                textLayer.Write(page, pageOcr, rendered.Transform);
            }
            else
            {
                var marked = Highlighter.Burn(rendered.Image, boxes);
                double ptPerPx = rendered.WidthPt / marked.Width;
                var page = builder.AddPage(rendered.WidthPt, rendered.HeightPt);
                page.AddJpeg(ImageEncoder.ToJpeg(marked, options.JpegQuality),
                    new PdfRectangle(0, 0, rendered.WidthPt, rendered.HeightPt));
                textLayer.Write(page, pageOcr, PageTransform.ForImagePage(rendered.HeightPt, ptPerPx));
            }
            pages.Add(new PdfPageResult(n, pageOcr, pageOcr.Text, boxes.Count));
        }

        var bytes = builder.Build();
        output.Write(bytes, 0, bytes.Length);
        return new PdfOcrResult(pages, textLayer.SkippedWords);
    }

    /// <summary>Meglévő PDF kereshetővé tétele (és kiemelése), fájlból fájlba.</summary>
    public static PdfOcrResult MakeSearchable(
        OcrEngine engine, string inputPath, string outputPath,
        IEnumerable<string>? highlight = null, PdfOcrOptions? options = null)
    {
        using var input = File.OpenRead(inputPath);
        using var output = File.Create(outputPath);
        return MakeSearchable(engine, input, output, highlight, options);
    }

    /// <summary>
    /// Kiemelés egy szöveges PDF-oldalon a meglévő szövegréteg szavai alapján. A sárga téglalapok egy
    /// új, legelső tartalomfolyamba kerülnek, vagyis az eredeti tartalom alá. Ott még a PDF alap
    /// koordinátarendszere érvényes, amelyben a PdfPig a szavak helyét adja.
    /// </summary>
    private static int HighlightExistingText(PdfPageBuilder page, UglyToad.PdfPig.Content.Page sourcePage, Highlighter highlighter)
    {
        var words = sourcePage.GetWords().ToList();
        var hits = highlighter.FindMatchIndices(words.Select(w => w.Text).ToList());
        if (hits.Count == 0)
            return 0;

        page.SelectContentStream(0);
        page.NewContentStreamBefore();
        page.SetStrokeColor(255, 235, 60);
        page.SetTextAndFillColor(255, 235, 60);
        foreach (int i in hits)
        {
            var b = words[i].BoundingBox;
            double pad = 0.15 * b.Height;
            page.DrawRectangle(new PdfPoint(b.Left - pad, b.Bottom - pad), b.Width + 2 * pad, b.Height + 2 * pad,
                lineWidth: 0.1, fill: true);
        }
        page.ResetColor();   // az eredeti tartalom az alapértelmezett (fekete) színekkel induljon
        return hits.Count;
    }
}
