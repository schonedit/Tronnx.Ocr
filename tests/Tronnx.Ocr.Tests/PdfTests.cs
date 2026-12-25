using Tronnx.Ocr.Pdf;
using UglyToad.PdfPig;
using UglyToad.PdfPig.Core;
using UglyToad.PdfPig.Fonts.Standard14Fonts;
using UglyToad.PdfPig.Writer;
using Xunit;

namespace Tronnx.Ocr.Tests;

/// <summary>
/// Oda-vissza tesztek: kereshető PDF-et készítünk, majd egy független olvasóval (PdfPig) kiolvassuk
/// belőle a szöveget. Ha az ő/ű benne van, a beágyazott Unicode-betűtípus működik.
/// </summary>
public class PdfTests : IClassFixture<EngineFixture>
{
    private readonly OcrEngine _engine;

    public PdfTests(EngineFixture fixture) => _engine = fixture.Engine;

    /// <summary>A PDF szövegrétege szóközök nélkül (a szóközök elhelyezése nézőfüggő).</summary>
    private static string PageTextNoSpaces(byte[] pdf, int pageNumber = 1)
    {
        using var doc = PdfDocument.Open(pdf);
        var letters = doc.GetPage(pageNumber).Letters.Select(l => l.Value);
        return string.Concat(letters).Replace(" ", "");
    }

    [Fact]
    public void CreateFromImages_WritesSearchableHungarianText()
    {
        using var ms = new MemoryStream();
        var result = PdfOcr.CreateFromImages(_engine, new[] { "assets/hu_test.png" }, ms);

        var text = PageTextNoSpaces(ms.ToArray());
        Assert.Contains("TiszteltÜgyfelünk!", text);
        Assert.Contains("Fizetendőösszeg:12345Ft.", text);
        Assert.Single(result.Pages);
        Assert.Equal(0, result.SkippedWords);
    }

    [Fact]
    public void TextLayer_SpacesDoNotOverlapWords()
    {
        // Ha a szóköz belelóg a következő szóba, a PDF-olvasók egybeírják a szavakat („October14,1998"),
        // és a több szavas keresés nem talál. Itt minden szóköznek a két szó közötti résben kell lennie.
        using var ms = new MemoryStream();
        PdfOcr.CreateFromImages(_engine, new[] { "assets/hu_test.png" }, ms);

        using var doc = PdfDocument.Open(ms.ToArray());
        var page = doc.GetPage(1);
        var letters = page.Letters;
        int spaces = 0;
        for (int k = 1; k + 1 < letters.Count; k++)
        {
            if (letters[k].Value != " ") continue;
            spaces++;
            Assert.True(letters[k].StartBaseLine.X >= letters[k - 1].EndBaseLine.X - 0.01, $"space {k} overlaps the previous word");
            Assert.True(letters[k + 1].StartBaseLine.X >= letters[k].EndBaseLine.X - 0.01, $"space {k} overlaps the next word");
        }
        Assert.True(spaces >= 10);

        var words = page.GetWords().Select(w => w.Text).ToList();
        Assert.Contains("Tisztelt", words);
        Assert.Contains("Ügyfelünk!", words);
    }

    [Fact]
    public void CreateFromImages_PageLongSideIsA4ByDefault()
    {
        using var ms = new MemoryStream();
        PdfOcr.CreateFromImages(_engine, new[] { "assets/hu_test.png" }, ms);

        using var doc = PdfDocument.Open(ms.ToArray());
        var page = doc.GetPage(1);
        Assert.Equal(841.89, Math.Max(page.Width, page.Height), 0);
    }

    [Fact]
    public void CreateFromImages_HighlightsMatchingWords()
    {
        using var ms = new MemoryStream();
        var result = PdfOcr.CreateFromImages(_engine, new[] { "assets/hu_test.png" }, ms,
            highlight: new[] { "szerződése", "12 345" });

        // „szerződése" = 1 szó, „12 345" = 2 szó
        Assert.Equal(3, result.Highlights);
    }

    [Fact]
    public void MakeSearchable_AddsTextLayerToScannedPage()
    {
        // „Szkennelt" PDF: egy oldal, rajta csak a kép, szöveg nélkül.
        byte[] scanned;
        using (var builder = new PdfDocumentBuilder())
        {
            var page = builder.AddPage(595, 200);
            page.AddPng(File.ReadAllBytes("assets/hu_test.png"), new PdfRectangle(0, 0, 595, 200));
            scanned = builder.Build();
        }
        Assert.Equal("", PageTextNoSpaces(scanned));

        using var input = new MemoryStream(scanned);
        using var output = new MemoryStream();
        var result = PdfOcr.MakeSearchable(_engine, input, output);

        Assert.False(result.Pages[0].SkippedExistingText);
        Assert.Contains("TiszteltÜgyfelünk!", PageTextNoSpaces(output.ToArray()));
    }

    [Fact]
    public void MakeSearchable_KeepsPagesThatAlreadyHaveText()
    {
        byte[] digital;
        using (var builder = new PdfDocumentBuilder())
        {
            var font = builder.AddStandard14Font(Standard14Font.Helvetica);
            var page = builder.AddPage(595, 842);
            page.AddText("This page already has a real text layer, no OCR needed.", 12, new PdfPoint(50, 700), font);
            digital = builder.Build();
        }

        using var input = new MemoryStream(digital);
        using var output = new MemoryStream();
        var result = PdfOcr.MakeSearchable(_engine, input, output);

        Assert.True(result.Pages[0].SkippedExistingText);
        Assert.Contains("alreadyhasarealtextlayer", PageTextNoSpaces(output.ToArray()));
    }

    [Fact]
    public void MakeSearchable_HighlightsScannedPage()
    {
        byte[] scanned;
        using (var builder = new PdfDocumentBuilder())
        {
            var page = builder.AddPage(595, 200);
            page.AddPng(File.ReadAllBytes("assets/hu_test.png"), new PdfRectangle(0, 0, 595, 200));
            scanned = builder.Build();
        }

        using var input = new MemoryStream(scanned);
        using var output = new MemoryStream();
        var result = PdfOcr.MakeSearchable(_engine, input, output, highlight: new[] { "szerződése", "12 345" });

        Assert.Equal(3, result.Highlights);
        // A kiemelt oldal kép + szövegréteg lett: továbbra is kereshető, és ugyanakkora.
        Assert.Contains("TiszteltÜgyfelünk!", PageTextNoSpaces(output.ToArray()));
        using var doc = PdfDocument.Open(output.ToArray());
        Assert.Equal(595, doc.GetPage(1).Width, 0);
        Assert.Equal(200, doc.GetPage(1).Height, 0);
    }

    [Fact]
    public void MakeSearchable_HighlightsDigitalPageUnderTheText()
    {
        byte[] digital;
        using (var builder = new PdfDocumentBuilder())
        {
            var font = builder.AddStandard14Font(Standard14Font.Helvetica);
            var page = builder.AddPage(595, 842);
            page.AddText("This page already has a real text layer, no OCR needed.", 12, new PdfPoint(50, 700), font);
            digital = builder.Build();
        }

        using var input = new MemoryStream(digital);
        using var output = new MemoryStream();
        var result = PdfOcr.MakeSearchable(_engine, input, output, highlight: new[] { "real text" });

        Assert.True(result.Pages[0].SkippedExistingText);   // nem OCR-eztük, nem lett belőle kép
        Assert.Equal(2, result.Highlights);
        using var doc = PdfDocument.Open(output.ToArray());
        var outPage = doc.GetPage(1);
        Assert.Contains("alreadyhasarealtextlayer", PageTextNoSpaces(output.ToArray()));
        Assert.True(outPage.Paths.Count(p => p.IsFilled) >= 2, "expected the highlight rectangles");
    }

    [Fact]
    public void Highlighter_MatchesInsideWords_CaseInsensitive_AccentSensitive()
    {
        var box = new Quad(new(0, 0), new(10, 0), new(10, 10), new(0, 10));
        OcrWord W(string t) => new(t, 1f, box);
        var line = new OcrLine("x", 1f, box, new[] { W("Hajdú-Bihar"), W("kör"), W("Vármegyei") });
        var page = new OcrPage(100, 100, new[] { line }, new OcrTimings(0, 0, 0));

        Assert.Single(new Highlighter(new[] { "bihar" }).FindMatches(page));
        Assert.Empty(new Highlighter(new[] { "kor" }).FindMatches(page));
        Assert.Equal(2, new Highlighter(new[] { "KÖR vármegyei" }).FindMatches(page).Count);
    }
}
