namespace Tronnx.Ocr.Pdf;

/// <summary>A PDF-készítés beállításai.</summary>
public sealed class PdfOcrOptions
{
    /// <summary>
    /// Képekből készült PDF-nél a kép felbontása (dpi), ebből jön az oldal mérete.
    /// null (alap): az oldal hosszabbik oldala A4-es méretű (297 mm), az arány a képé.
    /// </summary>
    public float? ImageDpi { get; set; }

    /// <summary>PDF bemenetnél ekkora felbontásban rendereljük az oldalt az OCR-hez (alap: 300).</summary>
    public int RenderDpi { get; set; } = 300;

    /// <summary>
    /// PDF bemenetnél kihagyjuk azokat az oldalakat, amelyeken már van szövegréteg
    /// (legalább <see cref="MinExistingLetters"/> karakter). Alap: igen.
    /// </summary>
    public bool SkipPagesWithText { get; set; } = true;

    /// <summary>Ennyi meglévő karaktertől számít egy oldal „már szöveges"-nek (alap: 30).</summary>
    public int MinExistingLetters { get; set; } = 30;

    /// <summary>JPEG-minőség, ha a képet újra kell kódolni (pl. kiemelés vagy PNG bemenet miatt). Alap: 90.</summary>
    public int JpegQuality { get; set; } = 90;
}

/// <summary>Egy oldal eredménye.</summary>
/// <param name="PageNumber">1-től számozva.</param>
/// <param name="Ocr">Az OCR eredménye; null, ha az oldalt kihagytuk, mert már volt szövege.</param>
/// <param name="Text">Az oldal szövege (OCR-ből, vagy kihagyott oldalnál a meglévő szövegrétegből).</param>
/// <param name="Highlights">Hány szót emeltünk ki az oldalon.</param>
public sealed record PdfPageResult(int PageNumber, OcrPage? Ocr, string Text, int Highlights)
{
    public bool SkippedExistingText => Ocr is null;
}

/// <summary>Az egész dokumentum eredménye.</summary>
public sealed class PdfOcrResult
{
    internal PdfOcrResult(IReadOnlyList<PdfPageResult> pages, int skippedWords)
    {
        Pages = pages;
        SkippedWords = skippedWords;
        Text = string.Join("\n\n", pages.Select(p => p.Text));
    }

    public IReadOnlyList<PdfPageResult> Pages { get; }

    /// <summary>Az összes oldal szövege, az oldalak között üres sorral.</summary>
    public string Text { get; }

    /// <summary>Az összes kiemelt szó száma.</summary>
    public int Highlights => Pages.Sum(p => p.Highlights);

    /// <summary>Hány felismert szó nem került a szövegrétegbe, mert a betűtípus nem tudta megjeleníteni.</summary>
    public int SkippedWords { get; }
}
