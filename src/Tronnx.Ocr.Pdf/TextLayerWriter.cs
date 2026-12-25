using UglyToad.PdfPig.Core;
using UglyToad.PdfPig.Writer;

namespace Tronnx.Ocr.Pdf;

/// <summary>
/// Láthatatlan szövegréteg írása egy PDF-oldalra (text rendering mode 3 = „se kitöltés, se körvonal"):
/// a szöveg nem látszik, de kijelölhető, kereshető és másolható. Minden szó a saját OCR-dobozára kerül.
///
/// Betűtípus: beágyazott DejaVu Sans, csak a használt karakterekkel. A PdfPig egy egyszerű TrueType
/// betűtípusban legfeljebb 255 különböző karaktert enged, ezért ha egy dokumentumban ennél több kell
/// (pl. több nyelv vegyesen), automatikusan újabb betűtípus-példányt nyitunk.
/// </summary>
internal sealed class TextLayerWriter
{
    private const int CharsPerFont = 240;
    private static readonly Lazy<byte[]> FontBytes = new(LoadFont);

    private readonly PdfDocumentBuilder _builder;
    private readonly List<(PdfDocumentBuilder.AddedFont Font, HashSet<char> Chars)> _fonts = new();
    private readonly Dictionary<char, int> _fontOf = new();

    public TextLayerWriter(PdfDocumentBuilder builder) => _builder = builder;

    /// <summary>Hány szót kellett kihagyni, mert a betűtípus nem tudta megjeleníteni.</summary>
    public int SkippedWords { get; private set; }

    public void Write(PdfPageBuilder page, OcrPage ocr, PageTransform transform)
    {
        page.SetTextRenderingMode(TextRenderingMode.Neither);
        foreach (var line in ocr.Lines)
            WriteLine(page, line, transform);
        page.SetTextRenderingMode(TextRenderingMode.Fill);
    }

    /// <summary>Egy szó helye a PDF-oldalon (pontban): vízszintes kiterjedés, alapvonal, magasság.</summary>
    private readonly record struct WordSlot(string Text, double X0, double X1, double Baseline, double Height);

    /// <summary>
    /// Egy sor szavai balról jobbra. Fontos, hogy a szavak ne fedjék át egymást, és a szóköz a két szó
    /// közötti résbe kerüljön: ha a szóköz belelóg a következő szóba, a PDF-olvasók eldobják, és a szavakat
    /// egybeírják („October14,1998"), amitől a több szavas keresés nem talál. Az OCR szódobozai a CTC
    /// miatt kicsit bőkezűek és összeérhetnek, ezért minden szót a következő kezdete előtt lezárunk.
    /// </summary>
    private void WriteLine(PdfPageBuilder page, OcrLine line, PageTransform t)
    {
        var slots = new List<WordSlot>(line.Words.Count);
        foreach (var word in line.Words)
        {
            if (string.IsNullOrWhiteSpace(word.Text))
                continue;
            var q = word.Box;
            var tl = t.Map(q.TopLeft);
            var tr = t.Map(q.TopRight);
            var bl = t.Map(q.BottomLeft);
            double widthPt = Distance(tl, tr);
            double heightPt = Distance(tl, bl);
            if (widthPt < 0.5 || heightPt < 0.5)
                continue;

            // A PdfPig nem tud szöveget forgatni: a szót vízszintesen, a doboz közepére igazítva tesszük le.
            // Kis dőlésnél (szkennelés) ez keresésnél és kijelölésnél nem zavaró.
            var c = t.Map(q.Center);
            slots.Add(new WordSlot(word.Text, c.X - widthPt / 2, c.X + widthPt / 2,
                c.Y - 0.25 * heightPt,   // latin szövegnél az alapvonal kb. a doboz alsó negyedében
                heightPt));
        }
        slots.Sort((a, b) => a.X0.CompareTo(b.X0));

        double? prevEnd = null;
        WordSlot prev = default;
        for (int i = 0; i < slots.Count; i++)
        {
            var w = slots[i];

            // A szó legfeljebb a következő szó kezdete előtt egy kis résig tarthat.
            double limit = i + 1 < slots.Count ? Math.Min(w.X1, slots[i + 1].X0 - 0.15 * w.Height) : w.X1;
            double target = Math.Max(limit - w.X0, 0.5 * (w.X1 - w.X0));

            if (prevEnd is double pe && w.X0 - pe > 0.5)
                WriteSpace(page, pe, w.X0, prev.Baseline, prev.Height);

            prevEnd = WriteWord(page, w.Text, w.X0, w.Baseline, target, w.Height);
            prev = w;
        }
    }

    /// <summary>A szót <paramref name="x0"/>-tól kezdve, kb. <paramref name="targetWidth"/> szélesen írja ki. Visszaadja a végét, vagy null-t, ha kimaradt.</summary>
    private double? WriteWord(PdfPageBuilder page, string text, double x0, double baseline, double targetWidth, double heightPt)
    {
        var runs = SplitByFont(text);
        if (runs == null)
        {
            SkippedWords++;
            return null;
        }

        // Betűméret: a szó szélessége egyezzen a rendelkezésre álló szélességgel.
        double unitWidth = 0;
        try
        {
            foreach (var (font, part) in runs)
                unitWidth += Measure(page, part, 1, font);
        }
        catch
        {
            SkippedWords++;   // pl. hiányzó karakter a betűtípusban
            return null;
        }
        if (unitWidth <= 0)
            return null;

        double size = Math.Max(1, Math.Clamp(targetWidth / unitWidth, 0.4 * heightPt, 1.6 * heightPt));

        double x = x0;
        foreach (var (font, part) in runs)
        {
            page.AddText(part, size, new PdfPoint(x, baseline), font);
            x += Measure(page, part, size, font);
        }
        return x;
    }

    /// <summary>Egy szóköz pontosan a két szó közötti résbe (legfeljebb akkora, mint a rés).</summary>
    private void WriteSpace(PdfPageBuilder page, double x0, double x1, double baseline, double heightPt)
    {
        var runs = SplitByFont(" ");
        if (runs == null || runs.Count != 1)
            return;
        var font = runs[0].Font;
        double unit = Measure(page, " ", 1, font);
        if (unit <= 0)
            return;
        double size = Math.Min((x1 - x0) / unit, 1.6 * heightPt);
        if (size < 1)
            return;
        page.AddText(" ", size, new PdfPoint(x0, baseline), font);
    }

    private static double Measure(PdfPageBuilder page, string text, double size, PdfDocumentBuilder.AddedFont font)
    {
        var letters = page.MeasureText(text, size, new PdfPoint(0, 0), font);
        return letters.Count == 0 ? 0 : letters[^1].EndBaseLine.X - letters[0].StartBaseLine.X;
    }

    /// <summary>A szöveget olyan darabokra bontja, amelyek egy-egy betűtípus-példányba esnek.</summary>
    private List<(PdfDocumentBuilder.AddedFont Font, string Part)>? SplitByFont(string text)
    {
        var runs = new List<(PdfDocumentBuilder.AddedFont, string)>();
        var sb = new System.Text.StringBuilder();
        int current = -1;
        foreach (char ch in text)
        {
            if (char.IsSurrogate(ch) || char.IsControl(ch))
                return null; // a PdfPig egyszerű betűtípusa nem kezel helyettesítő párokat
            int f = FontFor(ch);
            if (f != current && sb.Length > 0)
            {
                runs.Add((_fonts[current].Font, sb.ToString()));
                sb.Clear();
            }
            current = f;
            sb.Append(ch);
        }
        if (sb.Length > 0)
            runs.Add((_fonts[current].Font, sb.ToString()));
        return runs;
    }

    private int FontFor(char ch)
    {
        if (_fontOf.TryGetValue(ch, out int index))
            return index;
        if (_fonts.Count == 0 || _fonts[^1].Chars.Count >= CharsPerFont)
            _fonts.Add((_builder.AddTrueTypeFont(FontBytes.Value), new HashSet<char>()));
        index = _fonts.Count - 1;
        _fonts[index].Chars.Add(ch);
        _fontOf[ch] = index;
        return index;
    }

    private static double Distance((double X, double Y) a, (double X, double Y) b)
        => Math.Sqrt((a.X - b.X) * (a.X - b.X) + (a.Y - b.Y) * (a.Y - b.Y));

    private static byte[] LoadFont()
    {
        using var s = typeof(TextLayerWriter).Assembly.GetManifestResourceStream("Tronnx.Pdf.DejaVuSans.ttf")
            ?? throw new InvalidOperationException("Embedded font 'Tronnx.Pdf.DejaVuSans.ttf' not found.");
        var bytes = new byte[s.Length];
        s.ReadExactly(bytes);
        return bytes;
    }
}
