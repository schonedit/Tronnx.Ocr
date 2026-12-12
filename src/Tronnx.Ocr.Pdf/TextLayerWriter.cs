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
        {
            for (int i = 0; i < line.Words.Count; i++)
            {
                bool last = i == line.Words.Count - 1;
                WriteWord(page, line.Words[i], transform, trailingSpace: !last);
            }
        }
        page.SetTextRenderingMode(TextRenderingMode.Fill);
    }

    private void WriteWord(PdfPageBuilder page, OcrWord word, PageTransform t, bool trailingSpace)
    {
        if (string.IsNullOrWhiteSpace(word.Text))
            return;

        var q = word.Box;
        var tl = t.Map(q.TopLeft);
        var tr = t.Map(q.TopRight);
        var bl = t.Map(q.BottomLeft);
        double widthPt = Distance(tl, tr);
        double heightPt = Distance(tl, bl);
        if (widthPt < 0.5 || heightPt < 0.5)
            return;

        // A PdfPig nem tud szöveget forgatni: a szót vízszintesen, a doboz közepére igazítva tesszük le.
        // Kis dőlésnél (szkennelés) ez keresésnél és kijelölésnél nem zavaró.
        var c = t.Map(q.Center);
        double baselineY = c.Y - 0.25 * heightPt;  // latin szövegnél az alapvonal kb. a doboz alsó negyedében
        double startX = c.X - widthPt / 2;

        var text = word.Text + (trailingSpace ? " " : "");
        var runs = SplitByFont(text);
        if (runs == null)
        {
            SkippedWords++;
            return;
        }

        // Betűméret: a szó (szóköz nélküli) szélessége egyezzen a doboz szélességével.
        double unitWidth = 0;
        try
        {
            foreach (var (font, part) in runs)
                unitWidth += Measure(page, part, 1, font);
            if (trailingSpace)
                unitWidth -= Measure(page, " ", 1, runs[^1].Font);
        }
        catch
        {
            SkippedWords++;   // pl. hiányzó karakter a betűtípusban
            return;
        }
        if (unitWidth <= 0)
            return;

        double size = Math.Clamp(widthPt / unitWidth, 0.5 * heightPt, 1.6 * heightPt);
        size = Math.Max(1, size);

        double x = startX;
        foreach (var (font, part) in runs)
        {
            page.AddText(part, size, new PdfPoint(x, baselineY), font);
            x += Measure(page, part, size, font);
        }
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
