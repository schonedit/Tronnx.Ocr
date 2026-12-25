using System.Globalization;
using Tronnx.Ocr.Imaging;

namespace Tronnx.Ocr.Pdf;

/// <summary>
/// Kifejezések megkeresése az OCR-eredményben és kiemelésük a képen.
///
/// Egyezés: kis- és nagybetűre érzéketlen, ékezetre érzékeny („kor" ≠ „kör"). Minden keresett szónak
/// benne kell lennie a megfelelő OCR-szóban (így a „Bihar" megtalálja a „Hajdú-Bihar"-t is), több szavas
/// kifejezésnél a szavaknak egymás után kell következniük.
///
/// Szkennelt oldalon a kiemelést a képbe „égetjük": a PdfPig nem tud átlátszó rajzolást, és a kép
/// úgyis mindent eltakarna. Szorzó keveréssel festünk sárgára, így a fekete betű fekete marad.
/// Szöveges PDF-oldalon a sárga téglalap az eredeti tartalom alá kerül (lásd PdfOcr).
/// </summary>
internal sealed class Highlighter
{
    // BGR sorrendben: (B, G, R) – világos citromsárga
    private const float YellowB = 60f / 255f, YellowG = 235f / 255f, YellowR = 1f;

    private readonly List<string[]> _targets;

    public Highlighter(IEnumerable<string> targets)
    {
        _targets = targets
            .Select(t => t.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Select(Normalize).Where(s => s.Length > 0).ToArray())
            .Where(t => t.Length > 0)
            .ToList();
    }

    public bool IsEmpty => _targets.Count == 0;

    /// <summary>A találatok szódobozai az OCR-eredményben (egy kifejezés több szóból is állhat).</summary>
    public List<Quad> FindMatches(OcrPage page)
    {
        var words = page.Words.ToList();
        return FindMatchIndices(words.Select(w => w.Text).ToList()).Select(i => words[i].Box).ToList();
    }

    /// <summary>
    /// Mely szavak (indexek, olvasási sorrendben) tartoznak valamelyik keresett kifejezéshez.
    /// Bármilyen szólistán működik: OCR-eredményen és egy PDF meglévő szövegrétegén is.
    /// </summary>
    public List<int> FindMatchIndices(IReadOnlyList<string> words)
    {
        var normalized = words.Select(Normalize).ToArray();
        var hits = new List<int>();
        var used = new bool[words.Count];

        for (int i = 0; i < words.Count; i++)
        {
            foreach (var target in _targets)
            {
                if (i + target.Length > words.Count) continue;
                bool match = true;
                for (int k = 0; k < target.Length && match; k++)
                    match = normalized[i + k].Contains(target[k], StringComparison.Ordinal);
                if (!match) continue;

                for (int k = 0; k < target.Length; k++)
                {
                    if (used[i + k]) continue;
                    used[i + k] = true;
                    hits.Add(i + k);
                }
            }
        }
        return hits;
    }

    /// <summary>A kép másolatán sárgára színezi a dobozokat.</summary>
    public static BgrImage Burn(BgrImage image, IReadOnlyList<Quad> boxes)
    {
        var px = (byte[])image.Pixels.Clone();
        int w = image.Width, h = image.Height;

        foreach (var q in boxes)
        {
            int x0 = Math.Max(0, (int)MathF.Floor(q.Left)), x1 = Math.Min(w - 1, (int)MathF.Ceiling(q.Right));
            int y0 = Math.Max(0, (int)MathF.Floor(q.Top)), y1 = Math.Min(h - 1, (int)MathF.Ceiling(q.Bottom));
            for (int y = y0; y <= y1; y++)
            {
                for (int x = x0; x <= x1; x++)
                {
                    if (!Inside(q, x + 0.5f, y + 0.5f)) continue;
                    int o = (y * w + x) * 3;
                    px[o] = (byte)(px[o] * YellowB);
                    px[o + 1] = (byte)(px[o + 1] * YellowG);
                    px[o + 2] = (byte)(px[o + 2] * YellowR);
                }
            }
        }
        return new BgrImage(w, h, px);
    }

    /// <summary>Konvex négyszögön belül van-e a pont (mind a négy él ugyanazon oldalán).</summary>
    private static bool Inside(Quad q, float x, float y)
    {
        static float Side(OcrPoint a, OcrPoint b, float px, float py) => (b.X - a.X) * (py - a.Y) - (b.Y - a.Y) * (px - a.X);
        float s1 = Side(q.TopLeft, q.TopRight, x, y);
        float s2 = Side(q.TopRight, q.BottomRight, x, y);
        float s3 = Side(q.BottomRight, q.BottomLeft, x, y);
        float s4 = Side(q.BottomLeft, q.TopLeft, x, y);
        return (s1 >= 0 && s2 >= 0 && s3 >= 0 && s4 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0 && s4 <= 0);
    }

    private static string Normalize(string s)
    {
        int start = 0, end = s.Length;
        while (start < end && (char.IsPunctuation(s[start]) || char.IsSymbol(s[start]))) start++;
        while (end > start && (char.IsPunctuation(s[end - 1]) || char.IsSymbol(s[end - 1]))) end--;
        return s[start..end].ToLower(CultureInfo.InvariantCulture);
    }
}
