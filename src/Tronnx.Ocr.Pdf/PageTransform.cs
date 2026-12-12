namespace Tronnx.Ocr.Pdf;

/// <summary>
/// Affin leképezés a kép pixelkoordinátáiból (origó bal fent, y lefelé) a PDF-oldal
/// koordinátáiba (pont, origó bal lent, y felfelé): <c>P = Origin + x·Ex + y·Ey</c>.
/// </summary>
internal readonly record struct PageTransform(
    double OriginX, double OriginY,
    double ExX, double ExY,
    double EyX, double EyY)
{
    /// <summary>Képoldal: a kép kitölti az egész oldalt, s = pont/pixel.</summary>
    public static PageTransform ForImagePage(double pageHeightPt, double pointsPerPixel)
        => new(0, pageHeightPt, pointsPerPixel, 0, 0, -pointsPerPixel);

    public (double X, double Y) Map(double x, double y)
        => (OriginX + x * ExX + y * EyX, OriginY + x * ExY + y * EyY);

    public (double X, double Y) Map(OcrPoint p) => Map(p.X, p.Y);
}
