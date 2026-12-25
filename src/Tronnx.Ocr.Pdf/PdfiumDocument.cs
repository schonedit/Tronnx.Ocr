using System.Runtime.InteropServices;
using Tronnx.Ocr.Imaging;
using static Tronnx.Ocr.Pdf.PdfiumNative;

namespace Tronnx.Ocr.Pdf;

/// <summary>Egy memóriában lévő PDF a PDFiumban, oldalankénti képpé alakításhoz.</summary>
internal sealed class PdfiumDocument : IDisposable
{
    private const int MaxPixelSide = 10000;

    private GCHandle _pin;       // a PDFium a teljes élettartam alatt olvassa a puffert
    private IntPtr _doc;

    private PdfiumDocument(GCHandle pin, IntPtr doc)
    {
        _pin = pin;
        _doc = doc;
    }

    public static PdfiumDocument Open(byte[] pdfBytes, string? password = null)
    {
        EnsureInitialized();
        var pin = GCHandle.Alloc(pdfBytes, GCHandleType.Pinned);
        lock (Sync)
        {
            var doc = FPDF_LoadMemDocument(pin.AddrOfPinnedObject(), pdfBytes.Length, password);
            if (doc == IntPtr.Zero)
            {
                uint err = FPDF_GetLastError();
                pin.Free();
                throw new InvalidDataException(err == 4
                    ? "The PDF is password protected."
                    : $"PDFium could not open the PDF (error {err}).");
            }
            return new PdfiumDocument(pin, doc);
        }
    }

    public int PageCount
    {
        get { lock (Sync) return FPDF_GetPageCount(_doc); }
    }

    /// <summary>
    /// Az oldal képpé alakítása <paramref name="dpi"/> felbontással, fehér háttérrel, és a
    /// pixel → PDF-koordináta leképezés (a PDFium a CropBoxot és a /Rotate-et is figyelembe veszi),
    /// valamint az oldal megjelenített mérete pontban (elforgatás után).
    /// </summary>
    public (BgrImage Image, PageTransform Transform, double WidthPt, double HeightPt) Render(int pageIndex, int dpi)
    {
        lock (Sync)
        {
            var page = FPDF_LoadPage(_doc, pageIndex);
            if (page == IntPtr.Zero)
                throw new InvalidDataException($"PDFium could not load page {pageIndex + 1}.");
            try
            {
                double scale = dpi / 72.0;
                double widthPt = FPDF_GetPageWidthF(page), heightPt = FPDF_GetPageHeightF(page);
                int w = (int)Math.Round(widthPt * scale);
                int h = (int)Math.Round(heightPt * scale);
                double shrink = Math.Min(1.0, (double)MaxPixelSide / Math.Max(w, h));
                w = Math.Max(1, (int)(w * shrink));
                h = Math.Max(1, (int)(h * shrink));

                var bmp = FPDFBitmap_Create(w, h, 1);
                if (bmp == IntPtr.Zero)
                    throw new OutOfMemoryException($"PDFium could not allocate a {w}x{h} bitmap.");
                try
                {
                    FPDFBitmap_FillRect(bmp, 0, 0, w, h, 0xFFFFFFFF);
                    FPDF_RenderPageBitmap(bmp, page, 0, 0, w, h, 0, FPDF_ANNOT);

                    int stride = FPDFBitmap_GetStride(bmp);
                    var buffer = new byte[stride * h];
                    Marshal.Copy(FPDFBitmap_GetBuffer(bmp), buffer, 0, buffer.Length);
                    var image = BgrImage.FromBgra(buffer, w, h, stride, premultiplied: false);

                    // Három pont elég az affin leképezéshez: (0,0), (w,0), (0,h).
                    FPDF_DeviceToPage(page, 0, 0, w, h, 0, 0, 0, out double ox, out double oy);
                    FPDF_DeviceToPage(page, 0, 0, w, h, 0, w, 0, out double xx, out double xy);
                    FPDF_DeviceToPage(page, 0, 0, w, h, 0, 0, h, out double yx, out double yy);
                    var transform = new PageTransform(ox, oy, (xx - ox) / w, (xy - oy) / w, (yx - ox) / h, (yy - oy) / h);

                    return (image, transform, widthPt, heightPt);
                }
                finally
                {
                    FPDFBitmap_Destroy(bmp);
                }
            }
            finally
            {
                FPDF_ClosePage(page);
            }
        }
    }

    public void Dispose()
    {
        lock (Sync)
        {
            if (_doc != IntPtr.Zero)
            {
                FPDF_CloseDocument(_doc);
                _doc = IntPtr.Zero;
            }
        }
        if (_pin.IsAllocated)
            _pin.Free();
    }
}
