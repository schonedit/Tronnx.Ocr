using System.Runtime.InteropServices;

namespace Tronnx.Ocr.Pdf;

/// <summary>
/// A PDFium natív könyvtár néhány függvénye, amennyi az oldalak képpé alakításához kell.
/// A könyvtárat a bblanchon.PDFium.* csomagok hozzák platformonként (pdfium.dll / libpdfium.so / libpdfium.dylib).
/// A PDFium nem szálbiztos: minden hívás a <see cref="Sync"/> zár alatt fut.
/// </summary>
internal static class PdfiumNative
{
    private const string Lib = "pdfium";

    public static readonly object Sync = new();
    private static bool _initialized;

    public static void EnsureInitialized()
    {
        lock (Sync)
        {
            if (_initialized) return;
            FPDF_InitLibrary();
            _initialized = true;
        }
    }

    public const int FPDF_ANNOT = 0x01;

    [DllImport(Lib)] public static extern void FPDF_InitLibrary();

    [DllImport(Lib)]
    public static extern IntPtr FPDF_LoadMemDocument(IntPtr data, int size, [MarshalAs(UnmanagedType.LPStr)] string? password);

    [DllImport(Lib)] public static extern uint FPDF_GetLastError();
    [DllImport(Lib)] public static extern void FPDF_CloseDocument(IntPtr document);
    [DllImport(Lib)] public static extern int FPDF_GetPageCount(IntPtr document);
    [DllImport(Lib)] public static extern IntPtr FPDF_LoadPage(IntPtr document, int pageIndex);
    [DllImport(Lib)] public static extern void FPDF_ClosePage(IntPtr page);

    /// <summary>Az oldal megjelenített szélessége pontban (a /Rotate már beleszámít).</summary>
    [DllImport(Lib)] public static extern float FPDF_GetPageWidthF(IntPtr page);

    [DllImport(Lib)] public static extern float FPDF_GetPageHeightF(IntPtr page);

    /// <summary>alpha = 1 → BGRA bitkép.</summary>
    [DllImport(Lib)] public static extern IntPtr FPDFBitmap_Create(int width, int height, int alpha);

    [DllImport(Lib)] public static extern int FPDFBitmap_FillRect(IntPtr bitmap, int left, int top, int width, int height, uint color);
    [DllImport(Lib)] public static extern IntPtr FPDFBitmap_GetBuffer(IntPtr bitmap);
    [DllImport(Lib)] public static extern int FPDFBitmap_GetStride(IntPtr bitmap);
    [DllImport(Lib)] public static extern void FPDFBitmap_Destroy(IntPtr bitmap);

    [DllImport(Lib)]
    public static extern void FPDF_RenderPageBitmap(IntPtr bitmap, IntPtr page, int startX, int startY, int sizeX, int sizeY, int rotate, int flags);

    /// <summary>Képpont (eszközkoordináta) → az oldal saját PDF-koordinátái (pont, origó lent).</summary>
    [DllImport(Lib)]
    public static extern int FPDF_DeviceToPage(IntPtr page, int startX, int startY, int sizeX, int sizeY, int rotate,
        int deviceX, int deviceY, out double pageX, out double pageY);
}
