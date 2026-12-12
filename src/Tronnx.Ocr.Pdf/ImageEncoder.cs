using System.Runtime.InteropServices;
using SkiaSharp;
using Tronnx.Ocr.Imaging;

namespace Tronnx.Ocr.Pdf;

/// <summary>Képek előkészítése a PDF-be ágyazáshoz.</summary>
internal static class ImageEncoder
{
    /// <summary>BgrImage → JPEG bájtok.</summary>
    public static byte[] ToJpeg(BgrImage image, int quality)
    {
        int w = image.Width, h = image.Height;
        using var bitmap = new SKBitmap(new SKImageInfo(w, h, SKColorType.Bgra8888, SKAlphaType.Opaque));
        int rowBytes = bitmap.RowBytes;
        var row = new byte[rowBytes];
        var src = image.Pixels;
        IntPtr dst = bitmap.GetPixels();

        for (int y = 0; y < h; y++)
        {
            int s = y * w * 3;
            for (int x = 0; x < w; x++)
            {
                row[x * 4] = src[s + x * 3];
                row[x * 4 + 1] = src[s + x * 3 + 1];
                row[x * 4 + 2] = src[s + x * 3 + 2];
                row[x * 4 + 3] = 255;
            }
            Marshal.Copy(row, 0, dst + y * rowBytes, rowBytes);
        }

        using var data = bitmap.Encode(SKEncodedImageFormat.Jpeg, quality)
            ?? throw new InvalidOperationException("JPEG encoding failed.");
        return data.ToArray();
    }

    /// <summary>
    /// Igaz, ha az eredeti fájl változtatás nélkül beágyazható: JPEG, és nincs EXIF-forgatás
    /// (különben a PDF-ben elforgatva jelenne meg, míg az OCR a kiegyenesített képen futott).
    /// Így a szkenner JPEG-je újratömörítés és minőségromlás nélkül kerül a PDF-be.
    /// </summary>
    public static bool CanEmbedOriginalJpeg(byte[] fileBytes)
    {
        if (fileBytes.Length < 3 || fileBytes[0] != 0xFF || fileBytes[1] != 0xD8 || fileBytes[2] != 0xFF)
            return false;
        using var data = SKData.CreateCopy(fileBytes);
        using var codec = SKCodec.Create(data);
        return codec != null && codec.EncodedOrigin == SKEncodedOrigin.TopLeft;
    }
}
