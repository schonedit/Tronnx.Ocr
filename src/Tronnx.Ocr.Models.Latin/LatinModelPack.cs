namespace Tronnx.Ocr.Models;

/// <summary>
/// A gyári modellcsomag: PP-OCRv5 mobile detektor + PP-OCRv6 small felismerő (latin írású nyelvek,
/// köztük a magyar). Ingyenes, Apache 2.0. A 2.1-től a v6 small felismerő az alap: a magyar ő/ű-hibák
/// nagyjából feleződtek a v5-höz képest, és sűrű soroknál sem ejt ki betűket. A ritka ű → ü/ú
/// tévesztésekre a finomhangolt magyar modell a Tronnx.Ocr.Pro csomagban lesz.
/// A 2.2-től a felismerő utolsó rétegéből ki vannak vágva a latin írásban elő nem forduló karakterek
/// (kínai, japán, koreai, cirill, arab stb.; 18 710 → 2473 osztály): a felismert szöveg ugyanaz,
/// a felismerés kb. 13–18%-kal gyorsabb, a modell 21 MB helyett 13 MB.
/// </summary>
public sealed class LatinModelPack : EmbeddedModelPack
{
    private static readonly string[] SupportedLanguages =
    [
        "en", "de", "fr", "es", "it", "pt", "nl", "pl", "cs", "sk", "hu", "hr", "bs", "sr", "sl",
        "da", "no", "sv", "is", "et", "lt", "sq", "cy", "ga", "id", "ms", "af", "oc", "uz", "mi", "tr", "la",
    ];

    public LatinModelPack()
        : base(typeof(LatinModelPack).Assembly,
            "Tronnx.Models.Latin.det.onnx",
            "Tronnx.Models.Latin.rec.onnx",
            "Tronnx.Models.Latin.dict.txt")
    {
    }

    public override string Name => "latin-ppocrv6-small";

    public override IReadOnlyList<string> Languages => SupportedLanguages;
}
