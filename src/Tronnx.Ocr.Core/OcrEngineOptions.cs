using Microsoft.ML.OnnxRuntime;

namespace Tronnx.Ocr;

/// <summary>Az OCR-motor beállításai. Az alapértékek dokumentumszkenekre (150–300 dpi) vannak hangolva.</summary>
public sealed class OcrEngineOptions
{
    /// <summary>
    /// A detektor bemenetének hosszabb oldala legfeljebb ennyi pixel. Nagyobb érték: apróbb betűket
    /// is megtalál, de lassabb. Mérés (300 dpi-s A4, 11 pt): 960-nál is hibátlan detektálás.
    /// </summary>
    public int DetectionMaxSideLength { get; set; } = 960;

    /// <summary>A valószínűségi térkép küszöbe (pixel = szöveg, ha p &gt; küszöb).</summary>
    public float DetectionThreshold { get; set; } = 0.3f;

    /// <summary>Egy doboz átlagos valószínűségének minimuma; ez alatt eldobjuk.</summary>
    public float BoxThreshold { get; set; } = 0.6f;

    /// <summary>A doboz kitágításának mértéke (a DB a betűk „magját" jósolja).</summary>
    public float UnclipRatio { get; set; } = 1.5f;

    /// <summary>
    /// Hány szövegsort ismerjen fel egy modellhívás. Mérés: 6 magos gépen 1–8 között nincs érdemi
    /// különbség, 2 magos gépen a 8-as köteg ~25%-kal lassabb a 2–4-esnél, ezért az alap 4.
    /// </summary>
    public int RecognitionBatchSize { get; set; } = 4;

    /// <summary>
    /// Ha nagyobb 0-nál, a felismerő köteg szélességét ennek többszörösére kerekítjük fel. GPU-n
    /// (főleg DirectML-lel) a minden kötegnél más bemeneti méret lassú, mert a futtató minden új
    /// méretre újra előkészül; kerekítve a méretek ismétlődnek. CPU-n nincs rá szükség (alap: 0).
    /// </summary>
    public int RecognitionWidthStep { get; set; }

    /// <summary>
    /// Az ennél kisebb bizonyosságú sorokat vízszintesen nyújtva újra felismerjük (0 = kikapcsolva).
    /// Hosszú, sűrűn szedett soroknál a modell betűket ejthet ki; ezt javítja. Jó minőségű oldalon
    /// nincs ilyen sor, így ott alig lassít. Alap: 0,98 (a PP-OCRv6 felismerő bizonyossága magasabb,
    /// mint a v5-é, ezért a v5-ös 0,95 itt kevés sort fogna meg; mérve: a sorok kb. 12%-a kerül újrapróbára).
    /// </summary>
    public float RetryConfidenceThreshold { get; set; } = 0.98f;

    /// <summary>Az újrapróbánál ennyiszeresére nyújtjuk a sort vízszintesen (alap: 1,5).</summary>
    public float RetryStretch { get; set; } = 1.5f;

    /// <summary>Az ennél kisebb bizonyosságú sorokat kihagyjuk az eredményből.</summary>
    public float MinLineConfidence { get; set; } = 0.5f;

    /// <summary>
    /// Hány szövegsor-köteget ismerjen fel párhuzamosan. 1 (alap) = soros feldolgozás, az ONNX Runtime
    /// belső szálaival; 0 = a logikai processzorok száma.
    /// Mérés (6 mag / 12 logikai, 53 soros A4): soros 1550 ms, párhuzamos (6) 1890 ms – sok sornál az ORT
    /// belső szálkezelése jobb. Csak kevés, nagyon eltérő hosszúságú sornál érdemes kipróbálni.
    /// </summary>
    public int RecognitionParallelism { get; set; } = 1;

    /// <summary>
    /// ONNX Runtime szálak modellhívásonként (0 = automatikus). Automatikus módban a detektor az ORT
    /// alapértékét kapja, a felismerő párhuzamos módban 1 szálat (a párhuzamosság a sorok között van).
    /// </summary>
    public int IntraOpThreads { get; set; }

    /// <summary>
    /// Bővítési pont a munkamenet-beállításokhoz – pl. a későbbi GPU-csomag itt adja hozzá
    /// a DirectML / CUDA végrehajtót. A beépített beállítások után fut.
    /// </summary>
    public Action<SessionOptions>? ConfigureSession { get; set; }
}
