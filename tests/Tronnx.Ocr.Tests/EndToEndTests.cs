using Tronnx.Ocr.Models;
using Xunit;

namespace Tronnx.Ocr.Tests;

/// <summary>Valódi modellekkel futó teszt. A motor betöltése drága, ezért osztályonként egyszer.</summary>
public sealed class EngineFixture : IDisposable
{
    public OcrEngine Engine { get; } = OcrEngine.Create(new LatinModelPack());
    public void Dispose() => Engine.Dispose();
}

public class EndToEndTests : IClassFixture<EngineFixture>
{
    private readonly OcrEngine _engine;

    public EndToEndTests(EngineFixture fixture) => _engine = fixture.Engine;

    [Theory]
    [InlineData("assets/hu_test.png")]
    [InlineData("assets/hu_test_rot.png")] // 4°-kal elforgatva
    public void ReadsHungarianText(string path)
    {
        var page = _engine.Recognize(path);

        Assert.Equal(5, page.Lines.Count);
        Assert.Contains("Tisztelt Ügyfelünk! Értesítjük, hogy a szerződése", page.Text);
        Assert.Contains("Fizetendő összeg: 12 345 Ft.", page.Text);
        Assert.All(page.Lines, l => Assert.True(l.Confidence > 0.9f));
    }

    [Fact]
    public void ParallelAndSequentialRecognitionGiveSameResult()
    {
        // A fixture motorja az alapbeállítással (soros felismerés) fut; ez itt a párhuzamos.
        using var parallel = OcrEngine.Create(new LatinModelPack(), new OcrEngineOptions { RecognitionParallelism = 4 });

        foreach (var path in new[] { "assets/hu_test.png", "assets/hu_test_rot.png" })
        {
            var a = parallel.Recognize(path);
            var b = _engine.Recognize(path);

            Assert.Equal(b.Text, a.Text);
            Assert.Equal(b.Lines.Count, a.Lines.Count);
            // A szöveg azonos; a bizonyosság kissé eltérhet, mert más kötegben más a jobb oldali
            // kitöltés szélessége, és a modell a teljes sort látja (Pythonban mérve: max. 0,011).
            for (int i = 0; i < a.Lines.Count; i++)
                Assert.True(MathF.Abs(a.Lines[i].Confidence - b.Lines[i].Confidence) < 0.03f,
                    $"line {i}: {a.Lines[i].Confidence} vs {b.Lines[i].Confidence}");
        }
    }

    [Fact]
    public void ReportsDetailedTimings()
    {
        var t = _engine.Recognize("assets/hu_test.png").Timings;
        Assert.True(t.DetectionInferenceMs > 0 && t.DetectionInferenceMs <= t.DetectionMs);
        Assert.True(t.RecognitionInferenceMs > 0);
        Assert.True(t.RecognitionDecodeMs >= 0);
        Assert.True(t.RecognitionInferenceMs + t.RecognitionDecodeMs <= t.RecognitionMs);
    }

    [Fact]
    public void WidthStepKeepsTheText()
    {
        // A GPU-hoz szánt méretkerekítés csak több jobb oldali kitöltést ad; a szöveg nem változhat érdemben.
        using var stepped = OcrEngine.Create(new LatinModelPack(), new OcrEngineOptions { RecognitionWidthStep = 320 });
        var page = stepped.Recognize("assets/hu_test.png");
        Assert.Equal(5, page.Lines.Count);
        Assert.Contains("Tisztelt Ügyfelünk! Értesítjük, hogy a szerződése", page.Text);
        Assert.Contains("Fizetendő összeg: 12 345 Ft.", page.Text);
    }

    [Fact]
    public void RetriesSqueezedLines()
    {
        // Szintetikus „rossz szken": félkövér, vastagított, keskenyre összenyomott sorok zajjal.
        // A v5 felismerő itt újrapróba nélkül betűk tucatjait ejtette ki (~70% karakterhiba); a v6 small
        // már újrapróba nélkül is jól olvassa. Ezért azt ellenőrizzük, hogy az alapbeállítás helyes, és hogy
        // ha minden sor újrapróbát kap (küszöb 1,0), az újrapróba kódútja sem ront az eredményen.
        const string hu = "Kérjük, hogy a szerződés módosítását legkésőbb péntekig küldje vissza,";
        const string en = "reorganized by client surname rather than by project number. Active";

        var page = _engine.Recognize("assets/hu_dense.png");
        Assert.Contains(hu, page.Text);
        Assert.Contains(en, page.Text);

        using var retryAll = OcrEngine.Create(new LatinModelPack(), new OcrEngineOptions { RetryConfidenceThreshold = 1.0f });
        var retried = retryAll.Recognize("assets/hu_dense.png");
        Assert.Contains(hu, retried.Text);
        Assert.Contains(en, retried.Text);
    }

    [Fact]
    public void ProducesWordBoxesInsideLineBoxes()
    {
        var page = _engine.Recognize("assets/hu_test.png");
        var line = page.Lines[1];

        Assert.Equal(line.Text.Split(' ').Length, line.Words.Count);
        foreach (var w in line.Words)
        {
            Assert.True(w.Box.Left >= line.Box.Left - 1 && w.Box.Right <= line.Box.Right + 1);
        }
        // a szavak balról jobbra követik egymást
        for (int i = 1; i < line.Words.Count; i++)
            Assert.True(line.Words[i].Box.Left > line.Words[i - 1].Box.Left);
    }
}
