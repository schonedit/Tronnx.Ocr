# Letölti a PP-OCRv5 ONNX modelleket a Tronnx.Ocr.Models.Latin projekt models/ mappájába,
# és SHA-256 ellenőrzőösszeggel ellenőrzi őket. Futtatás a repó gyökeréből:
#   .\tools\download-models.ps1   (Windows PowerShell 5.1 vagy pwsh 7)
# Forrás: a Tronnx saját "models-v1" release-e; ha nem elérhető, a GreatV/oar-ocr v0.3.0 (tartalék).
# A TRONNX_MODELS_URL környezeti változó felülírja mindkettőt.
$ErrorActionPreference = 'Stop'

$BaseUrls = if ($env:TRONNX_MODELS_URL) { @($env:TRONNX_MODELS_URL) } else {
    @('https://github.com/schonedit/Tronnx.Ocr/releases/download/models-v1',
      'https://github.com/GreatV/oar-ocr/releases/download/v0.3.0')
}
$Dest = Join-Path $PSScriptRoot '..\src\Tronnx.Ocr.Models.Latin\models'
New-Item -ItemType Directory -Force -Path $Dest | Out-Null

$Files = @{
    'pp-ocrv5_mobile_det.onnx'       = '1eb7b4f7ab657ebd1c66d5f79bca7497f29768a2e3c15e52daecbba1a8e4a039'
    'latin_pp-ocrv5_mobile_rec.onnx' = 'e3a6bfeea1c8a01d6fccfd480a0bd363fd907f8c65931e228bb2736f5c3e142f'
    'ppocrv5_latin_dict.txt'         = 'ccbcc45730b3fbbd9050c5bc74db6a99067141ef1035e3d14889a84a6b9b1aff'
}

foreach ($name in $Files.Keys) {
    $target = Join-Path $Dest $name
    if (-not (Test-Path $target)) {
        foreach ($base in $BaseUrls) {
            Write-Host "Downloading $name from $base ..."
            try { Invoke-WebRequest -Uri "$base/$name" -OutFile $target; break }
            catch { if (Test-Path $target) { Remove-Item $target } }
        }
        if (-not (Test-Path $target)) { throw "Could not download $name" }
    }
    $actual = (Get-FileHash -Algorithm SHA256 $target).Hash.ToLowerInvariant()
    if ($actual -ne $Files[$name]) {
        Remove-Item $target
        throw "Checksum mismatch for $name (got $actual)"
    }
    Write-Host "OK  $name"
}
