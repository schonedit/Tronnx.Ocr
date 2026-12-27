# Letölti a PP-OCR ONNX modelleket (v5 mobile detektor, v6 small felismerő) a Tronnx.Ocr.Models.Latin projekt models/ mappájába,
# és SHA-256 ellenőrzőösszeggel ellenőrzi őket. Futtatás a repó gyökeréből:
#   .\tools\download-models.ps1   (Windows PowerShell 5.1 vagy pwsh 7)
# Forrás: a Tronnx saját "models-v2" release-e. A TRONNX_MODELS_URL környezeti változó felülírja.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Windows PowerShell 5.1-ben a folyamatjelző sokszorosára lassítja a letöltést

$BaseUrls = if ($env:TRONNX_MODELS_URL) { @($env:TRONNX_MODELS_URL) } else {
    @('https://github.com/schonedit/Tronnx.Ocr/releases/download/models-v2')
}
$Dest = Join-Path $PSScriptRoot '..\src\Tronnx.Ocr.Models.Latin\models'
New-Item -ItemType Directory -Force -Path $Dest | Out-Null

$Files = @{
    'pp-ocrv5_mobile_det.onnx' = '1eb7b4f7ab657ebd1c66d5f79bca7497f29768a2e3c15e52daecbba1a8e4a039'
    'pp-ocrv6_small_rec.onnx'  = '5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634'
    'ppocrv6_dict.txt'         = 'b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d'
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
