$ErrorActionPreference = 'Stop'
# Run in the unpacked extension folder. This script installs only the public Mozilla library.
Set-Location -LiteralPath $PSScriptRoot
Write-Host 'PDF text automation: use only if your hospital permits automated local access and text extraction.'
$approved = Read-Host 'Type YES to confirm approval for this environment (otherwise cancel)'
if ($approved -cne 'YES') { Write-Host 'Cancelled.'; exit 1 }
$version = '6.5.438'
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ('clinical-pdfjs-' + [guid]::NewGuid().ToString())
try {
    New-Item -ItemType Directory -Path $tmp | Out-Null
    $archive = Join-Path $tmp 'pdfjs.tgz'
    Invoke-WebRequest -UseBasicParsing -Uri "https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-$version.tgz" -OutFile $archive
    & tar.exe -xzf $archive -C $tmp
    if ($LASTEXITCODE -ne 0) { throw 'Unable to extract public PDF.js package.' }
    $pkg = Join-Path $tmp 'package'
    $json = Get-Content (Join-Path $pkg 'package.json') -Raw | ConvertFrom-Json
    if ($json.name -ne 'pdfjs-dist' -or $json.version -ne $version) { throw 'Package name/version mismatch.' }
    $dst = Join-Path $PSScriptRoot 'vendor\pdfjs'
    New-Item -ItemType Directory -Path (Join-Path $dst 'build') -Force | Out-Null
    foreach ($name in @('pdf.mjs','pdf.worker.mjs')) { Copy-Item (Join-Path $pkg "build\$name") (Join-Path $dst 'build') -Force }
    foreach ($name in @('cmaps','standard_fonts','LICENSE','wasm')) { $src = Join-Path $pkg $name; if (Test-Path $src) { Copy-Item $src $dst -Recurse -Force } }
    Write-Host 'PDF.js installed. Reload Clinical AI Connector in edge://extensions/.'
} finally { if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force } }
