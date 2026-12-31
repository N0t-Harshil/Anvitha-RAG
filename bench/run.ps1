# Runs the Rust benchmark several times and adds the program's memory use to each result.
# Usage (from the project folder, after `cargo build --release`):  powershell -File bench\run.ps1
# Needs Ollama running. Compare with bench\results\python-*.json.
param([int]$Runs = 3)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:ANVITHA_PDFIUM = "$root\vendor\pdfium"

for ($i = 1; $i -le $Runs; $i++) {
    $data = Join-Path ([IO.Path]::GetTempPath()) "anvitha-bench-$([guid]::NewGuid())"
    $out = "bench\results\rust-$i.json"
    $p = Start-Process -FilePath "target\release\anvitha-cli.exe" -ArgumentList "bench", "`"$data`"", $out -PassThru -NoNewWindow -RedirectStandardOutput "$env:TEMP\anvitha-bench.log"
    $null = $p.Handle
    Start-Sleep -Milliseconds 700
    $p.Refresh()
    $idle = $p.WorkingSet64
    $peak = 0
    $ollama = @{}
    while (-not $p.HasExited) {
        $p.Refresh()
        if ($p.WorkingSet64 -gt $peak) { $peak = $p.WorkingSet64 }
        if ($ollama.Count -lt 2) {
            try { (Invoke-RestMethod http://localhost:11434/api/ps).models | ForEach-Object { $ollama[$_.name] = [math]::Round($_.size / 1MB) } } catch {}
        }
        Start-Sleep -Milliseconds 300
    }
    if ($p.ExitCode -ne 0) { throw "run $i failed with exit code $($p.ExitCode)" }
    $result = Get-Content $out -Raw -Encoding utf8 | ConvertFrom-Json
    $result | Add-Member idle_mb ([math]::Round($idle / 1MB, 1)) -Force
    $result | Add-Member peak_mb ([math]::Round($peak / 1MB, 1)) -Force
    $result | Add-Member ollama_mb $ollama -Force
    [IO.File]::WriteAllText("$root\$out", ($result | ConvertTo-Json -Depth 8))
    Remove-Item $data -Recurse -Force
    "run $i ok"
}
