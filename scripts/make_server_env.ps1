# Builds a filled-in server .env from .env.server.example, for handing to the person who runs the server.
# GROQ_API_KEY comes from your Windows user variables; POSTGRES_PASSWORD is a new random value.
# Nothing secret is printed. The file is written outside OneDrive (Downloads) with Linux line endings.
# Run from cmd:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\make_server_env.ps1

$template = Join-Path $PSScriptRoot "..\.env.server.example"
$out = Join-Path $env:USERPROFILE "Downloads\env-for-lead.txt"

function New-Secret {
    $b = New-Object byte[] 24
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
    ($b | ForEach-Object { $_.ToString('x2') }) -join ''
}

$groq = [Environment]::GetEnvironmentVariable('GROQ_API_KEY', 'User')
if (-not $groq) { $groq = $env:GROQ_API_KEY }
if (-not $groq) { Write-Host "GROQ_API_KEY is not set in your Windows user variables. Nothing written."; exit 1 }

$t = Get-Content -Raw $template
$t = $t -replace '(?m)^GROQ_API_KEY=\r?$', ('GROQ_API_KEY=' + $groq)
$t = $t -replace '(?m)^POSTGRES_PASSWORD=\r?$', ('POSTGRES_PASSWORD=' + (New-Secret))

[IO.File]::WriteAllText($out, ($t -replace "`r`n", "`n"), (New-Object Text.UTF8Encoding($false)))
Write-Host "Written: $out"
Write-Host "Send it privately, then delete it. The lead saves it on the server as .env (chmod 600)."
