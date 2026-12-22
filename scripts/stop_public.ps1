# Dừng server + tunnel do scripts\start_public.ps1 bật (PID ở .runtime\public\state.json).
param([switch]$Quiet)
Set-Location (Split-Path $PSScriptRoot -Parent)

$state = ".runtime\public\state.json"
if (-not (Test-Path $state)) {
    if (-not $Quiet) { Write-Host "Không có phiên nào đang chạy" }
    return
}
$s = Get-Content $state -Raw | ConvertFrom-Json
foreach ($procId in @($s.server, $s.tunnel)) {
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    # Khởi động lại máy thì PID có thể đã thuộc tiến trình khác: chỉ dừng đúng python / cloudflared.
    # /T: python.exe của venv chỉ là launcher, server thật là tiến trình con
    if ($p -and $p.ProcessName -in @("python", "cloudflared")) { taskkill /PID $procId /T /F | Out-Null }
}
Remove-Item $state
if (-not $Quiet) { Write-Host "Đã dừng server và tunnel" }
