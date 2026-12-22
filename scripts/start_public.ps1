# Chạy server AutoLabel 3D trên máy này (dùng GPU của máy) và mở link công khai qua Cloudflare Quick Tunnel (miễn phí).
# Chạy từ thư mục gốc của repo:  powershell -ExecutionPolicy Bypass -File scripts\start_public.ps1
# Dừng:                          powershell -ExecutionPolicy Bypass -File scripts\stop_public.ps1
#
# AUTH_REQUIRED=1, AUTH_OPEN_SIGNUP=1 (ai cũng tự tạo được tài khoản; thêm -InviteOnly để chỉ vào bằng link mời) và
# PUBLIC_URL=<link tunnel> chỉ áp cho lần chạy này (không sửa .env). Log, PID ở .runtime\public\.
# Link *.trycloudflare.com đổi mỗi lần chạy lại; mỗi request tải lên tối đa 100 MB (giới hạn của Cloudflare).
param([int]$Port = 8000, [switch]$InviteOnly)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$run = ".runtime\public"
New-Item -ItemType Directory -Force $run | Out-Null
& "$PSScriptRoot\stop_public.ps1" -Quiet  # dừng lần chạy trước (nếu còn)

$cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cf) { $cf = "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe" }  # winget vừa cài, PATH chưa cập nhật
if (-not (Test-Path $cf)) { throw "Không thấy cloudflared. Cài: winget install Cloudflare.cloudflared" }
$py = (Resolve-Path ".venv\Scripts\python.exe").Path
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Cổng $Port đang bị chiếm" }

# 1. Tunnel trước để biết link, rồi mới bật server với PUBLIC_URL đúng (gốc của link mời gửi cho người khác)
$tlog = "$run\tunnel.log"
$tunnel = Start-Process $cf -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port" `
    -RedirectStandardError $tlog -RedirectStandardOutput "$run\tunnel.out.log" -WindowStyle Hidden -PassThru
$url = $null
for ($i = 0; $i -lt 60 -and -not $url -and -not $tunnel.HasExited; $i++) {
    Start-Sleep 1
    $m = Select-String -Path $tlog -Pattern "https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue
    if ($m) { $url = $m[0].Matches[0].Value }
}
if (-not $url) {
    Stop-Process -Id $tunnel.Id -Force -ErrorAction SilentlyContinue
    throw "Không lấy được link tunnel, xem $tlog"
}

# 2. Server: bắt đăng nhập; biến môi trường ghi đè .env (pydantic-settings), chỉ cho tiến trình con này
$env:AUTH_REQUIRED = "1"
$env:AUTH_OPEN_SIGNUP = if ($InviteOnly) { "0" } else { "1" }
$env:PUBLIC_URL = $url
$env:PYTHONIOENCODING = "utf-8"  # log tiếng Việt ra file không lỗi encoding
$slog = "$run\server.log"
$server = Start-Process $py -ArgumentList "-m", "uvicorn", "src.main:app", "--host", "127.0.0.1", "--port", "$Port" `
    -RedirectStandardError $slog -RedirectStandardOutput "$run\server.out.log" -WindowStyle Hidden -PassThru
@{ tunnel = $tunnel.Id; server = $server.Id; url = $url; port = $Port; started = (Get-Date).ToString("s") } |
    ConvertTo-Json | Set-Content "$run\state.json" -Encoding utf8

$ok = $false
for ($i = 0; $i -lt 120 -and -not $ok -and -not $server.HasExited; $i++) {
    Start-Sleep 1
    try { $ok = (Invoke-WebRequest "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch {}
}
if (-not $ok) {
    & "$PSScriptRoot\stop_public.ps1" -Quiet
    throw "Server không lên, xem $slog"
}

# 3. Chờ DNS của link mới (thường vài giây đến nửa phút)
$public = $false
for ($i = 0; $i -lt 30 -and -not $public; $i++) {
    try { $public = (Invoke-WebRequest "$url/health" -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } catch { Start-Sleep 2 }
}

Write-Host ""
Write-Host "Link công khai: $url" -ForegroundColor Green
if (-not $public) { Write-Host "(link chưa truy cập được từ máy này, thường do DNS chưa kịp cập nhật: đợi 1-2 phút)" -ForegroundColor Yellow }
Write-Host "Bắt đăng nhập (AUTH_REQUIRED=1). Log: $run\server.log, $run\tunnel.log"
Write-Host "Dừng: powershell -ExecutionPolicy Bypass -File scripts\stop_public.ps1"
