# 노트북에서 로봇차 자율주행 켜기: 최신 파일을 로봇차로 복사하고, 주행 프로그램을 켜고, 주행 판넬 창을 엽니다.
#
#   powershell -ExecutionPolicy Bypass -File drive.ps1 -Dry      # 연습 모드 (바퀴 안 움직임)
#   powershell -ExecutionPolicy Bypass -File drive.ps1           # 실제 주행
#   powershell -ExecutionPolicy Bypass -File drive.ps1 -StartY2 0.72   # 버스 칸에 더 가까이 가서 넘어가기
#
# 준비: 로봇차 카메라 켜기 + 모터 보드 켜기 (ssh pi@<IP> "bash ~/robotcar_autostart.sh start")
# 출발: 판넬의 ▶ 출발 (또는 이 창에서 Enter) / 멈춤: 판넬의 ■ 멈춤 / 끝내기: 이 창에서 Ctrl+C

param(
    [string]$PiIp = "192.168.0.35",
    [switch]$Dry,
    [double]$Vx = 0.12,
    [double]$ChangeS = 4.0,          # S자 차선 변경 시간(초)
    [double]$StartY2 = 0.68,         # 버스 칸 상자 아래쪽 끝이 이 높이보다 내려오면 차선 변경 시작 (크게 = 더 가까이)
    [int]$Port = 8093
)

$here = Split-Path -Parent $MyInvocation.MyCommand.Path

# 1) 판넬 비밀 열쇠를 안전한 난수로 새로 만들기 (매번 다름)
$bytes = New-Object byte[] 12
[System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$key = ($bytes | ForEach-Object { $_.ToString("x2") }) -join ""
$url = "http://${PiIp}:${Port}/?k=$key"

# 2) 최신 파일을 로봇차로 복사
Write-Host "주행 파일을 로봇차로 복사합니다..." -ForegroundColor Cyan
ssh "pi@$PiIp" "mkdir -p ~/docker/shared/autodrive/models"
scp "$here\drive_bus.py" "$here\drive_logic.py" "$here\lane_vision.py" "pi@${PiIp}:~/docker/shared/autodrive/"
scp "$here\models\bus_320.onnx" "pi@${PiIp}:~/docker/shared/autodrive/models/"
if ($LASTEXITCODE -ne 0) { Write-Host "복사 실패: 로봇차 주소와 Wi-Fi를 확인하세요." -ForegroundColor Red; exit 1 }

# 3) 뒤에서 기다리다가, 판넬이 켜지면 브라우저 창을 자동으로 열기
$opener = Start-Job -ArgumentList $url -ScriptBlock {
    param($u)
    for ($i = 0; $i -lt 120; $i++) {
        try {
            Invoke-WebRequest -Uri ($u -replace "/\?", "/state?") -UseBasicParsing -TimeoutSec 1 | Out-Null
            $chrome = @("$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
                        "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
                        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe") |
                      Where-Object { Test-Path $_ } | Select-Object -First 1
            if ($chrome) { Start-Process $chrome "--app=$u" } else { Start-Process "msedge.exe" "--app=$u" }
            return
        } catch { Start-Sleep -Seconds 1 }
    }
}

# 4) 주행 프로그램 켜기
$opts = "--vx $Vx --change-s $ChangeS --start-y2 $StartY2 --port $Port --key $key"
if ($Dry) { $opts += " --dry" }
Write-Host "주행 프로그램을 켭니다. 판넬 창이 곧 열려요. 끝내기 = Ctrl+C" -ForegroundColor Cyan
ssh -t "pi@$PiIp" "docker exec -it -u ubuntu -w /shared/autodrive -e HOME=/home/ubuntu -e ROS_DOMAIN_ID=3 IntelPi zsh -ic 'python3 /shared/autodrive/drive_bus.py $opts'"

# 5) 정리
Stop-Job $opener -ErrorAction SilentlyContinue
Remove-Job $opener -Force -ErrorAction SilentlyContinue
Write-Host "확인용 그림 가져오기: scp -r pi@${PiIp}:~/docker/shared/drive_debug .\drive_debug" -ForegroundColor Green
