# 노트북에서 직진 시험 켜기: drive_straight.py를 로봇차로 복사하고, 도커 상자 안에서 바로 실행합니다.
# (카메라 없이 정해진 속도·시간만큼 직진. 버스 모형을 얹고 잘 굴러가는지 확인용)
#
#   powershell -ExecutionPolicy Bypass -File straight.ps1                     # 0.12m/s로 3초 직진
#   powershell -ExecutionPolicy Bypass -File straight.ps1 -Vx 0.05            # 천천히
#   powershell -ExecutionPolicy Bypass -File straight.ps1 -Vx 0.08 -Time 5
#   powershell -ExecutionPolicy Bypass -File straight.ps1 -Wz 0.05            # 오른쪽으로 쏠리면 +, 왼쪽이면 -
#
# 준비: 모터 보드 켜기 (ssh pi@<IP> "bash ~/robotcar_autostart.sh start"). 카메라는 안 켜도 됨
# 출발: 이 창에서 Enter / 중간에 멈추기: 이 창에서 Ctrl+C

param(
    [string]$PiIp = "192.168.0.35",
    [double]$Vx = 0.12,     # 앞 속도 m/s (최대 0.2)
    [double]$Time = 3.0,    # 몇 초 동안 갈지 (최대 30)
    [double]$Wz = 0.0       # 쏠림 보정용 회전 속도 (+는 왼쪽으로 돎)
)

$here = Split-Path -Parent $MyInvocation.MyCommand.Path

# 1) 최신 파일을 로봇차로 복사 (파이의 ~/docker/shared = 도커 상자 안의 /shared)
Write-Host "직진 시험 파일을 로봇차로 복사합니다..." -ForegroundColor Cyan
ssh "pi@$PiIp" "mkdir -p ~/docker/shared/autodrive"
scp "$here\drive_straight.py" "pi@${PiIp}:~/docker/shared/autodrive/"
if ($LASTEXITCODE -ne 0) { Write-Host "복사 실패: 로봇차 주소와 Wi-Fi를 확인하세요." -ForegroundColor Red; exit 1 }

# 2) 도커 상자 안에서 직진 시험 실행 (drive.ps1과 같은 설정)
$opts = "--vx $Vx --time $Time --wz $Wz"
Write-Host "직진 시험을 켭니다. Enter = 출발 / Ctrl+C = 멈춤" -ForegroundColor Cyan
ssh -t "pi@$PiIp" "docker exec -it -u ubuntu -w /shared/autodrive -e HOME=/home/ubuntu -e ROS_DOMAIN_ID=3 IntelPi zsh -ic 'python3 /shared/autodrive/drive_straight.py $opts'"

Write-Host "직진 시험 끝" -ForegroundColor Green
