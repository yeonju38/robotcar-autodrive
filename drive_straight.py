"""직진 시험: 카메라 없이 정해진 속도로 정해진 시간만큼 똑바로 앞으로 가기
(버스 모형을 얹었을 때 잘 굴러가는지 확인용. 로봇차 도커 상자 안에서 실행)

준비 (다른 창에서 먼저 켜 두기)
  모터 보드: bash ~/robotcar_autostart.sh start   (파이에서)
  ※ 카메라는 안 켜도 됨

파이로 복사 (노트북 PowerShell, autodrive 폴더에서)
    scp drive_straight.py pi@chocopi.local:~/docker/shared/autodrive/
    ※ 파이의 ~/docker/shared 는 도커 상자 안의 /shared 와 같은 폴더

도커 상자 안으로 들어가기 (파이에서)
    docker exec -it -u ubuntu -w /shared/autodrive -e HOME=/home/ubuntu -e ROS_DOMAIN_ID=3 IntelPi zsh

실행 (도커 상자 안에서)
    python3 /shared/autodrive/drive_straight.py                  # 0.12m/s로 3초 직진
    python3 /shared/autodrive/drive_straight.py --vx 0.08 --time 5
    python3 /shared/autodrive/drive_straight.py --wz 0.05        # 오른쪽으로 쏠리면 +, 왼쪽으로 쏠리면 - 로 보정

Enter = 출발, Ctrl+C = 즉시 멈추고 끝
"""

import argparse
import time

import rclpy
from geometry_msgs.msg import Twist

SEND_HZ = 10  # 1초에 10번 속도 명령을 보냄 (끊기면 로봇차가 멈출 수 있어서 계속 보냄)


def make_twist(vx, wz):
    """앞 속도(vx)와 회전 속도(wz)로 속도 명령 만들기"""
    t = Twist()
    t.linear.x = float(vx)
    t.angular.z = float(wz)
    return t


def main():
    p = argparse.ArgumentParser(description="직진 시험 (카메라 없음)")
    p.add_argument("--vx", type=float, default=0.12, help="앞 속도 m/s (로봇차가 최대 0.2로 제한)")
    p.add_argument("--time", type=float, default=3.0, help="몇 초 동안 갈지")
    p.add_argument("--wz", type=float, default=0.0, help="쏠림 보정용 회전 속도 (+는 왼쪽으로 돎)")
    args = p.parse_args()

    # 안전: 너무 빠르거나 너무 오래 가지 않게 막기
    vx = min(max(args.vx, -0.2), 0.2)
    run_s = min(max(args.time, 0.0), 30.0)

    # Ctrl+C를 ROS가 먼저 받으면 마지막 '멈춤' 명령을 못 보내서, 우리가 직접 받음 (drive_bus.py와 같은 방식)
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init()
    node = rclpy.create_node("straight_test")
    pub = node.create_publisher(Twist, "/cmd_vel", 1)

    def stop():
        """멈춤 명령을 여러 번 보내서 확실히 서게 하기"""
        for _ in range(10):
            pub.publish(make_twist(0, 0))
            time.sleep(0.03)

    print(f"\n=== 직진 시험: 속도 {vx} m/s, {run_s}초, 회전 보정 {args.wz} ===")
    print(f"예상 이동 거리: 약 {vx * run_s:.2f} m (앞에 충분한 공간을 비워 두세요)")
    try:
        input("Enter = 출발 / Ctrl+C = 취소 ")
        print("출발!", flush=True)
        start = time.monotonic()
        while time.monotonic() - start < run_s:
            pub.publish(make_twist(vx, args.wz))
            time.sleep(1.0 / SEND_HZ)
        print("시간 끝 → 멈춤", flush=True)
    except (KeyboardInterrupt, EOFError):
        print("\n중간에 멈춤", flush=True)
    finally:
        stop()  # 어떤 경우에도 ROS 연결을 닫기 전에 멈춤 명령부터
        print("멈춤 명령 보냄", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
