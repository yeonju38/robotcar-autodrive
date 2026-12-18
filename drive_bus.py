"""로봇차 자율주행: 1차선 주행 → 버스 칸 발견 → 2차선 이동 → 주차 (로봇차 도커 상자 안에서 실행)

준비 (다른 창에서 먼저 켜 두기)
  1) 카메라:   ros2 launch peripherals depth_camera.launch.py
  2) 모터 보드: bash ~/robotcar_autostart.sh start   (파이에서)

실행 (보통은 노트북의 drive.ps1 이 대신 해 줌)
    python3 /shared/autodrive/drive_bus.py --dry --key <열쇠>   # 연습 모드: 계산만 하고 바퀴는 안 움직임
    python3 /shared/autodrive/drive_bus.py --key <열쇠>         # 실제 주행

주행 판넬: http://<로봇차 IP>:8093/?k=<열쇠>  (실시간 화면, 상태, 출발·멈춤·처음부터 버튼)
  - 🔋 로봇차 배터리: 두 모드 모두 표시 (이름에 battery가 들어간 토픽 자동 찾기, 화면 표시만)
  - 📸 학습 모드: 도로 촬영 판넬(road_panel.py) 기능을 합침. 깨끗한 영상 + 차선 도움선(화면에만),
    화면 품질(밝기·선명도·초당 장수·해상도), 한 장/자동 촬영
터미널에서 Enter = 출발, Ctrl+C = 프로그램 끝(멈춤)

안전
  - 출발 버튼(또는 Enter)을 눌러야 출발, 멈춤 버튼·Ctrl+C로 즉시 멈춤
  - 카메라 영상이 0.5초 끊기면 멈춤, 차선을 1초 못 찾으면 멈춤
  - 속도 명령은 /cmd_vel 로 보냄: 로봇차가 최대 0.2m/s로 한 번 더 제한
  - 달리는 중에 리모컨 스틱을 움직이면 사람 명령도 들어감 (급할 때 끼어들기)
"""

import argparse
import importlib
import json
import math
import os
import secrets
import socket
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).parent))
from drive_logic import DRIVE, DriveBrain  # noqa: E402
from lane_vision import BusDetector, draw, find_lane  # noqa: E402

HERE = Path(__file__).parent
FRAME_STALE_S = 0.5  # 카메라 영상이 이만큼 안 오면 멈춤
# 전기 아끼기 (12/3): 달리지 않을 때는 차선 찾기·버스 칸 모델 계산을 쉼
#   - 학습 모드: 아예 계산 안 함 (판넬에 차선 표시도 안 하니까)
#   - 출발 전(주행 모드): 판넬에서 차를 놓는 위치를 봐야 해서 1초에 10번 → 2번만 계산
IDLE_EVERY = 5
ODOM_TOPIC = "/odom"  # 로봇차 위치·방향 (바퀴 + 회전 센서, 1초에 약 80번). 차선 변경 거리 재기에 씀
ODOM_STALE_S = 0.3  # 이만큼 안 오면 '모름' → 차선 변경을 예전 방식(시간)으로

# 앞 카메라를 USB 선 길이 때문에 뒤집어 달았음 (12/3) → 받자마자 180° 돌려 똑바로 만듦.
# 180°는 크기·화각이 그대로라 차선 찾기·버스 칸 모델·판넬·학습 사진 모두 원래 기준 그대로 씀.
# 카메라를 다시 똑바로 달면 --no-flip 으로 켜세요.
FLIP_180 = True


def to_bgr(msg):
    """ROS 영상 메시지 → OpenCV 사진 (capture_ros.py 와 같은 방식). FLIP_180이면 180° 돌림"""
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    img = raw.reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else img.copy()
    if FLIP_180:
        img = cv2.rotate(img, cv2.ROTATE_180)  # 위아래 + 좌우를 같이 뒤집음 (= 카메라를 거꾸로 단 것을 되돌림)
    return img


# ---------- 학습 모드: 학습용 사진 찍기 (도로 촬영 판넬과 같은 기준) ----------
BRIGHT_MIN, BRIGHT_MAX = 60, 200  # 화면 평균 밝기(0~255)가 이 범위 밖이면 너무 어둡거나 밝음
SHARP_MIN = 80.0  # 선명도(흔들림·초점)가 이보다 낮으면 흐림
FPS_MIN = 10.0  # 초당 장수가 이보다 적으면 '영상이 느림'

# ---------- 로봇차 배터리 (도로 촬영 판넬에서 옮김. 잠정값: 2셀 리튬 7.4V 기준, 실제로 재 보고 조정) ----------
BATTERY_FULL_V = 8.4  # 가득 찼을 때 전압 → 100%
BATTERY_EMPTY_V = 6.8  # 이 아래면 0%로 봄
BATTERY_LOW_PCT = 20.0  # 이보다 낮으면 '배터리 부족' 경고 (갑자기 꺼지거나 재부팅될 수 있음)
BATTERY_STALE_S = 10.0  # 배터리 값이 이만큼 안 오면 '정보 없음'


def battery_reading(msg):
    """배터리 메시지에서 (전압 V, 잔량 %)를 꺼낸다. 모르는 값은 None

    로봇차마다 메시지 모양이 달라서 흔한 모양을 모두 받아 줍니다.
    - sensor_msgs/BatteryState: voltage(V), percentage(0~1, 모르면 NaN)
    - std_msgs/UInt16·Float32 등: data (숫자가 100보다 크면 mV로 보고 V로 바꿈)
    """
    volt = pct = None
    if hasattr(msg, "voltage"):
        volt = float(msg.voltage)
    if hasattr(msg, "percentage"):
        p = float(msg.percentage)
        if not math.isnan(p) and p >= 0:
            pct = p * 100 if p <= 1 else p
    if volt is None and hasattr(msg, "data"):
        volt = float(msg.data)
    if volt is not None and volt > 100:
        volt = volt / 1000  # mV → V
    if pct is None and volt:
        pct = (volt - BATTERY_EMPTY_V) / (BATTERY_FULL_V - BATTERY_EMPTY_V) * 100
        pct = min(max(pct, 0.0), 100.0)  # 전압으로 계산한 대략값
    return volt, pct


class BatteryWatcher:
    """로봇차 배터리 토픽을 찾아서 듣는다 (화면 표시만, 주행 판단에는 안 씀)

    topic을 비워 두면 이름에 'battery'가 들어간 토픽을 자동으로 찾습니다.
    메시지 종류(타입)도 ROS에게 물어서 알아냅니다. 못 찾아도 판넬의 다른 기능은 그대로 동작해요.
    """

    def __init__(self, node, topic=""):
        self.node = node
        self.want = topic
        self.topic = ""  # 실제로 듣고 있는 토픽
        self.volt = None
        self.pct = None
        self.at = None  # 마지막으로 받은 시각
        self.lock = threading.Lock()
        threading.Thread(target=self._find_loop, daemon=True).start()

    def _find_loop(self):
        """토픽을 찾을 때까지 2초마다 다시 찾아봄 (로봇차 프로그램이 늦게 켜질 수 있어서)"""
        while not self.topic:
            try:
                for name, types in self.node.get_topic_names_and_types():
                    match = (name == self.want) if self.want else ("battery" in name.lower())
                    if match and types:
                        self._subscribe(name, types[0])
                        break
            except Exception as e:  # 찾다가 생긴 문제로 판넬·주행이 멈추면 안 됨
                print(f"배터리 토픽 찾기 실패: {e}", flush=True)
            time.sleep(2)

    def _subscribe(self, name, type_name):
        pkg, _, cls = type_name.split("/")  # 예: "std_msgs/msg/UInt16"
        msg_type = getattr(importlib.import_module(f"{pkg}.msg"), cls)
        self.node.create_subscription(msg_type, name, self.on_msg, 10)
        self.topic = name
        print(f"배터리 토픽 듣는 중: {name} ({type_name})", flush=True)

    def on_msg(self, msg):
        volt, pct = battery_reading(msg)
        with self.lock:
            self.volt, self.pct, self.at = volt, pct, time.monotonic()

    def snapshot(self):
        with self.lock:
            fresh = self.at is not None and time.monotonic() - self.at <= BATTERY_STALE_S
            return {
                "topic": self.topic,
                "volt": self.volt if fresh else None,
                "pct": self.pct if fresh else None,
            }


def measure(img):
    """사진 한 장의 밝기와 선명도 (작게 줄여서 빠르게)"""
    small = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()), float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_problems(brightness, sharpness, fps=None):
    """밝기·선명도(·초당 장수)를 보고 문제점 목록. 비어 있으면 촬영하기 좋은 상태"""
    out = []
    if brightness < BRIGHT_MIN:
        out.append("너무 어두움")
    elif brightness > BRIGHT_MAX:
        out.append("너무 밝음")
    if sharpness < SHARP_MIN:
        out.append("흐림")
    if fps is not None and fps < FPS_MIN:
        out.append("영상이 느림")
    return out


class Capture:
    """학습용 사진 저장 (원본 화질). 한 장 / 자동(간격·장수) / 흐린 사진 건너뛰기"""

    def __init__(self, node, out_dir):
        self.node = node
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.saved = self.skipped = 0
        self.message = ""
        self.auto = None  # 자동 촬영 설정 (꺼져 있으면 None)

    def shoot(self, skip_bad):
        with self.node.lock:
            msg = self.node.latest
        if msg is None:
            return False, "아직 영상이 없어요"
        img = to_bgr(msg)
        if skip_bad:
            bad = quality_problems(*measure(img))
            if bad:
                self.skipped += 1
                return False, "건너뜀: " + ", ".join(bad)
        name = "road_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
        cv2.imwrite(str(self.out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.saved += 1
        return True, f"저장: {name}"

    def start_auto(self, interval, count, skip_bad):
        if self.auto:
            return "이미 자동 촬영 중이에요"
        job = {"interval": interval, "count": count, "done": 0, "skip": skip_bad}
        self.auto = job
        threading.Thread(target=self._auto_loop, args=(job,), daemon=True).start()
        return f"자동 촬영 시작: {interval}초마다 {count}장"

    def stop_auto(self):
        self.auto = None
        return "자동 촬영 멈춤"

    def _auto_loop(self, job):
        """job 하나만 맡아서 찍음. 멈춤을 누르거나 새 촬영이 시작되면(self.auto가 바뀜) 끝냄"""
        last_msg = None
        while self.auto is job and job["done"] < job["count"]:
            with self.node.lock:
                msg = self.node.latest
            if msg is not None and msg is not last_msg:  # 같은 장면을 두 번 저장하지 않음
                ok, self.message = self.shoot(job["skip"])
                last_msg = msg
                job["done"] += ok
            time.sleep(job["interval"])
        if self.auto is job:
            self.message = f"자동 촬영 끝: {job['done']}장"
            self.auto = None


class Driver(Node):
    def __init__(self, args):
        super().__init__("bus_driver")
        self.args = args
        self.lock = threading.Lock()
        self.latest, self.latest_at = None, None
        self.mode = "drive"  # "drive" = 주행 모드, "learn" = 학습 모드(사진 찍기, 자율주행 안 함)
        self.capture = Capture(self, args.out)
        self.arrivals = []  # 최근 영상이 들어온 시각들 (초당 장수 계산)
        self.quality = (0.0, 0.0)  # 최근 밝기, 선명도
        self.create_subscription(Image, args.topic, self.on_image, qos_profile_sensor_data)
        self.battery = BatteryWatcher(self, args.battery_topic)  # 로봇차 배터리 (화면 표시만)
        self.odom, self.odom_at = None, None  # 최근 (x, y, yaw)와 받은 시각
        self.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, 10)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 1)
        self.det = BusDetector(HERE / "models" / "bus_320.onnx")
        self.brain = DriveBrain()
        self.started = False
        self.last_state = None
        self.view_jpg = None  # 판넬에 보낼 최신 그림 (차선·상자 그린 것)
        self.view_no = 0
        self.info = {}  # 판넬에 보낼 최신 상태
        self.frame_no = 0
        self.loop_times = []
        self.seen = None  # 마지막으로 계산한 (차선, 버스 확신도, 버스 상자): 계산을 쉴 때 이것을 그대로 보여 줌
        self.idle_no = 0  # 달리지 않을 때 반복 횟수 (IDLE_EVERY번에 1번만 계산)
        self.debug_dir = None
        if args.save:
            self.debug_dir = Path(args.save) / datetime.now().strftime("%m%d_%H%M%S")
            self.debug_dir.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._sync_loop, daemon=True).start()  # 확인용 그림·학습 사진 모두
        self.timer = self.create_timer(0.1, self.loop)  # 1초에 10번 판단

    def _sync_loop(self):
        """2초마다 저장 장치에 확실히 쓰기 (차를 갑자기 꺼도 빈 그림 파일이 덜 생기게)"""
        sync = getattr(os, "sync", None)  # 리눅스(로봇차)에만 있음. 노트북 시험에서는 건너뜀
        while sync:
            time.sleep(2)
            sync()

    def on_image(self, msg):
        now = time.monotonic()
        with self.lock:
            self.latest, self.latest_at = msg, now
            self.arrivals = [t for t in self.arrivals if now - t < 2.0] + [now]

    def on_odom(self, msg):
        """위치(m)와 방향(라디안)만 꺼내 둠. 방향은 쿼터니언(회전 표현)에서 바닥 기준 각도로 바꿈"""
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with self.lock:
            first = self.odom is None
            self.odom, self.odom_at = (p.x, p.y, yaw), time.monotonic()
        if first:
            print(f"위치 센서({ODOM_TOPIC}) 받는 중 → 차선 변경은 거리로 잼", flush=True)

    def fresh_odom(self, now):
        """최근 odom 값. 오래됐거나 없으면 None"""
        with self.lock:
            if self.odom is None or now - self.odom_at > ODOM_STALE_S:
                return None
            return self.odom

    def fps(self):
        with self.lock:
            a = list(self.arrivals)
        return (len(a) - 1) / (a[-1] - a[0]) if len(a) >= 2 and a[-1] > a[0] else 0.0

    def set_mode(self, mode):
        """주행 모드 ↔ 학습 모드. 학습 모드로 바꿀 때는 먼저 차를 멈춤"""
        if mode not in ("drive", "learn"):
            return
        if mode == "learn":
            with self.lock:
                was_driving = self.started
                self.started = False
                self.brain = DriveBrain()
            if was_driving:
                self.stop()
            self.log_state("LEARN", "학습 모드: 자율주행 꺼짐, 리모컨으로 몰며 사진 찍기")
        else:
            self.capture.stop_auto()
            self.log_state("READY", "주행 모드")
        self.mode = mode

    def send(self, vx, vy, wz):
        if self.args.dry:
            return  # 연습 모드: 바퀴로 안 보냄
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        try:
            self.pub.publish(t)
        except Exception as e:  # ROS 연결이 이미 닫혔을 때 등: 프로그램이 죽지 않게
            print(f"속도 명령 보내기 실패: {e}", flush=True)

    def stop(self, times=5):
        for _ in range(times):
            self.send(0, 0, 0)
            time.sleep(0.03)

    # ----- 판넬 버튼 -----
    def start_drive(self):
        if self.mode != "drive":
            return  # 학습 모드에서는 출발 안 함
        with self.lock:
            if self.brain.state in ("PARKED", "STOP"):
                self.brain = DriveBrain()  # 끝난 뒤 다시 출발하면 처음부터
            self.brain.on_start()  # 출발 전에 손으로 옮기며 쌓인 기록은 지움
            self.started = True
        self.log_state("START", "출발!")

    def stop_drive(self):
        with self.lock:
            self.started = False
            self.brain.state = "STOP"
        self.stop()
        self.log_state("STOP", "멈춤 버튼")

    def reset_drive(self):
        with self.lock:
            self.started = False
            self.brain = DriveBrain()
        self.stop()
        self.log_state("READY", "처음부터 (1차선에 놓고 출발)")

    # ----- 1초에 10번 -----
    def loop(self):
        t0 = time.monotonic()
        with self.lock:
            msg, at, started = self.latest, self.latest_at, self.started
        if msg is None or t0 - at > FRAME_STALE_S:
            if started:
                self.send(0, 0, 0)
            self.info = {"state": "NO_CAM", "note": "카메라 영상이 없음 (카메라 실행 창 확인)", "started": started}
            self.log_state("NO_CAM", "카메라 영상이 끊김 → 멈춤")
            return
        img = to_bgr(msg)
        h, w = img.shape[:2]
        # 달릴 때는 매번 계산. 달리지 않을 때는 전기를 아끼려고 쉼 (IDLE_EVERY 설명 참고)
        self.idle_no = 0 if started else self.idle_no + 1
        fresh = (started or self.seen is None
                 or (self.mode == "drive" and self.idle_no % IDLE_EVERY == 0))
        if fresh:
            lane = find_lane(img)
            conf, box = self.det.detect(img)
            self.seen = (lane, conf, box)
        else:
            lane, conf, box = self.seen  # 쉬는 동안은 마지막 결과를 그대로 씀
        if started:
            cmd = self.brain.step(lane, conf, box, w, h, t0, odom=self.fresh_odom(t0))
            self.send(cmd.vx, cmd.vy, cmd.wz)
            self.log_state(cmd.state, cmd.note, cmd)
            state, note, speeds = cmd.state, cmd.note, (cmd.vx, cmd.vy, cmd.wz)
            if cmd.state in ("PARKED", "STOP"):
                with self.lock:
                    self.started = False
                self.stop()
        elif self.mode == "learn":
            state, speeds = "LEARN", (0.0, 0.0, 0.0)
            note = "학습 모드: 리모컨으로 몰며 사진을 찍으세요 (자율주행 꺼짐)"
        else:
            if fresh:  # 같은 결과를 여러 번 넣지 않게 새로 계산했을 때만
                self.brain.update_front(lane)  # 출발 전에도 정면 끝선 가운데 값을 판넬에 보여 주려고
            state = self.brain.state if self.brain.state in ("PARKED", "STOP") else "READY"
            note = "출발 전: 차를 1차선 가운데에 길과 똑바로(평행하게) 놓으세요 — 출발 순간 방향이 길 방향이 됨" if state == "READY" else "끝남 (처음부터를 누르면 다시)"
            speeds = (0.0, 0.0, 0.0)
        self.quality = measure(img)  # 화면 품질 (밝기·선명도, 작게 줄여서 재서 빠름)
        if self.mode == "learn" and not started:
            # 학습 모드: 차선·상자 표시 없는 깨끗한 영상 (도움선은 브라우저에서만 그림, 도로 촬영 판넬과 같음)
            view = img
        else:
            text = f"{state} vx={speeds[0]:+.2f} vy={speeds[1]:+.2f} wz={speeds[2]:+.2f}"
            view = draw(img, lane, conf, box, text)
        ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])
        self.loop_times.append(time.monotonic() - t0)
        self.loop_times = self.loop_times[-20:]
        fps = self.fps()  # 잠금(lock)을 잡기 전에 계산 (fps()도 같은 잠금을 써서, 안에서 부르면 멈춰 버림)
        with self.lock:
            if ok:
                self.view_jpg, self.view_no = jpg.tobytes(), self.view_no + 1
            self.info = {
                "state": state, "note": note, "started": started, "dry": self.args.dry,
                "vx": speeds[0], "vy": speeds[1], "wz": speeds[2],
                "lane_ok": lane.ok, "center": lane.center_err, "heading": lane.heading_err,
                "left_kind": lane.left_kind, "right_kind": lane.right_kind, "right_walk": lane.right_walk,
                "bus_conf": conf,
                # 주차 기준 (12/3 바뀜): 정면 끝선 높이의 최근 가운데 값. 판넬에 '52.3% (≥51.5%)'처럼 보여 줌
                "front_y": self.brain.front_med, "park_front_y": DRIVE["park_front_y"],
                "park_view": bool(self.brain.is_park_view(lane, conf if box is not None else 0.0)),
                "right_ref": lane.right_x_ref,
                "bus_y2": (box[3] / h) if (box and conf >= 0.5) else None,  # 버스 칸 상자 아래쪽 끝 (0~1)
                "start_y2": DRIVE["change_start_y2"],
                "bus_count": self.brain.bus_count, "park_count": self.brain.park_count,
                "loop_ms": 1000 * sum(self.loop_times) / len(self.loop_times),
                "mode": self.mode,
                "brightness": self.quality[0], "sharpness": self.quality[1], "fps": fps, "size": f"{w}x{h}",
                "quality_problems": quality_problems(*self.quality, fps),
                "limits": {"bright_min": BRIGHT_MIN, "bright_max": BRIGHT_MAX, "sharp_min": SHARP_MIN,
                           "fps_min": FPS_MIN, "battery_low": BATTERY_LOW_PCT},
            }
        if started and self.debug_dir:
            self.frame_no += 1
            if self.frame_no % self.args.save_every == 0:  # 나중에 확인할 그림 저장
                cv2.imwrite(str(self.debug_dir / f"{self.frame_no:05d}.jpg"), view)
                # 원본도 저장: 노트북에서 같은 장면으로 다시 돌려 보며 고칠 수 있게 (raw_ 로 시작)
                cv2.imwrite(str(self.debug_dir / f"raw_{self.frame_no:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    def log_state(self, state, note, cmd=None):
        if state != self.last_state:
            extra = f"  vx={cmd.vx:+.2f} vy={cmd.vy:+.2f} wz={cmd.wz:+.2f}" if cmd else ""
            print(f"[{datetime.now():%H:%M:%S}] {state:7s} {note}{extra}", flush=True)
            self.last_state = state


def make_handler(node, key):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _ok_key(self, url):
            given = parse_qs(url.query).get("k", [""])[0]
            if not secrets.compare_digest(given, key):  # 열쇠가 틀리면 거절
                self.send_error(403)
                return False
            return True

        def do_GET(self):
            url = urlparse(self.path)
            if not self._ok_key(url):
                return
            if url.path == "/":
                page = PAGE.replace("__MODE__", "연습 모드 (바퀴 안 움직임)" if node.args.dry else "실제 주행")
                page = page.replace("__DRY__", "true" if node.args.dry else "false")
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/state":
                with node.lock:
                    info = dict(node.info)
                cap = node.capture  # 촬영 숫자는 지금 이 순간의 값으로 (판단 주기와 상관없이)
                auto = cap.auto
                info.update({
                    "battery": node.battery.snapshot(),  # 배터리는 카메라가 끊겨도 보이게 따로 넣음
                    "battery_low": BATTERY_LOW_PCT,
                    "mode": node.mode, "cap_saved": cap.saved, "cap_skipped": cap.skipped,
                    "cap_message": cap.message, "cap_dir": str(cap.out_dir),
                    "cap_auto": dict(auto) if auto else None,
                })
                self._send(200, json.dumps(info, ensure_ascii=False).encode("utf-8"), "application/json")
            elif url.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                sent = -1
                try:
                    while True:
                        with node.lock:
                            jpg, no = node.view_jpg, node.view_no
                        if jpg is not None and no != sent:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                            sent = no
                        time.sleep(0.05)
                except ConnectionError:
                    pass  # 브라우저를 닫으면 조용히 끝 (BrokenPipe·ConnectionReset·ConnectionAborted 모두)
            else:
                self.send_error(404)

        def do_POST(self):  # 출발·멈춤 같은 '바꾸는' 일은 POST로만
            url = urlparse(self.path)
            if not self._ok_key(url):
                return
            q = parse_qs(url.query)
            arg = lambda name, default: q.get(name, [default])[0]  # noqa: E731
            cap = node.capture
            if url.path == "/mode":
                node.set_mode(arg("m", ""))
            elif url.path == "/shot":
                if node.mode == "learn":
                    _, cap.message = cap.shoot(arg("skip", "0") == "1")
            elif url.path == "/auto":
                if node.mode == "learn":
                    try:
                        interval = min(max(float(arg("interval", "1")), 0.2), 60.0)
                        count = min(max(int(arg("count", "300")), 1), 5000)
                        cap.message = cap.start_auto(interval, count, arg("skip", "0") == "1")
                    except ValueError:
                        cap.message = "간격·장수를 숫자로 넣어 주세요"
            elif url.path == "/stopauto":
                cap.message = cap.stop_auto()
            elif url.path in ("/start", "/stop", "/reset"):
                {"/start": node.start_drive, "/stop": node.stop_drive, "/reset": node.reset_drive}[url.path]()
            else:
                self.send_error(404)
                return
            self._send(200, b'{"ok": true}', "application/json")

        def log_message(self, *args):
            pass

    return Handler


PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>주행 판넬</title>
<style>
  body { margin:0; background:#15171a; color:#e8e8e8; font-family:"Malgun Gothic",sans-serif; }
  header { padding:10px 16px; font-size:18px; font-weight:bold; border-bottom:1px solid #2c3036; }
  header span { font-size:14px; font-weight:normal; margin-left:10px; padding:2px 8px; border-radius:4px; }
  .dry { background:#2e5a8b; } .real { background:#8b2e2e; }
  main { display:flex; gap:16px; padding:16px; flex-wrap:wrap; }
  #view { position:relative; flex:1 1 640px; max-width:960px; background:#000; align-self:flex-start; }
  #cam { width:100%; display:block; }
  #guide { position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none; }
  #batPct { font-size:22px; font-weight:bold; }
  .bar { height:10px; background:#2c3036; border-radius:5px; overflow:hidden; margin:6px 0; }
  #batFill { height:100%; width:0; background:#7be08f; transition:width .5s; }
  aside { flex:0 1 340px; display:flex; flex-direction:column; gap:12px; }
  .card { background:#1e2126; border:1px solid #2c3036; border-radius:8px; padding:12px; }
  .card h3 { margin:0 0 8px; font-size:14px; color:#9aa3ad; }
  #state { font-size:26px; font-weight:bold; padding:10px; border-radius:6px; text-align:center; }
  #note { margin-top:8px; font-size:14px; color:#c8ccd2; min-height:1.2em; }
  table { width:100%; border-collapse:collapse; font-size:14px; }
  td { padding:3px 0; } td.v { text-align:right; font-variant-numeric:tabular-nums; }
  button { font-size:16px; padding:10px 12px; margin:4px 4px 0 0; border:0; border-radius:6px; cursor:pointer; color:#fff; }
  #go { background:#2e8b57; } #halt { background:#c0392b; font-weight:bold; } #reset { background:#555; }
  small { color:#8a929c; }
  .s-READY { background:#3a3f46; } .s-LANE1 { background:#1f5130; } .s-CHANGE { background:#7a5a10; }
  .s-LANE2 { background:#1f4f6b; } .s-PARKED { background:#2e8b57; } .s-STOP, .s-NO_CAM { background:#5a1f22; } .s-WAIT { background:#8a6d1f; } .s-ALIGN { background:#2a6f6f; }
  .s-LEARN { background:#5a2e8b; }
  #tabs { display:flex; gap:8px; padding:12px 16px 0; }
  #tabs button { font-size:17px; padding:10px 18px; background:#2c3036; color:#c8ccd2; margin:0; }
  #tabs button.on { background:#3a6df0; color:#fff; font-weight:bold; }
  .learn-only { display:none; } body.learn .learn-only { display:block; } body.learn .drive-only { display:none; }
  #shot { background:#3a6df0; } #autoGo { background:#2e8b57; } #autoStop { background:#8b2e2e; }
  input[type=number] { width:70px; background:#111; color:#eee; border:1px solid #444; border-radius:4px; padding:3px; }
  label { display:block; font-size:14px; margin:4px 0; }
  .ok { color:#7be08f; } .ng { color:#ff8a8a; }
</style></head><body>
<header>🚗 버스 칸 자율주행 판넬 <span id="mode">__MODE__</span></header>
<div id="tabs"><button id="tabDrive" class="on">🚗 주행 모드</button><button id="tabLearn">📸 학습 모드</button></div>
<main>
  <div id="view">
    <img id="cam" alt="로봇차 카메라 (주행 모드: 차선·버스 칸 표시 / 학습 모드: 깨끗한 영상)">
    <canvas id="guide"></canvas>
  </div>
  <aside>
    <div class="card"><div id="state" class="s-READY">연결 중...</div><div id="note"></div></div>
    <div class="card"><h3>🔋 로봇차 배터리</h3>
      <div><span id="batPct">-</span> <span id="batVolt"></span></div>
      <div class="bar"><div id="batFill"></div></div>
      <small id="batNote">배터리 정보를 찾는 중...</small>
    </div>
    <div class="card drive-only"><h3>조작</h3>
      <button id="go">▶ 출발</button><button id="halt">■ 멈춤</button><button id="reset">↺ 처음부터</button>
      <div><small>터미널에서 Ctrl+C를 누르면 프로그램이 꺼지며 멈춰요.</small></div>
    </div>
    <div class="card learn-only"><h3>📸 학습용 사진 찍기 (자율주행 꺼짐 · 리모컨으로 몰기)</h3>
      <label>간격 <input type="number" id="iv" value="1" min="0.2" step="0.1"> 초 ·
             장수 <input type="number" id="cntIn" value="300" min="1"></label>
      <label><input type="checkbox" id="skip" checked> 어둡거나 흐린 사진은 건너뛰기</label>
      <button id="shot">📸 한 장</button><button id="autoGo">▶ 자동 촬영</button><button id="autoStop">■ 멈춤</button>
      <table style="margin-top:8px">
        <tr><td>저장</td><td class="v" id="capSaved">0</td></tr>
        <tr><td>건너뜀</td><td class="v" id="capSkipped">0</td></tr>
        <tr><td>자동 촬영</td><td class="v" id="capAuto">꺼짐</td></tr>
      </table>
      <div id="capMsg" style="font-size:13px;margin-top:6px"></div>
      <small id="capDir"></small>
    </div>
    <div class="card learn-only"><h3>화면 품질</h3>
      <table>
        <tr><td>밝기</td><td class="v" id="qb">-</td></tr>
        <tr><td>선명도</td><td class="v" id="qs">-</td></tr>
        <tr><td>초당 장수</td><td class="v" id="qf">-</td></tr>
        <tr><td>해상도</td><td class="v" id="qr">-</td></tr>
      </table>
      <small id="qlim"></small>
    </div>
    <div class="card learn-only"><h3>차선 도움선 (화면에만 보이고 사진엔 안 들어가요)</h3>
      <label><input type="checkbox" id="gCenter" checked> 가운데 선</label>
      <label><input type="checkbox" id="gHorizon" checked> 지평선
        <input type="range" id="hPos" min="10" max="80" value="45" style="width:110px"></label>
      <label><input type="checkbox" id="gRoad" checked> 도로 영역 (차 바로 앞)</label>
      <label><input type="checkbox" id="gThirds"> 3분할</label>
      <small>도로 영역 안에 차선 양쪽이 다 들어오고, 지평선이 화면 가운데쯤이면 좋아요.</small>
    </div>
    <div class="card"><h3>차선</h3>
      <table>
        <tr><td>차선 찾음</td><td class="v" id="laneOk">-</td></tr>
        <tr><td>왼쪽 경계 (초록)</td><td class="v" id="lk">-</td></tr>
        <tr><td>오른쪽 경계 (빨강)</td><td class="v" id="rk">-</td></tr>
        <tr><td>가운데에서 벗어남</td><td class="v" id="ce">-</td></tr>
        <tr><td>차선 휨</td><td class="v" id="he">-</td></tr>
      </table>
    </div>
    <div class="card"><h3>버스 칸</h3>
      <table>
        <tr><td>확신도</td><td class="v" id="bc">-</td></tr>
        <tr><td>상자 아래쪽 위치 (넘어가기 시작 기준)</td><td class="v" id="y2">-</td></tr>
        <tr><td>정면 끝선 높이 (주차 기준)</td><td class="v" id="pv">-</td></tr>
        <tr><td>연속 횟수 (발견 / 주차)</td><td class="v" id="cnt">-</td></tr>
      </table>
    </div>
    <div class="card drive-only"><h3>보내는 속도</h3>
      <table>
        <tr><td>앞(vx)</td><td class="v" id="vx">-</td></tr>
        <tr><td>옆(vy, -는 오른쪽)</td><td class="v" id="vy">-</td></tr>
        <tr><td>회전(wz, -는 오른쪽)</td><td class="v" id="wz">-</td></tr>
        <tr><td>판단 시간</td><td class="v" id="ms">-</td></tr>
      </table>
    </div>
  </aside>
</main>
<script>
const DRY = __DRY__;
const key = new URLSearchParams(location.search).get("k") || "";
const q = (p) => p + (p.includes("?") ? "&" : "?") + "k=" + encodeURIComponent(key);
const $ = (id) => document.getElementById(id);
$("cam").src = q("/stream");
$("mode").className = DRY ? "dry" : "real";
const KIND = {dashed: "점선 (넘을 수 있음)", solid: "실선 (못 넘음)", "": "모름"};
let learnMode = false;

// ---------- 차선 도움선 (학습 모드에서만, 브라우저 화면에만 그림. 도로 촬영 판넬에서 옮김) ----------
function drawGuides() {
  const c = $("guide"), img = $("cam");
  c.width = img.clientWidth; c.height = img.clientHeight;
  const g = c.getContext("2d"), W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  if (!learnMode) return;   // 주행 모드는 프로그램이 그린 차선 표시만 보여 줌
  g.lineWidth = 2;
  const hy = H * $("hPos").value / 100;
  if ($("gThirds").checked) {
    g.strokeStyle = "rgba(255,255,255,0.35)"; g.setLineDash([4, 6]);
    for (const t of [1/3, 2/3]) {
      g.beginPath(); g.moveTo(W*t, 0); g.lineTo(W*t, H); g.stroke();
      g.beginPath(); g.moveTo(0, H*t); g.lineTo(W, H*t); g.stroke();
    }
  }
  g.setLineDash([]);
  if ($("gHorizon").checked) {
    g.strokeStyle = "rgba(80,200,255,0.9)";
    g.beginPath(); g.moveTo(0, hy); g.lineTo(W, hy); g.stroke();
  }
  if ($("gRoad").checked) {   // 차 바로 앞 도로: 아래는 넓고 지평선 쪽은 좁은 사다리꼴
    g.strokeStyle = "rgba(255,210,60,0.9)"; g.fillStyle = "rgba(255,210,60,0.10)";
    g.beginPath(); g.moveTo(W*0.05, H); g.lineTo(W*0.38, hy); g.lineTo(W*0.62, hy); g.lineTo(W*0.95, H);
    g.closePath(); g.fill(); g.stroke();
  }
  if ($("gCenter").checked) {
    g.strokeStyle = "rgba(255,80,80,0.9)";
    g.beginPath(); g.moveTo(W/2, 0); g.lineTo(W/2, H); g.stroke();
  }
}
for (const id of ["gCenter", "gHorizon", "gRoad", "gThirds", "hPos"]) $(id).addEventListener("input", drawGuides);
$("cam").addEventListener("load", drawGuides);
window.addEventListener("resize", drawGuides);
setInterval(drawGuides, 1000);   // 영상 크기가 바뀌어도 다시 맞춤

// ---------- 로봇차 배터리 (카메라가 끊겨도 보이게 맨 먼저 갱신) ----------
function showBattery(B, lowPct) {
  if (!B || B.pct === null) {
    $("batPct").textContent = "정보 없음"; $("batPct").className = ""; $("batVolt").textContent = "";
    $("batFill").style.width = "0";
    $("batNote").textContent = B && B.topic ? `토픽 ${B.topic}에서 값이 안 와요`
      : "배터리 토픽을 찾는 중 (모터 보드 robotcar_autostart.sh 가 켜져 있어야 해요)";
    return false;
  }
  const low = B.pct < lowPct;
  $("batPct").textContent = B.pct.toFixed(0) + "%"; $("batPct").className = low ? "ng" : "ok";
  $("batVolt").textContent = B.volt !== null ? `(${B.volt.toFixed(2)} V)` : "";
  $("batFill").style.width = B.pct + "%"; $("batFill").style.background = low ? "#ff8a8a" : "#7be08f";
  $("batNote").textContent = (low ? "⚠️ 충전하세요. 부족하면 파이가 갑자기 꺼질 수 있어요. " : "") + `토픽 ${B.topic}`;
  return low;
}

async function refresh() {
  try {
    const s = await (await fetch(q("/state"), {cache: "no-store"})).json();
    const batLow = showBattery(s.battery, s.battery_low);
    $("state").textContent = s.state; $("state").className = "s-" + s.state;
    $("note").textContent = s.note || "";
    if (s.lane_ok === undefined) return;
    $("laneOk").textContent = s.lane_ok ? "예" : "아니오";
    $("lk").textContent = KIND[s.left_kind]; $("rk").textContent = KIND[s.right_kind] + (s.right_walk ? " · 인도(노란 선)" : "");
    $("ce").textContent = s.center.toFixed(2); $("he").textContent = s.heading.toFixed(2);
    $("bc").textContent = s.bus_conf.toFixed(2); $("pv").textContent = (s.front_y === null ? "안 보임" : (s.front_y * 100).toFixed(1) + "%")
      + ` (≥${(s.park_front_y * 100).toFixed(1)}%${s.park_view ? " · 주차 모습" : ""})`;
    $("y2").textContent = (s.bus_y2 === null ? "-" : s.bus_y2.toFixed(2)) + ` (≥${s.start_y2.toFixed(2)})`;
    $("y2").style.color = s.bus_y2 !== null && s.bus_y2 >= s.start_y2 ? "#7be08f" : "";
    $("cnt").textContent = `${s.bus_count} / ${s.park_count}`;
    $("vx").textContent = s.vx.toFixed(2); $("vy").textContent = s.vy.toFixed(2); $("wz").textContent = s.wz.toFixed(2);
    $("ms").textContent = s.loop_ms.toFixed(0) + " ms";
    // 모드 표시
    const learn = s.mode === "learn";
    if (learn !== learnMode) { learnMode = learn; drawGuides(); }
    document.body.classList.toggle("learn", learn);
    $("tabDrive").classList.toggle("on", !learn); $("tabLearn").classList.toggle("on", learn);
    // 학습 모드: 화면 품질과 촬영 상태
    const L = s.limits;
    const mark = (id, text, good) => { $(id).textContent = text; $(id).className = "v " + (good ? "ok" : "ng"); };
    mark("qb", s.brightness.toFixed(0), s.brightness >= L.bright_min && s.brightness <= L.bright_max);
    mark("qs", s.sharpness.toFixed(0), s.sharpness >= L.sharp_min);
    mark("qf", s.fps.toFixed(1), s.fps >= L.fps_min);
    $("qr").textContent = s.size || "-";
    $("qlim").textContent = `기준: 밝기 ${L.bright_min}~${L.bright_max}, 선명도 ${L.sharp_min} 이상, 초당 ${L.fps_min}장 이상`;
    $("capSaved").textContent = s.cap_saved; $("capSkipped").textContent = s.cap_skipped;
    $("capAuto").textContent = s.cap_auto ? `${s.cap_auto.done} / ${s.cap_auto.count}장` : "꺼짐";
    $("capMsg").textContent = s.cap_message || "";
    $("capDir").textContent = "저장 위치(로봇차): " + s.cap_dir;
    if (learn) {
      const probs = s.quality_problems.concat(batLow ? ["배터리 부족 (충전하세요)"] : []);
      $("state").textContent = probs.length ? "📸 " + probs.join(" · ") : "📸 촬영하기 좋아요";
    }
  } catch (e) { $("state").textContent = "연결 끊김"; $("state").className = "s-STOP"; }
}
setInterval(refresh, 300); refresh();
const post = (p) => fetch(q(p), {method: "POST"});
$("go").onclick = () => { if (DRY || confirm("실제 주행입니다. 차가 움직여요. 출발할까요?")) post("/start"); };
$("halt").onclick = () => post("/stop");
$("reset").onclick = () => post("/reset");
// 모드 전환
$("tabDrive").onclick = () => post("/mode?m=drive");
$("tabLearn").onclick = () => post("/mode?m=learn");
// 학습 모드 촬영
const skip = () => $("skip").checked ? 1 : 0;
$("shot").onclick = () => post(`/shot?skip=${skip()}`);
$("autoGo").onclick = () => post(`/auto?interval=${$("iv").value}&count=${$("cntIn").value}&skip=${skip()}`);
$("autoStop").onclick = () => post("/stopauto");
</script></body></html>
"""


def my_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "<로봇차IP>"
    finally:
        s.close()


def main():
    p = argparse.ArgumentParser(description="버스 칸 자율주행")
    p.add_argument("--topic", default="/ascamera/camera_publisher/rgb0/image", help="카메라 토픽")
    p.add_argument("--dry", action="store_true", help="연습 모드: 계산·기록만 하고 바퀴는 안 움직임")
    p.add_argument("--save", default="/shared/drive_debug", help="확인용 그림 저장 폴더 (빈 글자면 저장 안 함)")
    p.add_argument("--out", default="/shared/dataset/road", help="학습 모드에서 찍은 사진 저장 폴더")
    p.add_argument("--save-every", type=int, default=3, help="몇 번에 한 번 그림을 저장할지")
    p.add_argument("--vx", type=float, default=DRIVE["vx"], help="1차선 앞 속도 m/s")
    p.add_argument("--change-s", type=float, default=DRIVE["change_s"], help="S자 차선 변경 시간(초)")
    p.add_argument("--start-y2", type=float, default=DRIVE["change_start_y2"],
                   help="버스 칸 상자 아래쪽 끝이 이 높이(0~1)보다 내려오면 차선 변경 시작. 크게 = 더 가까이 가서")
    p.add_argument("--port", type=int, default=8093, help="주행 판넬 포트 (8090·8092는 다른 판넬)")
    p.add_argument("--key", default="", help="판넬 비밀 열쇠 (drive.ps1 이 넘겨 줌. 비우면 자동 생성)")
    p.add_argument("--battery-topic", default="",
                   help="배터리 토픽 이름. 비우면 이름에 battery가 들어간 토픽을 자동으로 찾음")
    p.add_argument("--no-flip", action="store_true",
                   help="영상을 180° 돌리지 않음 (앞 카메라를 다시 똑바로 달았을 때)")
    args = p.parse_args()
    global FLIP_180
    FLIP_180 = not args.no_flip
    DRIVE["vx"], DRIVE["change_s"], DRIVE["change_start_y2"] = args.vx, args.change_s, args.start_y2
    key = args.key or secrets.token_urlsafe(12)

    # Ctrl+C를 ROS가 먼저 받으면 연결이 닫혀서 마지막 '멈춤' 명령을 못 보냄 (2026-11-30 발견)
    # → ROS의 Ctrl+C 처리를 끄고, 우리가 받아서 멈춤 명령을 보낸 뒤에 연결을 닫음
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init()
    node = Driver(args)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(node, key))
    except OSError:
        print(f"{args.port}번 포트를 다른 프로그램이 쓰고 있어요. --port 8094 처럼 다른 번호로 켜 보세요.")
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        return
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    mode = "연습 모드(바퀴 안 움직임)" if args.dry else "실제 주행"
    print(f"\n=== 버스 칸 자율주행: {mode} ===")
    print("카메라 영상: " + ("180° 돌려서 씀 (거꾸로 단 카메라)" if FLIP_180 else "돌리지 않음"))
    print(f"속도 {DRIVE['vx']} m/s, S자 차선 변경 {DRIVE['change_s']}초, 시작 기준(상자 아래쪽) {DRIVE['change_start_y2']}")
    print(f"주행 판넬: http://{my_ip()}:{args.port}/?k={key}")
    print("판넬의 ▶ 출발 버튼 또는 여기서 Enter = 출발 / ■ 멈춤 버튼 / Ctrl+C = 프로그램 끝\n", flush=True)

    def wait_enter():  # 터미널 Enter로도 출발
        while True:
            try:
                input()
            except EOFError:
                return
            node.start_drive()

    threading.Thread(target=wait_enter, daemon=True).start()
    try:
        while rclpy.ok():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nCtrl+C → 멈추고 끝냅니다", flush=True)
    finally:
        node.started = False
        node.stop(10)  # ROS 연결을 닫기 전에 멈춤 명령부터
        print("멈춤 명령 보냄", flush=True)
        server.shutdown()
        executor.shutdown()  # 순서대로 정리 (core dumped 오류 방지)
        node.destroy_node()
        rclpy.try_shutdown()
        print(f"확인용 그림: {node.debug_dir}")


if __name__ == "__main__":
    main()
