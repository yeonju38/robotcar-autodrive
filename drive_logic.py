"""주행 판단 (상태 머신): 1차선 주행 → 버스 칸 발견 → 2차선으로 이동 → 2차선 주행 → 주차

ROS 없이 동작해서, 노트북에서 사진 순서대로 넣어 미리 시험할 수 있어요 (test_sequence.py).
로봇차 주행 프로그램(drive_bus.py)은 이 판단 결과(속도 명령)를 그대로 보냅니다.

속도 명령 (ROS 규칙): vx 앞(+)/뒤(-) [m/s], vy 왼쪽(+)/오른쪽(-) [m/s], wz 왼쪽으로 돌기(+) [rad/s]
"""

import math
from collections import deque
from dataclasses import dataclass

from lane_vision import CFG

DRIVE = {
    "vx": 0.12,  # 차선 따라갈 때 앞으로 속도 (로봇차가 /cmd_vel은 최대 0.2로 한 번 더 제한)
    "vx_lane2": 0.10,  # 2차선(주차 직전)에서는 조금 천천히 (12/3 09:45: 느리다고 해서 0.08에서 올림)
    "lane2_vy_max": 0.03,  # 2차선에서 옆 위치를 유지할 때 옆 이동 한도 (아주 살살)
    "k_hold": 1.0,  # 옆으로 1cm 밀리면 0.01 m/s로 되돌림
    "k_lat": 0.12,  # 차선 가운데에서 벗어난 만큼 옆으로 움직이는 세기 (메카넘 바퀴). 12/3: 0.20은 왔다갔다해서 낮춤
    "center_deadband": 0.08,  # 가운데 오차가 이보다 작으면 옆으로 안 움직임 (작은 흔들림에 반응하지 않게)
    "vy_max": 0.10,  # 차선 따라갈 때 옆 이동 속도 한도
    "k_head": 0.8,  # 차선이 휜 방향으로 도는 세기
    "k_head_lane2": 0.45,  # 2차선(버스 칸 위)에서는 더 부드럽게 (버스 칸 무늬 때문에 흔들리기 쉬움)
    "wz_max": 0.35,  # 한 번에 도는 세기 한도 (갑자기 크게 꺾어 트랙 밖으로 나가지 않게)
    "smooth": 0.3,  # 이번 값을 섞는 비율 (0.3 = 이번 값 30% + 지난 값 70% → 덜 흔들림. 12/3: 0.5에서 낮춤)
    "center_target": 0.0,  # 차선 가운데 목표 (카메라가 차 가운데에 없으면 조정)
    "bus_frames": 3,  # 버스 칸이 이만큼 연속 보이면 차선 변경 시작
    # --- 차선 변경: 앞으로 가면서 부드럽게 오른쪽으로 넘어가는 S자 (2026-11-30 사용자 요청) ---
    "change_start_y2": 0.68,  # 버스 칸 상자 아래쪽 끝이 화면 이 높이보다 내려오면 시작 (출발 위치에서는 약 0.62)
    # 12/3 07:11 주행: 지금 카메라로는 1차선에서 버스 칸 상자가 아래로 안 내려오고(0.61~0.68)
    #   오른쪽 화면 밖으로 빠져나가며 사라져서 위 조건이 한 번도 안 맞음 → '옆을 지나가는 중'도 시작 조건으로 씀
    "change_pass_x1": 0.82,  # 버스 칸 상자 왼쪽 끝이 화면 이보다 오른쪽 + 오른쪽 끝에 붙음 = 버스 칸 옆을 지나가는 중
    "change_pass_conf": 0.3,  # 화면 끝에 반만 걸려 확신도가 떨어져서(0.3~0.6) 기준을 낮춤
    "change_vx": 0.09,  # 12/3 09:45: 잘 들어가서 이제 조금 빠르게 (0.06에서 올림). 12/3 07:46: 느려도 정확하게 (0.08에서 줄임). 12/3 07:30: 고개를 30°까지 틀면서 앞으로 가는 거리가 늘어 0.10에서 줄임  # 차선 변경 중에도 앞으로 계속 감 (옆으로만 가는 ㄴ자가 되지 않게)
    "change_peak_vy": 0.16,  # 옆 이동 최고 속도: 0 → 최고 → 0 으로 부드럽게 (사인 곡선, 로봇차 한도 0.2)
    "change_s": 4.0,  # S자 한 번에 걸리는 시간(초). 옆으로 가는 거리 ≈ 최고속도 × 시간 × 0.64 ≈ 0.41m
    # --- 12/3 바뀜: 바퀴 이동 거리(/odom)로 정확히 이만큼만 옆으로 감 + 방향은 회전 센서로 고정 ---
    #   (예전: 시간으로만 가서 배터리·미끄러짐에 따라 덜 가거나 더 감, 카메라 선 기울기로 방향을 잡다 크게 돎)
    #   odom 값이 안 오면 예전 방식(시간 + 카메라)으로 넘어감
    # 12/3 07:30 위에서 찍은 영상: 41cm로 재고 갔는데 실제로는 2차선 가운데보다 약 9cm 모자람 (메카넘 바퀴가 옆으로 미끄러져서
    #   바퀴로 잰 거리가 실제보다 큼) → 늘림
    # 12/3 07:46 주행(위에서 찍은 영상): 48cm로 재고 갔더니 인도까지 넘어감.
    #   옆 미끄러짐(vy)을 섞으면 바퀴로 잰 거리가 실제와 크게 달라서(미끄러짐) 거리가 안 맞았음
    #   → 옆 미끄러짐은 아예 안 쓰고(vy=0) 진짜 차처럼 '고개를 튼 채 앞으로'만 가서 넘어감. 이러면 바퀴로 잰 거리가 정확함
    #   영상에서 차 폭(20cm)과 비교하면 차선 폭이 약 21~22cm → 1차선 가운데에서 2차선 가운데까지 약 22cm
    # 12/3 09:13 주차 사진(바로 위에서 찍음): 차 폭 20cm와 비교하면 차선 폭이 약 27~29cm → 22cm는 모자람
    "change_dist": 0.32,  # 12/4 01:24: 28cm는 점선을 살짝 밟아 늘림.  # 옆으로 갈 거리(m) = 1차선 가운데 → 2차선 가운데. ★ 자로 재서 맞추기 (차선 폭과 같음)
    # 고개를 오른쪽으로 튼 동안 멀리 있는 인도선이 보일 수 있어서, 이만큼 간 뒤에만 인도선을 보고 멈춤
    # 12/3 09:54: 세 번 모두 고개를 30° 튼 채 인도선이 보여 20~24cm에서 일찍 멈춤 → 점선 쪽에 붙어 주차
    #   (바퀴 거리가 이제 정확해서 인도 보호는 거의 끝에서만 봄)
    "change_walk_ratio": 0.9,  # 이만큼(90%) 이상 갔는데 노란 인도선이 보이면 거기서 고개를 폄 (인도 보호)
    "park_extra": 0.05,  # 하늘색이 사라진 뒤 더 가는 거리(m): 카메라 바로 앞은 안 보여서 (12/4 사진으로 잰 값)
    "lane2_park_dist": 0.15,  # 2차선 도착 후 이만큼(m) 앞으로 갔고 하늘색이 안 보이면 주차 (선 모양 판단이 안 될 때 대비)
    # 12/3 07:17 사용자 요청: 게처럼 옆으로만 가지 말고 진짜 차처럼 S자
    #   → 오른쪽으로 고개를 틀고(change_yaw_deg) 앞으로 가다가, 남은 거리가 '고개 펴는 동안 더 가는 거리'만큼이면 고개를 폄
    # 07:46: 30°에 옆 미끄러짐까지 더해 너무 많이 감 → 25°. 09:13: 거리가 28cm로 늘어 앞으로 70cm나 가서(버스 칸을 지나침) 다시 30°
    #   (지금은 옆 미끄러짐을 안 써서 30°여도 거리는 정확)
    # 12/3 09:54: 30°는 차선 변경하는 동안 앞으로 약 60cm를 가서 버스 칸을 지나쳐 주차 → 40°로 꺾어 약 48cm로 줄임
    "change_yaw_deg": 40,
    "k_yaw": 2.5,  # 목표 방향과 틀어진 만큼 도는 세기 (1 라디안 틀어지면 2.5 rad/s)
    "change_timeout_s": 16.0,  # S자가 이 시간 안에 안 끝나면 고개를 펴고 2차선 주행으로 (보통 약 9초)
    "yaw_wz_max": 0.5,  # 도는 속도 한도 (09:45: 0.3→0.4, 09:54: 더 빨리 꺾어 앞으로 덜 가게 0.5)
    "straight_deg": 3,  # 고개를 펼 때 이 각도 안으로 들어오면 '똑바로'
    # --- 2차선 방향 고정 (12/3 07:46: 카메라 선 기울기로 방향을 잡다가 비스듬히 주차함) ---
    #   2차선은 곧은 길 → 방향은 회전 센서로 '1차선 달리던 방향' 그대로 고정, 카메라는 옆 위치(가운데 맞추기)에만 씀
    "lane2_wz_max": 0.15,  # 2차선에서 방향 고정할 때 도는 속도 한도
    "align_timeout_s": 4.0,  # 주차 자리에서 제자리 방향 맞추기 최대 시간
    # 넘어간 직후 이 시간 동안은 살살 + 주차 판단 안 함. 12/3 09:54: 1.5초면 그동안 15cm를 판단 없이 지나가서 0.5로 줄임
    #   (이제 고개를 다 편 뒤에 2차선으로 넘어와서 길게 기다릴 필요 없음)
    "settle_s": 0.5,
    "change_creep_vy": -0.06,  # S자가 끝났는데 아직 점선을 다 못 넘었으면 이 속도로 마저 넘어감
    "crossed_left_x": 0.30,  # 점선(왼쪽 경계)이 화면 왼쪽 30%보다 왼쪽에 있어야 '다 넘었다'
    "lane_votes": 10,  # 지금 몇 차선인지 최근 10장의 선 모양 다수결로 확인
    "lane_vote_ratio": 0.7,  # 그중 70% 이상이 다른 차선 모양이면 상태를 바로잡음
    "change_min_s": 3.0,  # 12/3 05:07 주행에서 2.7초에 '넘었다'고 착각 → S자 대부분(4초 중 3초)은 꼭 감 (차선 변경 최소 시간)
    "change_max_ratio": 1.6,  # 예상 시간의 1.6배가 지나도 점선을 못 넘으면 멈춤 (실선을 넘지 않게)
    "kind_votes": 8,  # 점선/실선은 최근 8장의 다수결로 정함 (한 장씩은 가끔 틀려서)
    "dashed_ratio": 0.6,  # 최근 사진 중 이 비율 이상이 점선이면 '점선'
    "park_frames": 3,  # 주차 모습이 이만큼 연속이면 주차
    # --- 주차 (12/3 바뀜): 2차선에서 정면 끝선(가로 흰 선)이 이 높이까지 내려오면 멈춤 ---
    #   12/3 주차 자리 사진: 왼쪽 점선 · 오른쪽 실선+인도 · 정면 얇은 흰 선이 화면 55.2% 높이
    #   (12/3 사진 300장: 트랙 끝이 멀리 보일 때 49~52%, 다가가면 52→55→58%로 내려옴)
    #   12/3 11:18 Dry(모형 얹은 뒤): 주차 자리에서 50~52.7%(대부분 52~52.5%) → 54.5%에서 51.5%로 낮춤
    #   한 장씩은 ±1~2% 흔들려서, 최근 park_window장의 '가운데 값(중앙값)'으로 판단
    "park_front_y": 0.515,
    "park_window": 7,
    # 버스 칸 모델 확신도가 이 값 이상이면 아직 파란 선(버스 칸)이 보이는 것 → 주차 자리가 아님
    #   (색깔로 재 보니 벽을 세우면 도로가 푸르스름하게 찍혀 버스 칸 페인트와 구분이 안 됨 → 모델 결과를 씀)
    "park_bus_max": 0.3,
    "park_window2": 5,  # 주차 화면 다수결: 최근 5장 중
    "park_need": 3,  # 3장 이상이 주차 화면이면 주차
    # --- 2차선 하늘색 버스 칸 위 (12/3) ---
    #   07:17 주행: 버스 칸 위를 지날 때 상자 위쪽 끝이 0.68 → 0.90으로 내려오다 사라짐. 주차는 다 사라진 뒤 (is_park_view)
    "bay_on_y2": 0.95,  # 버스 칸 상자 아래쪽이 화면 맨 아래에 닿으면 = 파란 칸 위에 들어옴
    "bay_creep_vx": 0.06,  # 파란 칸 위에서 차선이 안 보이면 멈추지 말고 이 속도로 똑바로 (무늬 때문에 차선을 자주 놓침)
    "front_stop_y": 0.63,  # 어느 상태든 끝선이 이보다 가까우면 멈춤 (벽·트랙 끝 보호). 12/3 07:17: 주차 자리가 0.60~0.61이라 0.60에서 올림
    # --- 인도 보호 (2차선 오른쪽은 실선 + 인도) ---
    #   오른쪽 실선 위치(화면 65% 높이)가 차선 가운데일 때 약 0.86. 이보다 많이 가까우면 오른쪽으로는 못 가게 함
    "right_too_close": 0.70,  # 오른쪽 실선이 이보다 왼쪽(가까움)이면 오른쪽 이동 금지 + 왼쪽으로 살짝 밀기
    "push_left_vy": 0.04,
    "lost_s": 1.0,  # 차선을 이만큼 못 찾으면 멈춰서 기다림 (WAIT)
    "resume_frames": 5,  # 기다리다가 차선이 이만큼 연속으로 보이면 자동으로 이어서 감 (약 0.5초)
}


@dataclass
class Command:
    vx: float
    vy: float
    wz: float
    state: str
    note: str = ""


class DriveBrain:
    """매 사진마다 step()을 부르면 속도 명령을 돌려줌"""

    def __init__(self):
        self.state = "LANE1"  # LANE1 → CHANGE → LANE2 → PARKED (문제가 생기면 STOP)
        self.bus_count = 0
        self.park_count = 0
        self.front_count = 0  # 끝선이 너무 가까운 사진 연속 개수 (벽 보호)
        self.waiting = False  # 차선을 놓쳐서 멈춰 기다리는 중
        self.ok_count = 0  # 차선이 연속으로 잘 보인 사진 수
        self.front_hist = deque(maxlen=DRIVE["park_window"])  # 최근 정면 끝선 높이 (못 찾은 장은 안 넣음)
        self.front_med = None  # 그 가운데 값 (판넬에 보여 줌)
        self.change_start = None
        self.change_from = None  # 차선 변경을 시작할 때의 위치·방향 (x, y, yaw). odom이 없으면 None
        self.settle_until = None  # 이 시각까지는 2차선 따라가기를 살살
        self.done_note = None  # 차선 변경 거리를 다 갔을 때 이유 (그 뒤 고개를 펴는 중)
        # 길 방향 (회전 센서 값). 출발 버튼을 누른 순간의 차 방향 = 길 방향 (출발 전 차를 1차선에 똑바로 놓음)
        #   12/3 09:12 주행: 차선 변경 시작 순간의 방향을 썼더니, 그때 차가 왼쪽/오른쪽으로 틀어져 있어서
        #   한 번은 덜 가고(점선 위에서 멈춤) 한 번은 더 감(인도 쪽) → 출발할 때 한 번 정하고 계속 씀
        self.road_yaw = None
        self.align_start = None  # 주차 자리에서 방향 맞추기 시작한 시각
        self.lane2_right = None  # 2차선에 도착했을 때 옆 위치 (길 방향 기준 오른쪽으로 간 거리 m)
        self.lane2_from = None  # 2차선에 도착했을 때 위치 (x, y, yaw)
        self.creep_from = None  # 하늘색이 사라진 자리 (여기서 park_extra만큼 더 가서 주차)
        self.bay_seen = False  # 2차선에서 버스 칸(파란 칸) 위를 지나가는 중인지 (주차 판단용)
        self.park_hist = deque(maxlen=DRIVE["park_window2"])  # 최근 사진이 주차 화면이었는지 (다수결)
        self.last_lane_t = None
        self.center_s = None  # 부드럽게 섞은 차선 가운데 오차
        self.heading_s = None  # 부드럽게 섞은 차선 방향 오차
        self.right_kinds = deque(maxlen=DRIVE["kind_votes"])  # 오른쪽 경계선 종류 기록
        self.left_kinds = deque(maxlen=3)  # 차선 변경 중 왼쪽 경계선 종류 기록
        self.lane_looks = deque(maxlen=DRIVE["lane_votes"])  # 최근 사진의 차선 모양: "1"(왼실선·오점선) / "2"(왼점선·오실선)

    def _which_lane(self, lane):
        """선 모양으로 본 지금 차선: 1차선 = 왼쪽 실선 + 오른쪽 점선, 2차선 = 왼쪽 점선 + 오른쪽 실선
        12/3: 모형을 얹어 카메라가 바뀐 뒤 왼쪽 점선이 거의 안 잡혀서(130장 모두 '모름'),
        오른쪽 선 종류로 판단함. 왼쪽 선이 보이는데 반대 모양이면 모르는 것으로 둠
        오른쪽 선 너머에 노란 인도 경계가 보이면 무조건 2차선"""
        if lane.right_walk:
            return "2"
        if lane.right_kind == "dashed" and lane.left_kind != "dashed":
            return "1"
        # 12/3 05:42 주행: 1차선 오른쪽 점선이 멀리서 이어져 보여 '실선'으로 자주 잡힘 → 1차선인데 LANE2로 바뀌었다가 되돌아오길 반복
        #   → 2차선은 노란 인도선이 보일 때만 인정 (오른쪽 실선만으로는 판단 안 함)
        return ""

    def _looks_like(self, which):
        known = [x for x in self.lane_looks if x]
        return len(known) >= DRIVE["lane_votes"] // 2 and known.count(which) / len(known) >= DRIVE["lane_vote_ratio"]

    @staticmethod
    def _is_dashed(kinds, need):
        known = [k for k in kinds if k]
        return len(known) >= need and known.count("dashed") / len(known) >= DRIVE["dashed_ratio"]

    def _moved_right(self, odom):
        """차선 변경을 시작한 곳에서 차 기준 오른쪽으로 몇 m 갔는지 (odom = (x, y, yaw))"""
        x0, y0, _ = self.change_from
        yaw0 = self.road_yaw  # 12/3 09:12: 그 순간 차 방향이 아니라 '길 방향' 기준으로 잼
        dx, dy = odom[0] - x0, odom[1] - y0
        left = -dx * math.sin(yaw0) + dy * math.cos(yaw0)  # 길 방향 기준 왼쪽(+) 이동 거리
        return -left

    def _rel_yaw(self, odom):
        """길 방향(차선 변경을 시작할 때 차 방향) 기준으로 지금 얼마나 틀어졌는지 (라디안, 오른쪽이 -)"""
        rel = odom[2] - self.road_yaw
        return math.atan2(math.sin(rel), math.cos(rel))  # -π ~ π 로 맞춤

    def _hold_yaw(self, odom, target=0.0, wz_max=None):
        """길 방향 기준으로 target(라디안, 오른쪽이 -)이 되게 도는 속도 (카메라 선 기울기는 안 씀)"""
        err = self._rel_yaw(odom) - target
        err = math.atan2(math.sin(err), math.cos(err))
        lim = wz_max or DRIVE["yaw_wz_max"]
        return max(-lim, min(lim, -DRIVE["k_yaw"] * err))

    def _to_lane2(self, t, note):
        """차선 변경 끝 → 2차선 주행 (넘어간 직후는 살살 따라가게)"""
        self.state = "LANE2"
        self.lane_looks.clear()
        self.center_s = self.heading_s = None  # 변경 중 값은 버리고 새로 섞음
        self.settle_until = t + DRIVE["settle_s"]
        self.bay_seen = False; self.park_hist.clear()
        return Command(0, 0, 0, "LANE2", note)

    def _track_bay(self, bus_conf, bus_box, h):
        """2차선에서 하늘색 버스 칸 위에 들어왔는지 기록 (그 위에서는 차선을 자주 놓쳐서 멈추지 않고 직진하려고)
        12/3 사용자 지적: 하늘색이 화면 아래에 조금 남았을 때 주차하면 안 됨 → 여기서는 주차 판단 안 함"""
        seen = bus_box is not None and bus_conf >= CFG["bus_conf"]
        if seen and bus_box[3] >= h * DRIVE["bay_on_y2"]:
            self.bay_seen = True  # 파란 칸 위에 들어옴
        if bus_box is None or bus_conf < DRIVE["park_bus_max"]:
            self.bay_seen = False  # 하늘색을 다 지남 → 이제 차선을 보고 감

    def _follow(self, lane, vx, k_head=None, gentle=False):
        """차선 가운데를 따라가는 속도 명령 (값을 부드럽게 섞고, 도는 세기에 한도를 둠)
        gentle=True: 차선 변경 직후라 세기를 절반으로 (크게 흔들리지 않게)"""
        a = DRIVE["smooth"]
        self.center_s = lane.center_err if self.center_s is None else a * lane.center_err + (1 - a) * self.center_s
        self.heading_s = lane.heading_err if self.heading_s is None else a * lane.heading_err + (1 - a) * self.heading_s
        err = self.center_s - DRIVE["center_target"]
        if abs(err) < DRIVE["center_deadband"]:
            err = 0.0  # 거의 가운데면 옆으로 안 움직임
        scale = 0.5 if gentle else 1.0
        vy_max, wz_max = DRIVE["vy_max"] * scale, DRIVE["wz_max"] * scale
        vy = -DRIVE["k_lat"] * scale * err  # 가운데가 오른쪽(+)이면 오른쪽(-y)으로
        vy = max(-vy_max, min(vy_max, vy))
        wz = -(k_head or DRIVE["k_head"]) * scale * self.heading_s  # 차선이 오른쪽(+)으로 휘면 오른쪽(-z)으로 돌기
        wz = max(-wz_max, min(wz_max, wz))
        return vx, vy, wz

    def _follow_road(self, lane, vx, odom):
        """1차선 따라가기: 옆 위치(가운데 맞추기)는 카메라, 방향은 회전 센서로 길 방향 고정
        (12/3 09:12: 카메라 선 기울기로 돌다 보니 wz가 ±0.35까지 흔들려 차선 변경 시작 때 차가 틀어져 있었음)"""
        vx, vy, wz = self._follow(lane, vx)
        if odom is not None and self.road_yaw is not None:
            wz = self._hold_yaw(odom, 0.0, DRIVE["lane2_wz_max"])
        return vx, vy, wz

    @staticmethod
    def _guard_right(lane, vy):
        """인도 보호: 오른쪽 실선이 너무 가까우면 오른쪽(-y)으로는 못 가게 하고 왼쪽으로 살짝 밂"""
        if lane.right_x_ref is not None and lane.right_x_ref < DRIVE["right_too_close"]:
            return max(vy, DRIVE["push_left_vy"]), True
        return vy, False

    def update_front(self, lane):
        """정면 끝선 높이를 기록하고 최근 몇 장의 가운데 값을 구함 (한 장씩 흔들리는 것을 줄임)
        출발 전에도 판넬에 보여 주려고 drive_bus.py가 따로 부르기도 함"""
        if lane.front_y is not None:
            self.front_hist.append(lane.front_y)
        if len(self.front_hist) >= 4:
            self.front_med = sorted(self.front_hist)[len(self.front_hist) // 2]
        else:
            self.front_med = None

    def on_start(self):
        """출발 버튼을 누를 때: 출발 전(손으로 차를 옮기는 동안) 쌓인 기록을 지움
        (12/3 02:38 Dry: 옮기는 중에 쌓인 끝선 값 때문에 출발하자마자 '주차 완료'가 뜸)"""
        self.front_hist.clear()
        self.front_med = None
        self.lane_looks.clear()
        self.change_from = self.settle_until = self.done_note = None
        self.road_yaw = self.align_start = self.lane2_right = self.lane2_from = self.creep_from = None
        self.bay_seen = False; self.park_hist.clear()
        self.park_count = self.front_count = 0
        self.waiting = False
        self.ok_count = 0
        self.last_lane_t = None

    def is_park_view(self, lane, bus_conf=0.0):
        """주차 화면인지 (사진 한 장 기준). 12/3 사용자가 정한 주차 화면:
        왼쪽 점선 하나 + 오른쪽 실선 + 하늘색(버스 칸) 선은 하나도 안 보임 (하늘색을 다 지나서 주차)"""
        right_solid = lane.right is not None and (lane.right_kind == "solid" or lane.right_walk)
        return (right_solid and lane.left_dash >= 1
                and lane.sky_px <= CFG["sky_max_px"]  # 화면 아래 하늘색 픽셀도 직접 셈 (모델이 가는 띠를 놓칠 때가 있음)
                and bus_conf < DRIVE["park_bus_max"])  # 하늘색 띠가 화면 아래에 조금이라도 남으면 확신도 0.6 정도 → 주차 아님

    def step(self, lane, bus_conf, bus_box, w, h, t, odom=None):
        """lane: find_lane 결과, bus_conf/bus_box: 버스 칸 모델 결과, t: 지금 시각(초)
        odom: 로봇차 위치·방향 (x m, y m, yaw 라디안). 모르면 None → 차선 변경을 예전 방식(시간)으로"""
        if self.state in ("PARKED", "STOP"):
            return Command(0, 0, 0, self.state, "멈춤 유지")

        if self.state == "ALIGN":
            # 주차 화면이 나옴 → 앞뒤·옆으로는 안 움직이고 제자리에서 길 방향으로 똑바로 편 뒤 주차 (비스듬히 주차하지 않게)
            rel = self._rel_yaw(odom) if (odom is not None and self.road_yaw is not None) else 0.0
            if abs(rel) <= math.radians(DRIVE["straight_deg"]) or t - self.align_start > DRIVE["align_timeout_s"]:
                self.state = "PARKED"
                return Command(0, 0, 0, "PARKED", f"왼쪽 점선 + 오른쪽 실선 + 하늘색 안 보임 → 주차 완료 (방향 {math.degrees(rel):+.0f}°)")
            return Command(0, 0, self._hold_yaw(odom, 0.0, DRIVE["lane2_wz_max"]), "ALIGN",
                           f"주차 자리 도착 → 제자리에서 똑바로 펴는 중 ({math.degrees(rel):+.0f}°)")

        if self.road_yaw is None and odom is not None and self.state == "LANE1":
            self.road_yaw = odom[2]  # 출발 후 첫 사진: 지금 방향을 길 방향으로 기억

        self.update_front(lane)

        # 벽·트랙 끝 보호: 어느 상태든 정면 끝선이 너무 가까운 모습이 연속이면 멈춤
        near_end = lane.front_y is not None and lane.front_y >= DRIVE["front_stop_y"]
        self.front_count = self.front_count + 1 if near_end else 0
        # 12/3 사용자 결정: 완전히 멈추는 건 주차(PARKED)뿐. 나머지는 STOP으로 잠그지 않음
        #   (나중에: 주차 → 오토바이 인식 카메라와 통신 → 조금 더 직진 → 그때 완전히 멈춤)
        if self.front_count >= DRIVE["park_frames"]:
            if self.state == "LANE2":
                self.state = "PARKED"  # 2차선에서 트랙 끝까지 왔으면 거기가 주차 자리
                return Command(0, 0, 0, "PARKED", f"트랙 끝 도착({lane.front_y:.2f}) → 주차 완료")
            # 1차선·차선 변경 중: 트랙 밖으로 나가지 않게 잠깐 멈춤 (끝선이 멀어지면 바로 이어서 감)
            return Command(0, 0, 0, "WAIT", f"트랙 끝이 너무 가까움({lane.front_y:.2f}) → 잠깐 멈춤")

        # 2차선 주차 판단은 차선이 보이든 안 보이든 먼저 함 (파란 칸 위에서는 차선을 자주 놓쳐서)
        if self.state == "LANE2":
            self._track_bay(bus_conf, bus_box, h)
            if self.lane2_from is not None and odom is not None and self.road_yaw is not None:
                # 12/4 01:24: 2차선에 오면 이미 파란 칸 위인데, 하늘색이 안 보여도 차선을 못 찾아 멈칫멈칫하며 앞으로 감
                #   → 차선 변경이 끝난 뒤에는 차선과 상관없이: 하늘색이 안 보이면 바로 주차, 보이면 똑바로 천천히
                gentle = self.settle_until is not None and t < self.settle_until
                no_blue = lane.sky_px <= CFG["sky_max_px"] and (bus_box is None or bus_conf < DRIVE["park_bus_max"])
                self.park_hist.append(no_blue and not gentle)
                if not gentle and sum(self.park_hist) >= DRIVE["park_need"] and self.creep_from is None:
                    self.creep_from = odom  # 하늘색이 사라진 자리 (카메라 바로 앞은 안 보여서 아직 앞선까지 조금 남음)
                drift = self._moved_right(odom) - self.lane2_right
                if self.creep_from is not None:
                    # 12/4 01:33 위에서 찍은 사진: 하늘색이 사라진 순간 차 앞이 파란 앞선보다 약 5cm 뒤 → 그만큼 더 가서 주차
                    x0, y0, _ = self.creep_from
                    fwd = (odom[0] - x0) * math.cos(self.road_yaw) + (odom[1] - y0) * math.sin(self.road_yaw)
                    if fwd >= DRIVE["park_extra"]:
                        self.state = "ALIGN"
                        self.align_start = t
                        return Command(0, 0, 0, "ALIGN", f"하늘색 안 보이고 {fwd * 100:.0f}cm 더 감 → 멈추고 방향 맞춤")
                    vy = max(-DRIVE["lane2_vy_max"], min(DRIVE["lane2_vy_max"], DRIVE["k_hold"] * drift))
                    return Command(DRIVE["bay_creep_vx"], vy, self._hold_yaw(odom, 0.0, DRIVE["lane2_wz_max"]), "LANE2",
                                   f"하늘색 안 보임 → 파란 앞선까지 {fwd * 100:.0f}/{DRIVE['park_extra'] * 100:.0f}cm 더 감")
                vy = max(-DRIVE["lane2_vy_max"], min(DRIVE["lane2_vy_max"], DRIVE["k_hold"] * drift))
                self.waiting = False
                return Command(DRIVE["bay_creep_vx"], vy, self._hold_yaw(odom, 0.0, DRIVE["lane2_wz_max"]), "LANE2",
                               f"2차선: 하늘색 보임 → 똑바로 천천히 (하늘색 {lane.sky_px})")
            if not lane.ok and self.bay_seen:
                self.waiting = False
                wz = self._hold_yaw(odom, 0.0, DRIVE["lane2_wz_max"]) if (odom is not None and self.road_yaw is not None) else 0.0
                return Command(DRIVE["bay_creep_vx"], 0.0, wz, "LANE2", "파란 칸 위라 차선이 안 보임 → 똑바로 천천히")

        # 차선을 놓치면: 멈춰서 기다리다가, 다시 안정적으로 보이면 자동으로 이어서 감 (12/3 사용자 요청)
        #   예전에는 STOP으로 잠가서 '출발'을 다시 눌러야 했음. 위험한 경우(차선 변경 너무 오래·끝선 너무 가까움)는 지금도 STOP으로 잠김
        if lane.ok:
            self.last_lane_t = t
            self.ok_count += 1
        else:
            self.ok_count = 0
        if self.waiting:
            if self.ok_count < DRIVE["resume_frames"]:
                return Command(0, 0, 0, "WAIT", "차선 다시 찾는 중 (안정적으로 보이면 자동으로 이어서 감)")
            self.waiting = False  # 차선이 연속으로 잘 보임 → 원래 하던 상태로 이어서
            self.center_s = self.heading_s = None  # 놓치기 전 값은 버리고 새로 섞음
        if not lane.ok and self.state != "CHANGE":
            if self.last_lane_t is None:
                self.last_lane_t = t  # 시작하자마자 못 찾으면 이때부터 시간 셈
            if t - self.last_lane_t > DRIVE["lost_s"]:
                self.waiting = True
                return Command(0, 0, 0, "WAIT", f"차선을 {DRIVE['lost_s']}초 동안 못 찾음 → 멈춰서 기다림")
            return Command(0, 0, 0, self.state, "차선 찾는 중 (잠깐 멈춤)")

        bus_seen = bus_conf >= CFG["bus_conf"] and bus_box is not None

        # 지금 몇 차선인지 선 모양으로 확인해서 상태가 틀렸으면 바로잡음
        # (예: 손으로 차를 다시 1차선에 놓았는데 프로그램은 아직 '2차선'이라고 생각하는 경우)
        if lane.ok and self.state in ("LANE1", "LANE2"):
            self.lane_looks.append(self._which_lane(lane))
            if self.state == "LANE2" and self._looks_like("1"):
                self.state = "LANE1"
                self.lane_looks.clear()
                self.bus_count = self.park_count = 0
                self.bay_seen = False; self.park_hist.clear(); self.lane2_right = self.lane2_from = self.creep_from = None
                return Command(0, 0, 0, "LANE1", "선 모양이 1차선(왼쪽 실선·오른쪽 점선) → 1차선 주행으로 되돌림")
            if self.state == "LANE1" and self._looks_like("2"):
                self.state = "LANE2"
                self.lane_looks.clear()
                return Command(0, 0, 0, "LANE2", "선 모양이 2차선(왼쪽 점선·오른쪽 실선) → 이미 2차선, 주차하러 감")

        if self.state == "LANE1":
            if lane.ok:
                self.right_kinds.append(lane.right_kind)
            # 버스 칸이 오른쪽에 보이고, 충분히 가까워졌으면(상자 아래쪽 끝이 기준보다 내려옴) 숫자를 셈
            # (멀리서 보이자마자 넘어가면 옆으로만 가는 ㄴ자가 됨 → 1차선을 좀 더 달리다가 S자로 넘어감)
            near = bus_seen and bus_box[2] > w * 0.5 and bus_box[3] >= h * DRIVE["change_start_y2"]
            passing = (bus_box is not None and bus_conf >= DRIVE["change_pass_conf"]
                       and bus_box[0] >= w * DRIVE["change_pass_x1"] and bus_box[2] >= w * 0.97)
            near = near or passing
            if lane.right_walk:
                near = False  # 오른쪽 너머가 인도(노란 선)면 절대 오른쪽으로 넘어가지 않음 (12/3 02:40 Dry에서 위험했음)
            self.bus_count = self.bus_count + 1 if near else 0
            if self.bus_count >= DRIVE["bus_frames"]:
                # 오른쪽 경계가 점선일 때만 넘어감 (실선은 넘을 수 없는 선)
                if self._is_dashed(self.right_kinds, need=3):
                    self.state = "CHANGE"
                    self.change_start = t
                    self.change_from = odom  # 여기서부터 옆으로 간 거리를 잼 (odom 없으면 None)
                    if self.road_yaw is None and odom is not None:
                        self.road_yaw = odom[2]  # (출발 때 못 정했을 때만) 지금 방향을 길 방향으로
                    self.done_note = None
                    self.left_kinds.clear()
                    return Command(DRIVE["change_vx"], 0.0, 0, "CHANGE",
                                   "버스 칸이 가까워짐 + 오른쪽이 점선 → S자로 2차선 이동 시작")
                vx, vy, wz = self._follow_road(lane, DRIVE["vx"], odom)
                return Command(vx, vy, wz, "LANE1", "버스 칸 보임, 오른쪽이 점선인지 확인 중 (실선이면 안 넘음)")
            vx, vy, wz = self._follow_road(lane, DRIVE["vx"], odom)
            note = "1차선 주행" + (" (버스 칸 보임, 더 가까워지면 넘어감)" if bus_seen else "")
            return Command(vx, vy, wz, "LANE1", note)

        if self.state == "CHANGE" and self.change_from is not None and odom is not None:
            # 거리 방식 (12/3): 바퀴 이동 거리로 정확히 change_dist만큼 오른쪽으로, 방향은 회전 센서로 고정
            # 12/3 07:46 바뀜: 옆 미끄러짐(vy) 없이 진짜 차처럼 '오른쪽으로 고개 틀기 → 앞으로 → 고개 펴기'
            elapsed = t - self.change_start
            vx = DRIVE["change_vx"]
            moved = self._moved_right(odom)
            rel = self._rel_yaw(odom)
            # 고개를 펴는 동안에도 비스듬히 앞으로 가서 옆으로 조금 더 감 → 그만큼 미리 펴기 시작
            #   (펴는 데 걸리는 시간 ≈ 각도 / 도는 속도, 그동안 평균 절반 각도로 감)
            tail = vx * math.sin(abs(rel)) * (abs(rel) / DRIVE["yaw_wz_max"]) * 0.6
            if self.done_note is None:
                if moved + tail >= DRIVE["change_dist"]:
                    self.done_note = f"옆으로 {moved * 100:.0f}cm + 펴는 동안 약 {tail * 100:.0f}cm → 2차선 도착 ({elapsed:.1f}초)"
                elif moved >= DRIVE["change_dist"] * DRIVE["change_walk_ratio"] and lane.ok and lane.right_walk:
                    self.done_note = f"오른쪽에 인도선 보임 → {moved * 100:.0f}cm에서 고개를 폄 (인도 보호)"
                elif elapsed > DRIVE["change_timeout_s"]:
                    self.done_note = f"차선 변경 시간 다 됨 ({moved * 100:.0f}cm 감) → 고개 펴고 2차선 주행으로"
            if self.done_note is not None:
                # 고개를 똑바로 편 다음 2차선 주행으로 (남은 옆 위치는 2차선에서 카메라로 살살 맞춤)
                if abs(rel) <= math.radians(DRIVE["straight_deg"]) or elapsed > DRIVE["change_timeout_s"] + 4.0:
                    self.lane2_right = moved  # 2차선에서는 이 옆 위치를 그대로 유지하며 곧게 감
                    self.lane2_from = odom  # 2차선에서 앞으로 얼마나 갔는지 재는 기준
                    return self._to_lane2(t, self.done_note)
                return Command(vx, 0.0, self._hold_yaw(odom, 0.0), "CHANGE",
                               f"고개를 똑바로 펴는 중 ({math.degrees(rel):+.0f}°, 옆 {moved * 100:.0f}cm)")
            # 오른쪽으로 고개를 틀고 앞으로 감 (옆 미끄러짐 없음)
            wz = self._hold_yaw(odom, -math.radians(DRIVE["change_yaw_deg"]))
            note = f"S자: 오른쪽으로 고개 틀고 가는 중 ({math.degrees(rel):+.0f}°, 옆 {moved * 100:.0f}/{DRIVE['change_dist'] * 100:.0f}cm)"
            return Command(vx, 0.0, wz, "CHANGE", note)

        if self.state == "CHANGE":
            # (odom이 없을 때만 쓰는 예전 방식: 시간 + 카메라)
            # 옆으로 가는 동안에는 돌지 않음 (메카넘 바퀴라 방향 그대로 옆으로 미끄러질 수 있음)
            # 12/3 05:07 주행: 점선을 밟을 때 선 기울기가 크게 흔들려 wz가 +0.41↔-0.42로 돌아서 차가 비스듬히 틀어짐
            wz = 0.0
            if lane.ok:
                self.left_kinds.append(lane.left_kind)
            elapsed = t - self.change_start
            # 끝나는 조건: 점선이 차의 왼쪽 경계가 되고(= 점선을 넘음), 그 점선이 차 왼쪽으로 충분히 멀어짐
            # (점선 위에 걸쳐 있을 때 '넘었다'고 착각하지 않게: 2026-11-30 주행에서 점선 위치 0.46일 때 착각함)
            crossed = (self._is_dashed(self.left_kinds, need=2) and lane.ok and lane.left_x is not None
                       and lane.left_x < DRIVE["crossed_left_x"] and abs(lane.center_err) < 0.4)
            # 오른쪽 바로 너머에 노란 인도선이 보이면 이미 2차선 → 더 옆으로 가면 인도로 넘어감 (인도 금지)
            if elapsed >= DRIVE["change_min_s"] and lane.ok and lane.right_walk:
                self.state = "LANE2"
                self.lane_looks.clear()
                return Command(0, 0, 0, "LANE2", f"오른쪽에 인도선 보임 → 2차선 도착 ({elapsed:.1f}초), 옆 이동 멈춤")
            if elapsed >= DRIVE["change_min_s"] and crossed:
                self.state = "LANE2"
                self.lane_looks.clear()
                return Command(0, 0, wz, "LANE2", f"점선을 넘어 2차선 도착 ({elapsed:.1f}초) → 2차선 주행")
            if elapsed > DRIVE["change_s"] * DRIVE["change_max_ratio"]:
                # 멈추지 않고 2차선 주행으로 이어감 (12/3 사용자 결정: 완전히 멈추는 건 주차뿐)
                return self._to_lane2(t, "차선 변경 시간 다 됨 → 2차선 주행으로 이어감")
            T = DRIVE["change_s"]
            if elapsed < T:
                # 옆 이동 속도를 0 → 최고 → 0 으로 부드럽게 (사인 곡선): 앞으로 가면서 S자로 넘어감
                vy = -DRIVE["change_peak_vy"] * math.sin(math.pi * elapsed / T)
                note = f"S자로 2차선 이동 중 ({elapsed:.1f}/{T:.0f}초)"
            else:
                vy = DRIVE["change_creep_vy"]  # S자는 끝났는데 아직 점선을 다 못 넘음 → 천천히 마저
                note = "점선을 마저 넘는 중"
            return Command(DRIVE["change_vx"], vy, wz, "CHANGE", note)

        # LANE2: 천천히 따라가다가 주차 모습이면 멈춤 (12/3 바뀜)
        #   주차 모습 = 오른쪽 실선이 보이고(그 너머 인도) + 정면 끝선이 park_front_y까지 내려옴
        #   (왼쪽 점선은 이 위치에서 거의 눕혀져 보여 차선으로 잘 안 잡혀서 조건에서 뺌. 2차선 상태 자체가 왼쪽 점선)
        # 주차: 최근 park_window2장 중 park_need장 이상이 주차 화면이면 주차 (점선 조각이 한 장씩 가끔 안 잡혀서 다수결)
        #   차선 변경 직후(고개를 펴는 중)에는 하늘색이 잠깐 화면 밖일 수 있어서 판단 안 함
        gentle = self.settle_until is not None and t < self.settle_until  # 넘어간 직후는 살살
        park_view = (not gentle) and self.is_park_view(lane, bus_conf if bus_box is not None else 0.0)
        self.park_hist.append(park_view)
        self.park_count = sum(self.park_hist)
        if park_view and self.park_count >= DRIVE["park_need"]:
            self.state = "ALIGN"  # 바로 멈추지 않고 제자리에서 방향을 똑바로 편 뒤 주차
            self.align_start = t
            return Command(0, 0, 0, "ALIGN", "왼쪽 점선 + 오른쪽 실선 + 하늘색 안 보임 → 멈추고 방향 맞춤")
        # 12/3 09:54: 점선 쪽에 붙어 선 모양이 달라 보이니 주차 화면 판단이 안 맞아, 버스 칸을 지나 트랙 끝까지 감
        #   → 2차선에서 이만큼 앞으로 갔고 하늘색이 안 보이면, 선 모양과 상관없이 주차
        if (not gentle) and self.lane2_from is not None and odom is not None:
            x0, y0, _ = self.lane2_from
            fwd = (odom[0] - x0) * math.cos(self.road_yaw) + (odom[1] - y0) * math.sin(self.road_yaw)
            no_blue = lane.sky_px <= CFG["sky_max_px"] and (bus_box is None or bus_conf < DRIVE["park_bus_max"])
            if fwd >= DRIVE["lane2_park_dist"] and no_blue:
                self.state = "ALIGN"
                self.align_start = t
                return Command(0, 0, 0, "ALIGN", f"2차선에서 {fwd * 100:.0f}cm 왔고 하늘색 안 보임 → 멈추고 방향 맞춤")
        vx, vy, wz = self._follow(lane, DRIVE["vx_lane2"], DRIVE["k_head_lane2"], gentle=gentle)
        yaw_note = ""
        if odom is not None and self.road_yaw is not None:
            # 방향은 회전 센서로 길 방향에 고정 (카메라 선 기울기는 안 씀)
            wz = self._hold_yaw(odom, 0.0, DRIVE["lane2_wz_max"])
            yaw_note = f" · 방향 {math.degrees(self._rel_yaw(odom)):+.0f}°"
            if self.lane2_right is not None and self.change_from is not None:
                # 12/3 09:45: 카메라로 가운데를 맞추다 버스 칸 무늬 때문에 좌우로 왔다갔다함
                #   → 차선 변경이 정확해졌으니 옆 위치도 바퀴 거리로 '도착한 자리 그대로' 유지 (카메라는 인도 보호만)
                drift = self._moved_right(odom) - self.lane2_right  # 오른쪽으로 밀린 만큼 (+)
                vy = max(-DRIVE["lane2_vy_max"], min(DRIVE["lane2_vy_max"], DRIVE["k_hold"] * drift))
        vy, guarded = self._guard_right(lane, vy)
        note = f"2차선 주행 (주차 {self.park_count}){yaw_note}" + (" · 넘어간 직후라 살살" if gentle else "") + (" · 오른쪽 실선 가까움 → 왼쪽으로" if guarded else "")
        return Command(vx, vy, wz, "LANE2", note)
