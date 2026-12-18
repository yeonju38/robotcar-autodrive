"""차선 찾기 + 버스 칸 찾기 + 주차 판단 (ROS 없이 동작 → 노트북에서 사진으로 시험 가능)

로봇차 주행 프로그램(drive_bus.py)과 노트북 시험(test_offline.py)이 이 파일을 같이 씁니다.
숫자 기준(CFG)은 2026-11-30 찍은 사진(640x480, 카메라가 아주 낮음)을 보고 정한 잠정값이에요.
"""

from dataclasses import dataclass

import cv2
import numpy as np

CFG = {
    # --- 차선 (흰 선) ---
    "road_top": 0.48,  # 화면 위에서 48% 아래부터만 도로로 봄 (그 위는 벽·사물)
    "white_s_max": 60,  # 흰색: 채도가 낮고
    "white_v_min": 165,  # 밝은 것 (하늘색 버스 칸은 채도가 높아서 빠짐)
    "min_slope": 0.3,  # 이보다 눕혀진 선은 차선으로 안 봄 (오른쪽 점선은 1차선에서 0.45~0.55로 눕혀져 보임)
    "min_slope_left": 0.5,  # 왼쪽 경계는 더 엄격하게 (진짜 왼쪽 선 0.6~0.8, 버스 칸 위 엉뚱한 선 0.2~0.4)
    "y_near": 0.92,  # 차 바로 앞 높이 (차선 가운데를 재는 곳)
    "lane_width_near": 0.95,  # 차 바로 앞에서 차선 폭 (화면 너비 대비, 한쪽 선만 보일 때 추정용)
    # --- 한쪽 선만 보일 때 (12/3: 거의 항상 오른쪽 선 하나만 잡힘) ---
    # 차 바로 앞(92%)에서는 오른쪽 선이 화면 밖이라 늘려 그린 위치가 0.7~1.6으로 크게 튀었음 → 왔다갔다의 원인.
    # 그래서 선이 실제로 보이는 높이(65%)에서 재고, 그 높이의 차선 폭으로 반대쪽을 짐작함 (주차 자리 사진에서 잼)
    "y_ref": 0.65,  # 한쪽 선만 보일 때 위치를 재는 높이 (화면 위에서 65%)
    "lane_width_ref": 0.84,  # 그 높이에서 차선 폭 (화면 너비 대비, 12/3 주차 자리 사진: 왼쪽 0.03 ~ 오른쪽 0.87)
    # --- 정면 가로 흰 선 (트랙 끝선, 주차 위치) ---
    "front_min_len": 0.25,  # 이 길이(화면 너비 대비) 이상 거의 수평인 흰 선
    "front_flat": 0.08,  # 기울기 한도 (세로 변화 / 가로 길이)
    # --- 인도 확인 (12/3): 2차선 오른쪽 실선 바로 바깥에 노란 선(인도 경계)이 있음 ---
    #   오른쪽 실선을 점선으로 잘못 보는 일이 있어서(02:40 Dry), 노란색이 보이면 '인도 쪽 실선'으로 확정
    #   12/3 녹화: 2차선 장면 노란 비율 0.3~1.0, 1차선 장면 0.0. 조명이 따뜻하면 채도가 35~45로 낮아서 32부터 봄
    "walk_lo": (15, 32, 120),  # 노란색 범위 (HSV 아래)
    "walk_hi": (35, 255, 255),  # (HSV 위)
    "walk_band": 0.15,  # 오른쪽 선에서 이만큼(화면 너비 대비) 바깥까지 봄
    "walk_min": 0.4,  # 선을 따라 내려가며 이 비율 이상 높이에서 노란색이 있으면 인도
    "road_v_max": 120,  # 도로(어두운 회색)로 보는 밝기 기준
    "road_dark_min": 0.45,  # 차 바로 앞 가운데가 이 비율 이상 어두워야 '도로 위' (타일 바닥이면 차선 없음)
    # --- 주차 화면의 왼쪽 점선 조각 (count_left_dashes) ---
    "dash_min_w": 0.06,  # 조각 너비가 화면의 6%~45%
    "dash_max_w": 0.45,
    "dash_min_area": 60,  # 픽셀 수 (잡티 거르기)
    # --- 주차 화면의 '하늘색 안 보임' 확인 (sky_blue_px) ---
    "sky_lo": (88, 110, 90),  # 버스 칸 하늘색 (채도 110 이상: 벽 때문에 푸르스름한 도로는 안 걸림)
    "sky_hi": (115, 255, 255),
    "sky_max_px": 150,  # 이보다 많으면 하늘색이 보이는 것 → 주차 아님
    "solid_fill_min": 0.80,  # 선을 따라 흰색이 이 비율 이상 이어지면 실선, 아니면 점선 (사진으로 잼)
    # --- 버스 칸 (학습한 모델) ---
    "bus_conf": 0.5,  # 이 확신도 이상이면 버스 칸이 보인다고 봄
    # --- 주차 위치: '네모 테두리만 보이는' 모습 (사진 33장에서 잼) ---
    "park_top_min": 0.76,  # 상자 위쪽 끝이 화면 76%보다 아래
    "park_bottom_min": 0.97,  # 상자 아래쪽 끝이 화면 맨 아래에 닿음
    "park_width_min": 0.75,  # 상자 너비가 화면의 75% 이상
}


@dataclass
class Lane:
    ok: bool  # 차선을 찾았는지
    left: tuple | None  # 왼쪽 경계선 (기울기 a, 절편 b): x = a*y + b   ※ 색: 그림에서 초록
    right: tuple | None  # 오른쪽 경계선                                ※ 색: 그림에서 빨강
    center_err: float  # 차 바로 앞 차선 가운데가 화면 가운데에서 얼마나 벗어났나 (-1~1, +면 오른쪽)
    heading_err: float  # 차선이 모이는 점(소실점)이 가운데에서 얼마나 벗어났나 (-1~1, +면 오른쪽으로 휨)
    left_kind: str = ""  # 왼쪽 경계선 종류: "dashed"(점선, 넘을 수 있음) / "solid"(실선, 못 넘음) / ""(모름)
    right_kind: str = ""  # 오른쪽 경계선 종류
    left_fill: float = 0.0  # 선을 따라가며 흰색이 칠해진 비율 (점선은 끊겨서 낮음)
    right_fill: float = 0.0
    left_x: float | None = None  # 차 바로 앞 높이에서 왼쪽 경계선 위치 (화면 너비 대비 0~1, 못 찾으면 None)
    right_x: float | None = None  # 오른쪽 경계선 위치
    right_x_ref: float | None = None  # y_ref(65%) 높이에서 오른쪽 경계선 위치 (인도 보호용, 화면 안에서 잰 값)
    front_y: float | None = None  # 정면 가로 흰 선의 높이 (화면 위에서 비율, 클수록 가까움). 없으면 None
    right_walk: bool = False  # 오른쪽 선 바깥에 노란 인도 경계가 보임 (= 2차선, 오른쪽은 못 넘는 실선)
    left_dash: int = 0  # 화면 왼쪽에 보이는 짧은 흰 조각(눕혀 보이는 왼쪽 점선) 개수 (주차 화면 확인용)
    sky_px: int = 0  # 도로 부분 진한 하늘색(버스 칸 페인트) 픽셀 수 (주차 화면 확인용)


def sky_blue_px(bgr):
    """도로 부분(화면 45% 아래)의 버스 칸 하늘색 픽셀 수
    12/3 녹화: 주차 화면 0 / 하늘색 띠가 아래에 조금 남음 1,320~8,216 / 벽 있는 화면 0 (채도 110 이상만 세면 구분됨)"""
    h = bgr.shape[0]
    hsv = cv2.cvtColor(bgr[int(h * 0.45):], cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, CFG["sky_lo"], CFG["sky_hi"])
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # 점 잡티는 지움
    return int((blue > 0).sum())


def count_left_dashes(bgr):
    """화면 왼쪽 절반에 보이는 짧고 눕혀진 흰 조각(왼쪽 점선 한 칸) 개수
    12/3: 지금 카메라로는 2차선 왼쪽 점선이 거의 눕혀져 보여 차선(직선)으로는 안 잡힘 → 조각 모양으로 셈"""
    h, w = bgr.shape[:2]
    mask = white_mask(bgr)
    mask[:, int(w * 0.5):] = 0  # 왼쪽 절반만
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    count = 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        long_enough = w * CFG["dash_min_w"] <= bw <= w * CFG["dash_max_w"]
        if long_enough and area >= CFG["dash_min_area"] and bw >= bh * 1.5:
            count += 1  # 가로로 긴 흰 조각 = 눕혀 보이는 점선 한 칸
    return count


def walk_ratio(bgr, right):
    """오른쪽 경계선 바로 바깥 띠에 노란색(인도 경계)이 있는 높이의 비율. 보이는 길이가 짧으면 -1"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, CFG["walk_lo"], CFG["walk_hi"])
    a, b = right
    hit = total = 0
    for y in range(int(h * 0.5), h, 4):
        x = int(a * y + b)
        x1, x2 = x + 3, min(w, x + int(w * CFG["walk_band"]))
        if x1 >= w - 2:
            continue  # 선이 화면 오른쪽 밖
        total += 1
        hit += bool(yellow[y, x1:x2].any())
    return hit / total if total >= 8 else -1.0


def find_front_line(mask, w, h):
    """정면을 가로지르는 흰 선(트랙 끝선)의 높이 비율. 없으면 None

    화면 가운데 세로줄(x = 50%)을 지나는, 거의 수평이고 충분히 긴 흰 선만 봄.
    (12/3 주행: 오른쪽 인도 타일 경계도 수평으로 잡혔지만 화면 오른쪽 절반에만 있어서 이 조건으로 걸러짐)
    """
    segs = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=40, minLineLength=int(w * CFG["front_min_len"]),
                           maxLineGap=20)
    best = None
    for s in (segs.reshape(-1, 4) if segs is not None else []):
        x1, y1, x2, y2 = map(float, s)
        if abs(y2 - y1) > abs(x2 - x1) * CFG["front_flat"]:
            continue  # 기울어진 선 (차선)
        if not (min(x1, x2) <= w * 0.5 <= max(x1, x2)):
            continue  # 화면 가운데를 지나지 않음 (인도 타일 경계 등)
        y = (y1 + y2) / 2 / h
        best = y if best is None else max(best, y)  # 여러 개면 가장 가까운(아래) 선
    return best


def white_mask(bgr):
    """도로 부분의 흰 선만 남긴 흑백 그림"""
    h = bgr.shape[0]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, CFG["white_v_min"]), (180, CFG["white_s_max"], 255))
    mask[: int(h * CFG["road_top"])] = 0  # 도로 위쪽(벽, 창문)은 지움
    # 버스 칸(하늘색 글자·테두리) 근처는 지움: 반사로 하얗게 보이는 부분이 엉뚱한 차선이 되지 않게
    blue = cv2.inRange(hsv, (88, 75, 90), (115, 255, 255))  # 버스 칸 하늘색 (채도 75 이상: 회색 도로는 안 걸림)
    mask[cv2.dilate(blue, np.ones((3, 3), np.uint8)) > 0] = 0  # 조금만 넓혀서 지움 (옆의 점선까지 지우지 않게)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def front_mask(bgr):
    """정면 가로 흰 선용 흑백 그림: 끝선은 두께가 1~2픽셀이라 white_mask의 3x3 지우기에 사라짐(12/3 확인)
    → 가로로 긴 모양(세로 1 x 가로 7)으로만 잡음을 지워서 얇은 가로선은 남김"""
    h = bgr.shape[0]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, CFG["white_v_min"]), (180, CFG["white_s_max"], 255))
    mask[: int(h * CFG["road_top"])] = 0
    # 버스 칸(하늘색) 테두리 근처는 지움: 12/3 07:17 파란 칸 가로 테두리를 끝선으로 착각해 0.68로 멈춤
    blue = cv2.inRange(hsv, (88, 75, 90), (115, 255, 255))
    mask[cv2.dilate(blue, np.ones((5, 5), np.uint8)) > 0] = 0
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 7), np.uint8))


def on_road(bgr):
    """차 바로 앞 가운데가 어두운 도로인지 (트랙 밖 밝은 타일 바닥이면 False)"""
    h, w = bgr.shape[:2]
    patch = bgr[int(h * 0.75):, int(w * 0.3):int(w * 0.7)]
    v = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2]
    return float((v < CFG["road_v_max"]).mean()) >= CFG["road_dark_min"]


def line_fill(mask, line):
    """직선을 따라 내려가며 흰색이 있는 비율 (실선은 높고, 끊긴 점선은 낮음)

    화면 안에 보이는 부분만 셉니다. 선 굵기를 생각해 좌우 몇 픽셀 안에 흰색이 있으면 '칠해짐'으로 봄.
    """
    h, w = mask.shape
    a, b = line
    hit = total = 0
    for y in range(int(h * CFG["road_top"]) + 4, h, 3):
        x = int(a * y + b)
        if x < 6 or x >= w - 6:
            continue  # 화면 밖
        total += 1
        hit += bool(mask[y, x - 5:x + 6].any())
    return hit / total if total >= 15 else -1.0  # 보이는 길이가 너무 짧으면 모름(-1)


def line_kind(fill):
    if fill < 0:
        return ""
    return "solid" if fill >= CFG["solid_fill_min"] else "dashed"


def _fit(segments):
    """선분들을 하나의 직선 x = a*y + b 로 맞춤 (y 기준: 차선은 세로에 가까워서)"""
    ys = np.array([p for s in segments for p in (s[1], s[3])], float)
    xs = np.array([p for s in segments for p in (s[0], s[2])], float)
    a, b = np.polyfit(ys, xs, 1)
    return float(a), float(b)


def find_lane(bgr):
    """지금 달리는 차선의 왼쪽·오른쪽 경계선을 찾아 가운데와 방향 오차를 계산

    - 왼쪽 경계선 후보: 아래-왼쪽에서 위-오른쪽으로 가는 선 (화면에서 기울기 음수)
    - 오른쪽 경계선 후보: 아래-오른쪽에서 위-왼쪽으로 가는 선
    - 후보가 여러 개면 화면 가운데에 가장 가까운 선 = 지금 차선의 경계 (바깥 선은 옆 차선 것)
    """
    h, w = bgr.shape[:2]
    if not on_road(bgr):
        return Lane(False, None, None, 0.0, 0.0)  # 트랙 밖 (밝은 타일 바닥 등)
    mask = white_mask(bgr)
    segs = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=25, minLineLength=20, maxLineGap=15)
    y_near = h * CFG["y_near"]
    lefts, rights = [], []
    segs = np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4)  # OpenCV 버전마다 모양이 달라서 맞춤
    for s in segs:
        x1, y1, x2, y2 = map(float, s)
        if abs(y2 - y1) < 1:
            continue
        slope = (y2 - y1) / (x2 - x1 + 1e-6)  # 화면 좌표 기울기 (y는 아래로 증가)
        if abs(slope) < (CFG["min_slope_left"] if slope < 0 else CFG["min_slope"]):
            continue  # 눕혀진 선 (왼쪽 후보는 더 엄격하게)
        a = (x2 - x1) / (y2 - y1)
        x_near = x1 + a * (y_near - y1)  # 차 바로 앞 높이까지 늘렸을 때 x
        (lefts if slope < 0 else rights).append((x_near, (x1, y1, x2, y2)))

    def pick(cands, side):
        """가운데에 가장 가까운 선 하나를 고르고, 그 선과 비슷한 선분들을 모아 직선으로 맞춤"""
        if not cands:
            return None
        if side == "left":
            cands = [c for c in cands if c[0] < w * 0.75]
            if not cands:
                return None
            best = max(c[0] for c in cands)
        else:
            cands = [c for c in cands if c[0] > w * 0.25]
            if not cands:
                return None
            best = min(c[0] for c in cands)
        group = [c[1] for c in cands if abs(c[0] - best) < w * 0.08]
        line = _fit(group)
        # 여러 선분을 합친 직선도 너무 눕혀졌으면 버림 (x = a*y + b 에서 |a|가 크면 눕혀진 선)
        limit = CFG["min_slope_left"] if side == "left" else CFG["min_slope"]
        if abs(line[0]) > 1 / limit:
            return None
        return line

    left, right = pick(lefts, "left"), pick(rights, "right")
    front_y = find_front_line(front_mask(bgr), w, h)
    if left is None and right is None:
        return Lane(False, None, None, 0.0, 0.0, front_y=front_y)

    lane_w = w * CFG["lane_width_near"]
    xl = left[0] * y_near + left[1] if left else None
    xr = right[0] * y_near + right[1] if right else None
    left_x = xl / w if xl is not None else None  # 실제로 찾은 선의 위치 (추정값 아님)
    right_x = xr / w if xr is not None else None
    y_ref = h * CFG["y_ref"]
    right_x_ref = (right[0] * y_ref + right[1]) / w if right else None
    if xl is not None and xr is not None:
        center_err = ((xl + xr) / 2 - w / 2) / (w / 2)  # 두 선 다 보임: 차 바로 앞에서 가운데
    else:
        # 한쪽만 보임: 선이 실제로 보이는 높이(y_ref)에서 재고, 그 높이의 차선 폭으로 가운데를 짐작
        lw_ref = w * CFG["lane_width_ref"]
        if left:
            mid = left[0] * y_ref + left[1] + lw_ref / 2
        else:
            mid = right[0] * y_ref + right[1] - lw_ref / 2
        center_err = (mid - w / 2) / (w / 2)

    if left and right and abs(left[0] - right[0]) > 1e-3:
        y_vp = (right[1] - left[1]) / (left[0] - right[0])  # 두 선이 만나는 높이
        x_vp = left[0] * y_vp + left[1]
    else:
        line = left or right  # 한쪽만 있으면 그 선이 도로 위쪽 경계에서 어디 있는지로 대신
        y_vp = h * CFG["road_top"]
        x_vp = line[0] * y_vp + line[1] + (lane_w * 0.15 if left else -lane_w * 0.15)
    heading_err = float(np.clip((x_vp - w / 2) / (w / 2), -1, 1))
    lf = line_fill(mask, left) if left else -1.0
    rf = line_fill(mask, right) if right else -1.0
    right_kind = line_kind(rf)
    right_walk = bool(right) and walk_ratio(bgr, right) >= CFG["walk_min"]
    if right_walk:
        right_kind = "solid"  # 너머에 인도가 있으면 흰 선이 끊겨 보여도 못 넘는 실선
    return Lane(True, left, right, float(np.clip(center_err, -1, 1)), heading_err,
                line_kind(lf), right_kind, lf, rf, left_x, right_x, right_x_ref, front_y, right_walk,
                count_left_dashes(bgr), sky_blue_px(bgr))


class BusDetector:
    """학습한 버스 칸 모델(ONNX)을 onnxruntime으로 돌림 (로봇차·노트북 같은 코드)"""

    def __init__(self, onnx_path, size=320):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = size

    def detect(self, bgr):
        """가장 확신하는 버스 칸 하나: (확신도, (x1, y1, x2, y2)). 없으면 (0.0, None)"""
        h, w = bgr.shape[:2]
        s = self.size
        scale = min(s / w, s / h)  # 비율을 유지하며 320 안에 넣고 남는 곳은 회색으로 채움 (학습 때와 같게)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x, pad_y = (s - nw) // 2, (s - nh) // 2
        canvas = np.full((s, s, 3), 114, np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(bgr, (nw, nh))
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: x})[0][0]  # (5, 2100): 가운데x, 가운데y, 너비, 높이, 확신도
        i = int(np.argmax(out[4]))
        conf = float(out[4, i])
        if conf < 0.01:
            return 0.0, None
        cx, cy, bw, bh = out[:4, i]
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        x2 = (cx + bw / 2 - pad_x) / scale
        y2 = (cy + bh / 2 - pad_y) / scale
        box = tuple(int(v) for v in (max(x1, 0), max(y1, 0), min(x2, w - 1), min(y2, h - 1)))
        return conf, box


def is_park_view(box, w, h):
    """버스 글자는 안 보이고 네모 테두리만 화면 아래에 보이는 모습 = 버스 칸 가운데에 들어옴"""
    if box is None:
        return False
    x1, y1, x2, y2 = box
    return (y1 >= h * CFG["park_top_min"] and y2 >= h * CFG["park_bottom_min"] - 1
            and (x2 - x1) >= w * CFG["park_width_min"])


def draw(bgr, lane, bus_conf, bus_box, text=""):
    """확인용 그림: 차선(초록=왼쪽, 빨강=오른쪽), 버스 칸 상자, 상태 글자"""
    img = bgr.copy()
    h, w = img.shape[:2]
    y0, y1 = int(h * CFG["road_top"]), h - 1
    for line, color, kind in ((lane.left, (0, 255, 0), lane.left_kind), (lane.right, (0, 0, 255), lane.right_kind)):
        if line:
            a, b = line
            cv2.line(img, (int(a * y0 + b), y0), (int(a * y1 + b), y1), color, 3)
            label = {"dashed": "DASH", "solid": "SOLID"}.get(kind, "?")  # 점선 / 실선
            ym = int(h * 0.62)
            xm = int(min(max(a * ym + b, 5), w - 80))
            cv2.putText(img, label, (xm, ym), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if lane.ok:
        cx = int(w / 2 + lane.center_err * w / 2)
        cv2.circle(img, (cx, int(h * CFG["y_near"])), 8, (255, 0, 255), -1)  # 차선 가운데
    cv2.line(img, (w // 2, h - 40), (w // 2, h - 1), (255, 255, 255), 2)  # 차 가운데
    if bus_box and bus_conf >= CFG["bus_conf"]:
        park = is_park_view(bus_box, w, h)
        cv2.rectangle(img, bus_box[:2], bus_box[2:], (0, 255, 255) if park else (255, 128, 0), 3)
        cv2.putText(img, f"BUS {bus_conf:.2f}{' PARK' if park else ''}", (bus_box[0], max(bus_box[1] - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(img, text or f"c={lane.center_err:+.2f} h={lane.heading_err:+.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return img
