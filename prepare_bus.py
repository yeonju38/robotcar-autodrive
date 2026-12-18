"""1단계: 도로 사진 정리 + 버스 칸 자동 라벨링 + 학습/검증 나누기

하는 일
  1) 빈 파일(0바이트)·깨진 사진 빼기
  2) 하늘색(버스 칸 색)을 찾아서 YOLO 라벨(상자)을 자동으로 만들기
     - 하늘색이 거의 없으면 '버스 칸 없음' 사진으로 둠 (빈 라벨 = 이것도 학습에 필요한 정보)
  3) 시간 순서로 묶어서 학습용 80% / 검증용 20%로 나누기
     (바로 옆 사진끼리는 거의 똑같아서, 무작위로 나누면 검증이 너무 쉬워짐)
  4) 확인용 그림(review_*.jpg) 만들기: 상자가 맞게 그려졌는지 눈으로 확인

사용법:
    python prepare_bus.py ..\\dataset-road
결과: dataset_bus\\ (images, labels, data.yaml), review_*.jpg
"""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "dataset_bus"

# 버스 칸 하늘색 범위 (OpenCV HSV: 색상 0~180). 실제 사진의 색 값을 재서 정함
#   버스 칸: 색상 약 101, 채도 약 103, 밝기 약 183 (밝은 하늘색)
#   왼쪽 차선 가장자리 파란 줄: 밝기 약 77 (어두움) → 밝기 기준으로 뺌
#   트랙 밖 바닥 파란 테이프: 밝은 타일 바닥 위에 있음 → 주변 밝기로 뺌
BLUE_LOW = np.array([92, 35, 120])  # 채도 35: 멀리·비스듬히 보이는 버스 칸은 옅게 보여서(채도 약 50) 낮춤 (2026-11-30)
BLUE_HIGH = np.array([112, 200, 255])
MIN_BLUE_RATIO = 0.0015  # 화면의 0.15%보다 하늘색이 적으면 '버스 칸 없음' (멀리 작게 보여도 잡게)
MIN_PIECE = 25  # 이보다 작은 하늘색 점은 잡음으로 보고 버림 (픽셀 수)
ROAD_V_MAX = 150  # 조각 주변 평균 밝기가 이보다 밝으면 도로가 아닌 바닥(타일) 위 → 버스 칸 아님
# 사람이 확인하고 고친 것: 자동 라벨이 틀려서 '버스 칸 없음'으로 바꾼 사진 (2026-11-30 확인)
FORCE_EMPTY = {
    "road_20261130_021836_401",  # 왼쪽 차선 가장자리 파란 줄
    "road_20261130_021914_692",  # 트랙 밖 타일 바닥
    "road_20261130_021940_918",  # 트랙 가장자리 파란 테이프
    "road_20261130_022103_674",  # 트랙 밖 타일 바닥
    "road_20261130_021853_540",  # 흐린 사진 왼쪽 아래 파란 줄 (채도 기준 35로 낮춘 뒤 새로 걸림)
    "road_20261130_021915_699",  # 트랙 밖 타일 바닥 테이프 (채도 기준 35로 낮춘 뒤 새로 걸림)
}
# 학습에서 아예 빼는 사진: 버스 칸이 조금 보이지만 자동 상자가 틀려서 '있음'도 '없음'도 아닌 것 (2026-12-03 확인)
SKIP = {
    "road_20261202_090558_183",  # 화면 맨 아래에 버스 칸이 한 줄만 걸림 → 상자가 2px 띠
    "road_20261203_002648_235",  # 흔들린 사진, 타일 바닥 끝 파란 테이프까지 상자에 들어감
}
# 학습에서 빼는 시간 구간 (처음, 끝 이름 포함): 배터리 전압이 떨어져 컨트롤러가 끊기고 혼자 달린 구간
SKIP_RANGES = [
    ("road_20261203_012103_862", "road_20261203_012116_968"),  # 12/3 10:21:03~16, 14장
    ("road_20261203_024437_452", "road_20261203_024439_490"),  # 버스 칸을 빠져나가며 뒤쪽 파란 줄만 가늘게 보임
]
THIN_STRIP = 0.06  # 자동 상자가 화면 맨 아래에 붙은 이보다 얇은 띠면 학습에서 뺌 (버스 칸 끝줄만 걸린 사진, 12/3)


def skipped(stem):
    """학습에서 뺄 사진이면 True"""
    if stem in SKIP:
        return True
    return any(first <= stem <= last for first, last in SKIP_RANGES)
CHUNK = 20  # 시간 순서로 20장씩 묶어서 나눔
VAL_EVERY = 5  # 5묶음마다 1묶음을 검증용으로


def find_bus_box(img):
    """하늘색 부분을 모두 감싸는 상자 (x1, y1, x2, y2). 없으면 None"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # 작은 잡음 지우기
    if (mask > 0).mean() < MIN_BLUE_RATIO:
        return None
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask)
    value = hsv[:, :, 2]
    pieces = []
    for i in range(1, n):  # 0번은 배경
        if stats[i][cv2.CC_STAT_AREA] < MIN_PIECE:
            continue
        piece = (comp == i).astype(np.uint8)
        ring = cv2.dilate(piece, np.ones((15, 15), np.uint8)) - piece  # 조각 바로 바깥 테두리
        ring[mask > 0] = 0  # 다른 하늘색 부분은 주변 밝기 계산에서 빼기
        if ring.any() and value[ring > 0].mean() > ROAD_V_MAX:
            continue  # 밝은 타일 바닥 위의 파란 테이프
        pieces.append(stats[i])
    if not pieces or sum(p[cv2.CC_STAT_AREA] for p in pieces) < MIN_BLUE_RATIO * mask.size:
        return None
    x1 = min(s[0] for s in pieces)
    y1 = min(s[1] for s in pieces)
    x2 = max(s[0] + s[2] for s in pieces)
    y2 = max(s[1] + s[3] for s in pieces)
    return x1, y1, x2, y2


def to_yolo(box, w, h):
    """(x1,y1,x2,y2) → YOLO 글자 한 줄: '반 번호 가운데x 가운데y 너비 높이' (0~1 비율)"""
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def review_sheet(items, path, cols=8):
    """썸네일에 상자를 그려 한 장으로 모음 (눈으로 확인용)"""
    tiles = []
    for f, box in items:
        img = cv2.imread(str(f))
        if box:
            cv2.rectangle(img, box[:2], box[2:], (0, 0, 255), 4)
        t = cv2.resize(img, (200, 150))
        cv2.putText(t, f.stem[-10:], (3, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros((150, 200, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    src = Path(sys.argv[1])
    files = sorted(f for f in src.glob("*.jpg") if not skipped(f.stem))
    good, broken = [], []
    for f in files:
        img = cv2.imread(str(f)) if f.stat().st_size > 0 else None
        (good if img is not None else broken).append(f)
    print(f"전체 {len(files)}장 → 정상 {len(good)}장, 빈 파일·깨짐 {len(broken)}장 (뺌)")

    if OUT.exists():
        shutil.rmtree(OUT)  # 이 스크립트가 만든 폴더만 다시 만듦
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    labeled = []
    counts = {"train": [0, 0], "val": [0, 0]}  # [버스 있음, 없음]
    thin = 0
    for i, f in enumerate(good):
        split = "val" if (i // CHUNK) % VAL_EVERY == VAL_EVERY - 1 else "train"
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        box = None if f.stem in FORCE_EMPTY else find_bus_box(img)
        if box and (box[3] - box[1]) / h < THIN_STRIP and box[3] / h > 0.93:
            thin += 1  # 버스 칸 끝줄만 화면 맨 아래에 걸림 → '있음'도 '없음'도 아니라서 뺌
            continue
        shutil.copy2(f, OUT / "images" / split / f.name)
        (OUT / "labels" / split / (f.stem + ".txt")).write_text(to_yolo(box, w, h) + "\n" if box else "")
        counts[split][0 if box else 1] += 1
        labeled.append((f, box))

    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: bus_stop\n", encoding="utf-8"
    )
    print(f"버스 칸 끝줄만 얇게 걸린 사진 {thin}장은 뺌")
    for split, (yes, no) in counts.items():
        print(f"{split}: 버스 칸 있음 {yes}장, 없음 {no}장")

    with_box = [x for x in labeled if x[1]]
    review_sheet(with_box[:48], HERE / "review_bus_1.jpg")
    review_sheet(with_box[48:96], HERE / "review_bus_2.jpg")
    # 상자가 없다고 본 사진 중 하늘색이 조금이라도 있는 것 (놓친 게 없는지 확인)
    near = []
    for f, box in labeled:
        if box is None:
            hsv = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2HSV)
            r = (cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH) > 0).mean()
            if r > 0.0005:
                near.append((r, f))
    near.sort(reverse=True)
    review_sheet([(f, None) for _, f in near[:24]], HERE / "review_nobus.jpg")
    print(f"확인용 그림: review_bus_1.jpg, review_bus_2.jpg, review_nobus.jpg (하늘색 조금 있지만 '없음' {len(near)}장)")


if __name__ == "__main__":
    main()
