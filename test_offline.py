"""노트북에서 찍은 사진으로 차선 찾기·버스 칸·주차 판단을 시험 (로봇차 없이)

    python test_offline.py ..\\dataset-road            # 골고루 40장 확인 그림
    python test_offline.py ..\\dataset-road --all      # 모든 사진 통계

결과: offline_check.jpg (초록=왼쪽 경계, 빨강=오른쪽 경계, 분홍 점=차선 가운데, 파랑/노랑 상자=버스 칸/주차 위치)
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from lane_vision import CFG, BusDetector, draw, find_lane, is_park_view

HERE = Path(__file__).parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("photos")
    p.add_argument("--all", action="store_true", help="모든 사진 통계")
    p.add_argument("--pick", nargs="*", default=[], help="특정 사진만 (이름 일부)")
    args = p.parse_args()

    files = [f for f in sorted(Path(args.photos).glob("*.jpg")) if f.stat().st_size > 0]
    det = BusDetector(HERE / "models" / "bus_320.onnx")

    lane_ok = bus = park = 0
    t_lane, t_bus = [], []
    for f in files if args.all else []:
        img = cv2.imread(str(f))
        t0 = time.perf_counter()
        lane = find_lane(img)
        t1 = time.perf_counter()
        conf, box = det.detect(img)
        t2 = time.perf_counter()
        t_lane.append(t1 - t0)
        t_bus.append(t2 - t1)
        lane_ok += lane.ok
        if conf >= CFG["bus_conf"]:
            bus += 1
            park += is_park_view(box, img.shape[1], img.shape[0])
    if args.all:
        n = len(files)
        print(f"사진 {n}장: 차선 찾음 {lane_ok}장 ({lane_ok / n:.0%}), 버스 칸 {bus}장, 그중 주차 위치 {park}장")
        print(f"속도(노트북): 차선 {np.median(t_lane) * 1000:.1f}ms, 버스 칸 모델 {np.median(t_bus) * 1000:.1f}ms")

    if args.pick:
        chosen = [f for f in files if any(k in f.name for k in args.pick)]
    else:
        chosen = [files[i] for i in np.linspace(0, len(files) - 1, 40).astype(int)]
    tiles = []
    for f in chosen:
        img = cv2.imread(str(f))
        lane = find_lane(img)
        conf, box = det.detect(img)
        t = cv2.resize(draw(img, lane, conf, box), (320, 240))
        cv2.putText(t, f.stem[-10:], (4, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(t)
    cols = 5
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(HERE / "offline_check.jpg"),
                np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    print("그림: offline_check.jpg")


if __name__ == "__main__":
    main()
