"""3단계: 학습한 버스 칸 모델을 검증 사진으로 확인

    python check_bus.py              # 확신도 기준 0.5
    python check_bus.py --conf 0.6

- 검증 사진마다 정답(초록)과 모델이 찾은 상자(빨강, 확신도)를 그려 check_val.jpg 로 모음
- 맞힘 / 헛찾음(없는데 찾음) / 놓침(있는데 못 찾음) 장수를 셈
- OpenVINO 모델 속도(장/초)를 잼
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).parent
VAL = HERE / "dataset_bus" / "images" / "val"
LBL = HERE / "dataset_bus" / "labels" / "val"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conf", type=float, default=0.5, help="확신도 기준 (이보다 낮으면 무시)")
    args = p.parse_args()

    model = YOLO(str(HERE / "runs" / "bus" / "weights" / "best_openvino_model"), task="detect")
    files = sorted(VAL.glob("*.jpg"))
    tp = fp = fn = tn = 0
    wrong, tiles, times = [], [], []
    for f in files:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        truth = (LBL / (f.stem + ".txt")).read_text().split()
        has_bus = bool(truth)
        t0 = time.perf_counter()
        res = model.predict(img, imgsz=320, conf=args.conf, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        found = len(res.boxes) > 0
        if has_bus:
            _, cx, cy, bw, bh = map(float, truth)
            cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                          (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 200, 0), 3)
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(img, f"{float(b.conf[0]):.2f}", (x1 + 4, max(y1 + 30, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 0, 255), 2)
        if has_bus and found:
            tp += 1
            tag = "OK"
        elif not has_bus and not found:
            tn += 1
            tag = "OK"
        elif found:
            fp += 1
            tag = "FALSE"
            wrong.append(f"헛찾음 {f.stem}")
        else:
            fn += 1
            tag = "MISS"
            wrong.append(f"놓침 {f.stem}")
        t = cv2.resize(img, (200, 150))
        color = (0, 255, 0) if tag == "OK" else (0, 0, 255)
        cv2.putText(t, tag, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        tiles.append(t)

    cols = 10
    while len(tiles) % cols:
        tiles.append(np.zeros((150, 200, 3), np.uint8))
    cv2.imwrite(str(HERE / "check_val.jpg"), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))

    print(f"확신도 기준 {args.conf}: 검증 {len(files)}장")
    print(f"  버스 칸 있는 사진 {tp + fn}장 중 찾음 {tp}, 놓침 {fn}")
    print(f"  버스 칸 없는 사진 {tn + fp}장 중 맞게 '없음' {tn}, 헛찾음 {fp}")
    for x in wrong:
        print("   -", x)
    ms = np.median(times[3:]) * 1000  # 처음 몇 장은 준비 시간이 섞여서 뺌
    print(f"  속도(노트북 CPU, OpenVINO): 장당 {ms:.1f}ms ≈ 초당 {1000 / ms:.0f}장")
    print("그림: check_val.jpg (초록=정답, 빨강=모델이 찾은 것)")


if __name__ == "__main__":
    main()
