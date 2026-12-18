"""찍은 사진을 시간 순서대로 넣어서 주행 판단(상태 머신)이 어떻게 바뀌는지 미리 보기

    python test_sequence.py ..\\dataset-road --start 021821 --end 022145

사진 이름의 시각을 그대로 써요. 상태가 바뀔 때마다 한 줄씩 출력합니다.
(사람이 리모컨으로 몰고 다니며 찍은 사진이라 실제 자율주행과 똑같지는 않아요. 판단 흐름 확인용)
"""

import argparse
from datetime import datetime
from pathlib import Path

import cv2

from drive_logic import DriveBrain
from lane_vision import BusDetector, find_lane

HERE = Path(__file__).parent


def stamp(f):
    return datetime.strptime(f.stem[5:24], "%Y%m%d_%H%M%S_%f").timestamp()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("photos")
    p.add_argument("--start", default="")
    p.add_argument("--end", default="999999")
    args = p.parse_args()
    files = [f for f in sorted(Path(args.photos).glob("*.jpg"))
             if f.stat().st_size > 0 and args.start <= f.stem[14:20] <= args.end]
    det = BusDetector(HERE / "models" / "bus_320.onnx")
    brain = DriveBrain()
    last = None
    for f in files:
        img = cv2.imread(str(f))
        lane = find_lane(img)
        conf, box = det.detect(img)
        cmd = brain.step(lane, conf, box, img.shape[1], img.shape[0], stamp(f))
        if cmd.state != last:
            print(f"{f.stem[14:24]}  {cmd.state:7s} vx={cmd.vx:+.2f} vy={cmd.vy:+.2f} wz={cmd.wz:+.2f}  {cmd.note}")
            last = cmd.state
    print(f"마지막 상태: {brain.state}")


if __name__ == "__main__":
    main()
