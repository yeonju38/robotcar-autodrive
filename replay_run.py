"""로봇차가 저장한 원본 사진(raw_*.jpg)으로 주행 판단을 다시 돌려 보기 (노트북)

    python replay_run.py drive_debug\\1130_055051
    python replay_run.py drive_debug\\1130_055051 --from 150 --to 400

사진 번호 1 = 0.1초로 계산해요 (주행 프로그램이 1초에 10번 판단). 상태가 바뀔 때마다 한 줄씩 출력.
※ 녹화된 장면을 다시 넣는 것이라, 판단이 바뀌어도 차의 실제 움직임은 녹화 때 그대로예요.
"""

import argparse
import glob
import os

import cv2

from drive_logic import DriveBrain
from lane_vision import BusDetector, find_lane

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--from", dest="lo", type=int, default=0)
    p.add_argument("--to", dest="hi", type=int, default=10**9)
    args = p.parse_args()
    fs = {int(os.path.basename(f)[4:9]): f for f in glob.glob(os.path.join(args.folder, "raw_*.jpg"))}
    det = BusDetector(os.path.join(HERE, "models", "bus_320.onnx"))
    brain = DriveBrain()
    last = None
    for k in sorted(fs):
        if not args.lo <= k <= args.hi:
            continue
        img = cv2.imread(fs[k])
        lane = find_lane(img)
        conf, box = det.detect(img)
        cmd = brain.step(lane, conf, box, img.shape[1], img.shape[0], k / 10)
        if (cmd.state, cmd.note[:12]) != last:
            lx = f"{lane.left_x:+.2f}" if lane.left_x is not None else "  -  "
            print(f"{k:5d} {cmd.state:7s} 왼쪽x={lx}  {cmd.note}")
            last = (cmd.state, cmd.note[:12])
        if brain.state in ("PARKED", "STOP"):
            print(f"{k:5d} 끝: {brain.state} → 다음 장면부터 '처음부터'로 다시")
            brain = DriveBrain()
            last = None


if __name__ == "__main__":
    main()
