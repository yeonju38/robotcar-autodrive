"""2단계: 버스 칸 찾기 YOLO 학습 (노트북 CPU)

    python train_bus.py            # 기본: 60번 반복, 사진 크기 320
    python train_bus.py --epochs 100

결과: runs\\bus\\weights\\best.pt (가장 잘한 모델), runs\\bus\\results.png (학습 그래프)
     runs\\bus\\best_openvino_model\\ (OpenVINO로 바꾼 모델, 로봇차·노트북에서 빠르게 돌리기용)

사진 크기 320: 로봇차(라즈베리파이 CPU)에서도 빨리 돌게 작게 학습합니다.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60, help="학습 반복 횟수")
    p.add_argument("--imgsz", type=int, default=320, help="학습 사진 크기")
    args = p.parse_args()

    model = YOLO(str(HERE / "yolo11n.pt"))  # 이미 물체 찾기를 배운 작은 모델에서 시작 (처음부터보다 빠름)
    model.train(
        data=str(HERE / "dataset_bus" / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=16,
        device="cpu",
        project=str(HERE / "runs"),
        name="bus",
        exist_ok=True,
        patience=20,  # 20번 동안 나아지지 않으면 일찍 멈춤
        fliplr=0.0,  # 좌우 뒤집기 끔: 버스 칸은 항상 오른쪽(1차선 기준)에 있어서
        workers=0,  # 윈도우에서 안전하게
        verbose=False,
    )
    best = HERE / "runs" / "bus" / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=str(HERE / "dataset_bus" / "data.yaml"), imgsz=args.imgsz, device="cpu",
                                  workers=0, verbose=False)
    print(f"\n검증 결과: mAP50 = {metrics.box.map50:.3f}, 정밀도 = {metrics.box.mp:.3f}, 재현율 = {metrics.box.mr:.3f}")
    out = YOLO(str(best)).export(format="openvino", imgsz=args.imgsz)
    print(f"OpenVINO 모델: {out}")


if __name__ == "__main__":
    main()
