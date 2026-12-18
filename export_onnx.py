"""학습한 버스 칸 모델을 로봇차용 ONNX 파일로 바꾸기

로봇차(도커 상자)에는 OpenVINO가 없고 onnxruntime 1.19가 있어서 ONNX로 돌립니다.
onnxruntime 1.19는 ONNX 'IR 버전' 10까지만 읽을 수 있어서, 저장할 때 버전을 낮춰 둡니다.

    python export_onnx.py
결과: models/bus_320.onnx
"""

import shutil
from pathlib import Path

import onnx
from ultralytics import YOLO

HERE = Path(__file__).parent


def main():
    best = HERE / "runs" / "bus" / "weights" / "best.pt"
    out = Path(YOLO(str(best)).export(format="onnx", imgsz=320, opset=12, simplify=False, dynamic=False))
    model = onnx.load(str(out))
    model.ir_version = 8  # 오래된 onnxruntime(로봇차 1.19)도 읽을 수 있게
    dst = HERE / "models" / "bus_320.onnx"
    dst.parent.mkdir(exist_ok=True)
    onnx.save(model, str(dst))
    print(f"저장: {dst}  (IR {model.ir_version}, opset {model.opset_import[0].version})")
    print("입력:", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])
    print("출력:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])
    shutil.os.remove(out)  # 중간 파일 정리 (models 폴더에 복사본이 있음)


if __name__ == "__main__":
    main()
