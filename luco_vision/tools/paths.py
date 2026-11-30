"""모델 경로를 한 곳에서 관리.

노트북·공용 PC 모두 GitHub Release의 luco_model.zip을 ~/luco_ws 에 풀면 아래 구조가 됨:
    ~/luco_ws/model/
        seg_openvino_model/      세그: 0 Concentric_Cs / 1 rot_motion / 2 qr
        hazmat_openvino_model/   하즈맷 detect (15 클래스)
        box_openvino_model/      세그: 0 supply_box / 1 victim_box
        wechat/                  WeChat QR (detect/sr .prototxt + .caffemodel)

다른 곳에 두려면 환경변수 LUCO_MODEL_DIR로 폴더를 바꾸거나, 스크립트 옵션(--weights 등)으로 직접 지정.
"""
import os
from pathlib import Path

MODEL_DIR = Path(os.environ.get("LUCO_MODEL_DIR", "~/luco_ws/model")).expanduser()

SEG_WEIGHTS = MODEL_DIR / "seg_openvino_model"
HAZMAT_WEIGHTS = MODEL_DIR / "hazmat_openvino_model"
BOX_WEIGHTS = MODEL_DIR / "box_openvino_model"
WECHAT_DIR = MODEL_DIR / "wechat"

RELEASE_URL = "https://github.com/SASmammoth/ros2_lucoCV/releases/latest"


def check_model(path):
    """모델 경로가 없으면 받는 방법을 알려주고 종료.
    (없는 경로를 그대로 YOLO()에 넘기면 Ultralytics가 엉뚱한 파일을 내려받으려고 함)"""
    p = Path(path).expanduser()
    if not p.exists():
        raise SystemExit(
            f"모델 없음: {p}\n"
            f"  → {RELEASE_URL} 에서 luco_model.zip을 받아 ~/luco_ws 에 풀기\n"
            f"     (unzip luco_model.zip -d ~/luco_ws)"
        )
    return str(p)
