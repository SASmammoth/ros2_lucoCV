"""
YOLO OpenVINO 세그 추론. ~/yolo/view_det.py 의 Detector 를 옮겨 온 것.

YOLO26(NMS 없음, [x1,y1,x2,y2,score,cls,계수32])과 이전 YOLO 출력을 모두 처리.
"""
import re
from pathlib import Path

import cv2
import numpy as np


def read_meta(folder):
    text = (folder / 'metadata.yaml').read_text(encoding='utf-8')
    names = {int(i): n.strip().strip('\'"')
             for i, n in re.findall(r'^\s+(\d+):\s*(.+)$', text, re.M)}
    m = re.search(r'imgsz:\s*\n\s*-\s*(\d+)', text)
    return names, int(m.group(1)) if m else 640


class Detector:
    def __init__(self, folder, device='AUTO'):
        import openvino as ov   # 테스트에서 openvino 없이 import 할 수 있게 여기서

        folder = Path(folder).expanduser()
        if not folder.is_dir():
            raise SystemExit(f'모델 폴더 없음: {folder}')
        xml = next(folder.glob('*.xml'))
        self.names, self.size = read_meta(folder)
        core = ov.Core()
        self.model = core.compile_model(core.read_model(xml), device)
        self.nc = len(self.names)

    def __call__(self, img, conf):
        """BGR 영상 → [(class_id, score, 영상 크기의 bool 마스크)]."""
        h, w = img.shape[:2]
        s = self.size / max(h, w)
        nw, nh = round(w * s), round(h * s)
        px, py = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        res = self.model(x)
        out, proto = res[0][0], res[1][0]           # proto: [32, 160, 160]
        nm = proto.shape[0]

        if out.ndim == 2 and out.shape[1] == 6 + nm:       # YOLO26
            rows = [(r[:4], r[4], int(r[5]), r[6:]) for r in out if r[4] >= conf]
        else:                                              # 이전 YOLO: [4+nc+32, N] → NMS
            o = out.T
            scores = o[:, 4:4 + self.nc]
            cls, sc = scores.argmax(1), scores.max(1)
            keep = sc >= conf
            o, cls, sc = o[keep], cls[keep], sc[keep]
            b = [[cx - bw / 2, cy - bh / 2, bw, bh] for cx, cy, bw, bh in o[:, :4]]
            idx = np.array(cv2.dnn.NMSBoxes(b, sc.tolist(), conf, 0.5)).flatten() if b else []
            rows = [((b[i][0], b[i][1], b[i][0] + b[i][2], b[i][1] + b[i][3]),
                     sc[i], int(cls[i]), o[i, 4 + self.nc:]) for i in idx]

        dets = []
        mh, mw = proto.shape[1:]
        flat = proto.reshape(nm, -1)
        for (x1, y1, x2, y2), score, cls_id, coef in rows:
            m = (1 / (1 + np.exp(-(coef @ flat)))).reshape(mh, mw).astype(np.float32)
            m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            box = np.zeros_like(m)                       # 박스 밖은 버림
            box[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1] = 1
            mask = cv2.resize((m * box)[py:py + nh, px:px + nw], (w, h)) > 0.5
            dets.append((cls_id, float(score), mask))
        return dets
