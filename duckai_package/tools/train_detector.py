"""Huấn luyện lại mô hình thân/chân vịt (YOLOv8) với công thức cải tiến, chạy được trên Kaggle/Colab/máy có GPU.

    python -m duckai_package.tools.train_detector --data /kaggle/working/data.yaml --preset v2 --seed 0

Hai preset:

* ``baseline`` - tái hiện đúng ``train_args`` trong best.pt hiện tại (YOLOv8n, imgsz 640, SGD, flipud=0)
  để so sánh công bằng.
* ``v2``       - công thức cải tiến, mỗi thay đổi có lý do (đều cần ABLATION trên val trước khi nêu là "tốt hơn"):

  - ``imgsz 960`` : chân vịt nhỏ, mảnh; ở 640 chỉ còn vài pixel bề ngang. Đây là nguyên nhân chính khiến
    AP lớp chan (72.8%) thấp hơn lớp than (77.5%).
  - ``yolov8s``   : nano chỉ 3M tham số; bản s (11M) thường tăng vài điểm mAP trên bài toán vật nhỏ.
  - ``flipud 0.5, degrees 10``: mô hình CHỈ phát hiện bộ phận (than/chan), "lật ngửa" do luật hình học quyết định,
    nên lật dọc ảnh không tạo nhãn sai cho bộ phận. Nó giúp mô hình thấy vịt/chân ở đủ hướng (ngang, dọc, ngược)
    như ngoài chuồng. (Giả thuyết cần kiểm chứng bằng ablation - ghi chú cũ cho rằng flipud tạo nhãn sai
    chỉ đúng nếu có lớp "lật ngửa".)
  - ``mixup 0.1, erasing 0.4``: giảm học thuộc (val box_loss của bản hiện tại tăng từ epoch 14).
  - ``AdamW lr0=0.001, patience 40, epochs 150``: dữ liệu nhỏ, tinh chỉnh nhẹ ổn định hơn SGD lr 0.01.
  - ``close_mosaic 15``: nhiều epoch cuối ổn định box hơn.

Hai việc quan trọng hơn mọi siêu tham số (làm ở dữ liệu, không nằm trong script này):
  1. Chia train/val/test THEO VIDEO (không theo ảnh) để mAP phản ánh khả năng tổng quát hóa thật.
  2. Thống nhất quy ước gán nhãn chân (1 box/chân hay 1 box/cặp chân) và rà lại nhãn sai/lệch.
"""
from __future__ import annotations

import argparse

PRESETS: dict[str, dict] = {
    "baseline": dict(
        model="yolov8n.pt", imgsz=640, epochs=100, patience=20, batch=16, optimizer="SGD", lr0=0.01, lrf=0.001,
        cos_lr=True, close_mosaic=10, flipud=0.0, fliplr=0.5, degrees=0.0, scale=0.5, translate=0.1,
        mosaic=1.0, mixup=0.0, erasing=0.4,
    ),
    "v2": dict(
        model="yolov8s.pt", imgsz=960, epochs=150, patience=40, batch=8, optimizer="AdamW", lr0=0.001, lrf=0.01,
        cos_lr=True, close_mosaic=15, flipud=0.5, fliplr=0.5, degrees=10.0, scale=0.5, translate=0.1,
        mosaic=1.0, mixup=0.1, erasing=0.4,
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data.yaml (names: 0 chan, 1 than)")
    ap.add_argument("--preset", choices=list(PRESETS), default="v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None, help="ghi đè weights khởi tạo (mặc định theo preset)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default="")
    ap.add_argument("--project", default="runs_train")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    from ultralytics import YOLO

    cfg = dict(PRESETS[a.preset])
    for key in ("model", "epochs", "imgsz", "batch"):
        v = getattr(a, key)
        if v is not None:
            cfg[key] = v
    model_path = cfg.pop("model")

    model = YOLO(model_path)
    model.train(
        data=a.data, seed=a.seed, device=a.device, project=a.project,
        name=a.name or f"{a.preset}_s{a.seed}", exist_ok=True, deterministic=True, amp=True, plots=True,
        **cfg,
    )
    # Đo trên tập test bằng best.pt vừa train (so sánh với tools/eval_detector.py)
    m = model.val(data=a.data, split="test", conf=0.001, plots=False)
    print(f"[{a.preset} seed={a.seed}] test mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f}")


if __name__ == "__main__":
    main()
