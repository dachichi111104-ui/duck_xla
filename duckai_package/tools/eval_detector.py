"""Đo mAP của mô hình thân/chân trên tập val/test và thử các cách cải thiện KHÔNG cần train lại.

Chạy (cần dataset YOLO có file data.yaml, ví dụ tải từ Roboflow/Kaggle):

    python -m duckai_package.tools.eval_detector --data D:/duck/data.yaml --split test

In ra bảng: imgsz x TTA -> P, R, mAP50, mAP50-95 và AP50 từng lớp (than / chan), cùng ngưỡng conf cho
F1 lớn nhất (dùng để chọn conf vận hành thay vì chọn tay 0.30).

Lưu ý quan trọng về mAP: Ultralytics tính mAP ở conf=0.001 nên ngưỡng conf KHÔNG ảnh hưởng mAP;
chỉ ảnh hưởng Precision/Recall hiển thị và hành vi thực tế của app.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _per_class_ap50(metrics, names: dict[int, str]) -> dict[str, float]:
    out = {}
    for i, c in enumerate(metrics.box.ap_class_index):
        out[names[int(c)]] = float(metrics.box.ap50[i])
    return out


def _best_f1_conf(metrics) -> tuple[float, float]:
    """(conf, F1) tại đỉnh đường cong F1 trung bình các lớp."""
    import numpy as np

    f1 = np.asarray(metrics.box.f1_curve)  # (n_cls, 1000)
    px = np.asarray(metrics.box.px)
    mean = f1.mean(axis=0)
    k = int(mean.argmax())
    return float(px[k]), float(mean[k])


def evaluate(weights: str, data: str, split: str, sizes: list[int], tta: list[bool], device: str, iou: float):
    from ultralytics import YOLO

    model = YOLO(weights)
    rows = []
    for imgsz in sizes:
        for aug in tta:
            m = model.val(
                data=data, split=split, imgsz=imgsz, augment=aug, conf=0.001, iou=iou,
                device=device, plots=False, verbose=False,
            )
            conf_best, f1_best = _best_f1_conf(m)
            rows.append({
                "imgsz": imgsz, "tta": aug,
                "P": float(m.box.mp), "R": float(m.box.mr),
                "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                "AP50": _per_class_ap50(m, model.names),
                "best_conf": conf_best, "best_f1": f1_best,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(Path(__file__).resolve().parents[1] / "best.pt"))
    ap.add_argument("--data", required=True, help="data.yaml của dataset YOLO")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 800, 960])
    ap.add_argument("--device", default="")
    ap.add_argument("--iou", type=float, default=0.7, help="ngưỡng IoU của NMS")
    ap.add_argument("--no-tta", action="store_true", help="bỏ lượt thử augment=True (TTA)")
    a = ap.parse_args()

    rows = evaluate(a.weights, a.data, a.split, a.imgsz, [False] if a.no_tta else [False, True], a.device, a.iou)
    print(f"{'imgsz':>6} {'TTA':>5} {'P':>6} {'R':>6} {'mAP50':>7} {'mAP50-95':>9}  AP50 theo lớp   conf@F1max")
    for r in rows:
        ap_txt = ", ".join(f"{k}={v:.3f}" for k, v in r["AP50"].items())
        print(f"{r['imgsz']:>6} {str(r['tta']):>5} {r['P']:.3f} {r['R']:.3f} {r['mAP50']:7.3f} {r['mAP50-95']:9.3f}  "
              f"{ap_txt}   {r['best_conf']:.2f} (F1={r['best_f1']:.3f})")


if __name__ == "__main__":
    main()
