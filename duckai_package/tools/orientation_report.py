"""Báo cáo chẩn đoán luật hình học theo HƯỚNG thân vịt (ngang H / dọc V / vuông S) trên video thật.

    # 1) Thống kê: với mỗi hướng, bao nhiêu thân, bao nhiêu thân thấy chân, bao nhiêu bị báo "lật", do luật nào
    python -m duckai_package.tools.orientation_report clip1.mp4 clip2.mp4 --stride 30

    # 2) Độ nhạy theo ngưỡng conf của lớp chân (vd. 0.30 0.20 0.15)
    python -m duckai_package.tools.orientation_report clip.mp4 --leg-conf 0.30 0.20 0.15

    # 3) Precision/Recall THẬT theo hướng, nếu có nhãn điểm (xem định dạng bên dưới)
    python -m duckai_package.tools.orientation_report clip.mp4 --labels labels.csv

Nhãn điểm (CSV có tiêu đề): ``video,time_s,x,y,label``
  - ``video``  tên file (không đường dẫn), ``time_s`` giây trong video,
  - ``x,y``    tọa độ 0..1 (theo chiều rộng/cao khung) của một điểm NẰM TRONG thân con vịt cần gán nhãn,
  - ``label``  1 = vịt đang lật ngửa/bất thường, 0 = bình thường.
Mỗi nhãn được ghép với khung đã lấy mẫu gần nhất (sai lệch <= nửa bước lấy mẫu) và box thân chứa điểm đó.
Đây là đánh giá THEO KHUNG của luật hình học (chưa gồm bộ lọc thời gian), dùng để so sánh các cấu hình luật.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

try:  # chạy như module (python -m ...) hoặc import trong tests
    from .flip_geometry import FlipGeometryConfig, assign_legs_to_bodies, evaluate_flip
except ImportError:  # chạy trực tiếp file
    from flip_geometry import FlipGeometryConfig, assign_legs_to_bodies, evaluate_flip

Box = tuple[float, float, float, float]


def collect_frames(video: str, weights: str, stride: int, body_conf: float, leg_conf_min: float) -> list[dict]:
    """Chạy YOLO (predict, không tracking) mỗi ``stride`` khung; giữ box thân/chân kèm conf."""
    import cv2
    from ultralytics import YOLO

    model = YOLO(weights)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            r = model.predict(frame, conf=min(body_conf, leg_conf_min), imgsz=640, verbose=False)[0]
            bodies, legs = [], []
            for b in r.boxes:
                item = (tuple(float(v) for v in b.xyxy[0]), float(b.conf[0]))
                (bodies if model.names[int(b.cls[0])] == "than" else legs).append(item)
            frames.append({"video": Path(video).name, "time_s": idx / fps, "w": w, "h": h,
                           "bodies": [b for b in bodies if b[1] >= body_conf], "legs": legs})
        idx += 1
    cap.release()
    return frames


def _verdicts(frame: dict, leg_conf: float, cfg: FlipGeometryConfig):
    """Với mỗi thân trong khung: (box, FlipVerdict) sau khi ghép chân có conf >= leg_conf."""
    bodies = [b for b, _ in frame["bodies"]]
    legs = [l for l, c in frame["legs"] if c >= leg_conf]
    assigned = assign_legs_to_bodies(bodies, legs)
    return [(b, evaluate_flip(b, [legs[i] for i in assigned[bi]], cfg)) for bi, b in enumerate(bodies)]


def summarize(frames: list[dict], leg_conf: float = 0.30, cfg: FlipGeometryConfig | None = None) -> dict:
    """Thống kê theo hướng: n, with_legs, flipped, và số lần mỗi luật kích hoạt."""
    cfg = cfg or FlipGeometryConfig()
    stats: dict[str, Counter] = defaultdict(Counter)
    for fr in frames:
        for _box, v in _verdicts(fr, leg_conf, cfg):
            c = stats[v.orientation]
            c["n"] += 1
            c["with_legs"] += v.num_chans > 0
            c["flipped"] += v.flipped
            for r in v.reason.split("+"):
                if r:
                    c[r] += 1
    return {k: dict(v) for k, v in stats.items()}


def load_labels(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [{"video": r["video"], "time_s": float(r["time_s"]), "x": float(r["x"]),
                 "y": float(r["y"]), "label": int(r["label"])} for r in csv.DictReader(f)]


def score_points(frames: list[dict], labels: list[dict], leg_conf: float = 0.30,
                 cfg: FlipGeometryConfig | None = None, tol_s: float | None = None) -> dict:
    """TP/FP/FN/TN theo hướng thân cho các nhãn điểm. Nhãn không khớp khung/thân sẽ được đếm ở ``unmatched``."""
    cfg = cfg or FlipGeometryConfig()
    by_video: dict[str, list[dict]] = defaultdict(list)
    for fr in frames:
        by_video[fr["video"]].append(fr)
    result: dict[str, Counter] = defaultdict(Counter)
    unmatched = 0
    for lb in labels:
        cands = by_video.get(lb["video"], [])
        if not cands:
            unmatched += 1
            continue
        fr = min(cands, key=lambda f: abs(f["time_s"] - lb["time_s"]))
        step = (sorted(f["time_s"] for f in cands)[1] - min(f["time_s"] for f in cands)) if len(cands) > 1 else 1.0
        if abs(fr["time_s"] - lb["time_s"]) > (tol_s if tol_s is not None else step / 2 + 1e-6):
            unmatched += 1
            continue
        px, py = lb["x"] * fr["w"], lb["y"] * fr["h"]
        hit = [(b, v) for b, v in _verdicts(fr, leg_conf, cfg) if b[0] <= px <= b[2] and b[1] <= py <= b[3]]
        if not hit:
            unmatched += 1
            continue
        box, v = min(hit, key=lambda bv: (bv[0][2] - bv[0][0]) * (bv[0][3] - bv[0][1]))  # thân nhỏ nhất chứa điểm
        key = ("TP" if v.flipped else "FN") if lb["label"] == 1 else ("FP" if v.flipped else "TN")
        result[v.orientation][key] += 1
        result["ALL"][key] += 1
    out = {k: dict(v) for k, v in result.items()}
    for k, c in out.items():
        tp, fp, fn = c.get("TP", 0), c.get("FP", 0), c.get("FN", 0)
        c["precision"] = tp / (tp + fp) if tp + fp else None
        c["recall"] = tp / (tp + fn) if tp + fn else None
    out["unmatched"] = unmatched
    return out


def _print_summary(title: str, s: dict) -> None:
    print(f"\n== {title}")
    print(f"{'hướng':>5} {'thân':>6} {'thấy chân':>10} {'bị báo lật':>11}  luật kích hoạt")
    for o in ("H", "V", "S"):
        c = s.get(o)
        if not c:
            continue
        rules = ", ".join(f"{r}={c[r]}" for r in ("y_rule", "span", "flank", "protrude", "overlap") if c.get(r))
        print(f"{o:>5} {c['n']:>6} {c.get('with_legs', 0):>10} {c.get('flipped', 0):>11}  {rules}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--weights", default=str(Path(__file__).resolve().parents[1] / "best.pt"))
    ap.add_argument("--stride", type=int, default=15, help="lấy 1 khung mỗi N khung")
    ap.add_argument("--body-conf", type=float, default=0.30)
    ap.add_argument("--leg-conf", type=float, nargs="+", default=[0.30])
    ap.add_argument("--labels", help="CSV nhãn điểm: video,time_s,x,y,label")
    a = ap.parse_args()

    frames: list[dict] = []
    for v in a.videos:
        frames += collect_frames(v, a.weights, a.stride, a.body_conf, min(a.leg_conf))
    for lc in a.leg_conf:
        for v in a.videos:
            _print_summary(f"{Path(v).name} (leg_conf={lc})", summarize([f for f in frames if f["video"] == Path(v).name], lc))
    if a.labels:
        for lc in a.leg_conf:
            sc = score_points(frames, load_labels(a.labels), lc)
            print(f"\n== Chấm theo nhãn điểm (leg_conf={lc}), không khớp: {sc.pop('unmatched')}")
            for k, c in sorted(sc.items()):
                p, r = c.get("precision"), c.get("recall")
                print(f"{k:>4}: TP={c.get('TP', 0)} FP={c.get('FP', 0)} FN={c.get('FN', 0)} TN={c.get('TN', 0)}  "
                      f"P={'n/a' if p is None else f'{p:.2f}'} R={'n/a' if r is None else f'{r:.2f}'}")


if __name__ == "__main__":
    main()
