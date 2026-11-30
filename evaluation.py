"""
Đánh giá khối phân tích hành vi bằng MA TRẬN NHẦM LẪN 2x2 (Khỏe mạnh / Bất thường).

Đơn vị đánh giá là CLIP VIDEO: mỗi clip được gán sẵn 1 nhãn thực tế bằng cách đặt vào
thư mục con tương ứng của thư mục dữ liệu đánh giá:

    du_lieu_danh_gia/
        binh_thuong/   (hoặc: khoe_manh, normal)      -> nhãn thực tế 0 = Khỏe mạnh
            clip_01.mp4 ...
        lat_ngua/      (hoặc: bat_thuong, abnormal)   -> nhãn thực tế 1 = Bất thường
            clip_07.mp4 ...

Dự đoán của hệ thống cho 1 clip: chạy DuckCVDetector qua toàn bộ clip (đúng pipeline
YOLOv8n -> BoT-SORT -> quy tắc hình học -> bộ đếm thời gian như khi xem trên giao diện).
Clip được dự đoán "Bất thường" nếu có ít nhất 1 cá thể đạt mức cảnh báo đã chọn
(mặc định: LẬT NGỬA NGUY CẤP, tức thời gian tích lũy >= alert_sec).

Module không phụ thuộc PyQt để có thể chạy độc lập từ dòng lệnh:
    python evaluation.py <thu_muc_du_lieu> [--stride 1] [--level ALERT]
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

LABEL_NAMES = {0: "Khỏe mạnh", 1: "Bất thường"}

# Tên thư mục con được chấp nhận cho từng nhãn (không phân biệt hoa thường)
LABEL_ALIASES = {
    0: {"binh_thuong", "binhthuong", "khoe_manh", "khoemanh", "normal", "healthy", "0"},
    1: {"lat_ngua", "latngua", "bat_thuong", "batthuong", "abnormal", "flipped", "1"},
}

# Mức trạng thái được tính là "Bất thường" khi dự đoán
LEVEL_ORDER = {"NORMAL": 0, "SUSPECT": 1, "ALERT": 2}


@dataclass
class ClipResult:
    path: Path
    true_label: int
    pred_label: int = 0
    first_alert_sec: float | None = None
    max_inv_sec: float = 0.0
    frames_processed: int = 0
    duration_sec: float = 0.0
    error: str = ""

    @property
    def outcome(self) -> str:
        if self.error:
            return "LỖI"
        if self.true_label == 1:
            return "TP" if self.pred_label == 1 else "FN"
        return "FP" if self.pred_label == 1 else "TN"

    @property
    def correct(self) -> bool:
        return not self.error and self.true_label == self.pred_label


@dataclass
class ConfusionResult:
    tn: int = 0
    fp: int = 0
    fn: int = 0
    tp: int = 0
    metrics: dict = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.tn + self.fp + self.fn + self.tp


def label_from_folder(name: str) -> int | None:
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    for label, aliases in LABEL_ALIASES.items():
        if key in aliases:
            return label
    return None


def collect_clips(root: str | Path) -> list[tuple[Path, int]]:
    """Duyệt thư mục dữ liệu, trả về danh sách (đường dẫn clip, nhãn thực tế)."""
    root = Path(root)
    clips: list[tuple[Path, int]] = []
    if not root.is_dir():
        return clips
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        label = label_from_folder(sub.name)
        if label is None:
            continue
        for f in sorted(sub.rglob("*")):
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS and not f.name.startswith("_annotated_"):
                clips.append((f, label))
    return clips


def predict_clip(
    detector,
    path: str | Path,
    true_label: int,
    stride: int = 1,
    positive_level: str = "ALERT",
    progress_cb: Callable[[float], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> ClipResult:
    """Chạy pipeline trên 1 clip và trả về kết quả dự đoán mức clip.

    stride > 1: chỉ xử lý 1 khung sau mỗi `stride` khung; FPS truyền vào bộ phát hiện được chia
    tương ứng để bộ đếm thời gian tích lũy vẫn tính đúng theo giây thực của video.
    """
    path = Path(path)
    res = ClipResult(path=path, true_label=true_label)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        res.error = "Không mở được video"
        return res

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 1000:  # tệp lỗi có thể trả về 0, -1 hoặc NaN
        fps = 25.0
    total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    res.duration_sec = total / fps if fps > 0 else 0.0
    stride = max(1, int(stride))
    eff_fps = fps / stride
    threshold = LEVEL_ORDER.get(positive_level, 2)

    detector.reset()
    frame_no = 0
    proc_idx = 0
    try:
        while True:
            if should_stop is not None and should_stop():
                res.error = "Đã dừng"
                break
            ok = cap.grab()
            if not ok:
                break
            if frame_no % stride == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                _, stats = detector.process_frame(frame, frame_idx=proc_idx, fps=eff_fps)
                proc_idx += 1
                for tr in stats.get("tracks", []):
                    res.max_inv_sec = max(res.max_inv_sec, float(tr.get("inv_sec", 0.0)))
                    if LEVEL_ORDER.get(tr.get("level", "NORMAL"), 0) >= threshold:
                        res.pred_label = 1
                        if res.first_alert_sec is None:
                            res.first_alert_sec = round(frame_no / fps, 2)
                if progress_cb is not None and total > 0:
                    progress_cb(min(1.0, frame_no / total))
            frame_no += 1
    except Exception as e:  # 1 clip lỗi không được làm hỏng cả đợt đánh giá
        res.error = f"Lỗi xử lý: {e}"
    finally:
        cap.release()
    res.frames_processed = proc_idx
    if proc_idx == 0 and not res.error:
        # Không đọc được khung nào thì không được tính là dự đoán "Khỏe mạnh"
        res.error = "Không đọc được khung hình nào"
    return res


def confusion_matrix(results: list[ClipResult]) -> ConfusionResult:
    cm = ConfusionResult()
    for r in results:
        if r.error:
            continue
        if r.true_label == 1 and r.pred_label == 1:
            cm.tp += 1
        elif r.true_label == 1:
            cm.fn += 1
        elif r.pred_label == 1:
            cm.fp += 1
        else:
            cm.tn += 1
    cm.metrics = compute_metrics(cm)
    return cm


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def compute_metrics(cm: ConfusionResult) -> dict:
    precision = _div(cm.tp, cm.tp + cm.fp)
    recall = _div(cm.tp, cm.tp + cm.fn)
    return {
        "accuracy": _div(cm.tp + cm.tn, cm.total),
        "precision": precision,
        "recall": recall,
        "specificity": _div(cm.tn, cm.tn + cm.fp),
        "f1": _div(2 * precision * recall, precision + recall),
    }


def save_csv(results: list[ClipResult], cm: ConfusionResult, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["clip", "nhan_thuc_te", "du_doan", "ket_qua", "canh_bao_dau_tien_s",
                    "thoi_gian_ngua_lon_nhat_s", "so_khung_xu_ly", "thoi_luong_s", "loi"])
        for r in results:
            w.writerow([r.path.name, LABEL_NAMES[r.true_label], "" if r.error else LABEL_NAMES[r.pred_label], r.outcome,
                        "" if r.first_alert_sec is None else r.first_alert_sec,
                        round(r.max_inv_sec, 2), r.frames_processed, round(r.duration_sec, 2), r.error])
        w.writerow([])
        w.writerow(["TN", cm.tn, "FP", cm.fp, "FN", cm.fn, "TP", cm.tp])
        for k, v in cm.metrics.items():
            w.writerow([k, round(v, 4)])
    return out_path


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    # Chuyển hướng ra tệp/pipe trên Windows dùng cp1252, in tiếng Việt sẽ bị UnicodeEncodeError
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bootstrap import ROOT_DIR as root_dir
    from duck_cv_project.detector import DuckCVDetector

    ap = argparse.ArgumentParser(description="Ma trận nhầm lẫn 2x2 cho khối phân tích hành vi lật ngửa")
    ap.add_argument("data_dir")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--level", choices=["ALERT", "SUSPECT"], default="ALERT")
    ap.add_argument("--csv", default=str(root_dir / "ket_qua_danh_gia" / "ket_qua_ma_tran_nham_lan.csv"))
    args = ap.parse_args(argv)

    model_path = Path(__file__).resolve().parent / "models" / "best.pt"
    if not model_path.exists():
        model_path = root_dir / "duckai_package" / "best.pt"
    det = DuckCVDetector(model_path, root_dir / "duckai_package" / "configs" / "duck_botsort.yaml",
                         conf_thresh=0.30, suspect_sec=1.0, alert_sec=2.5)
    clips = collect_clips(args.data_dir)
    if not clips:
        print("Không tìm thấy clip. Cần các thư mục con binh_thuong/ và lat_ngua/ chứa video.")
        return 1
    results = []
    for i, (p, lab) in enumerate(clips, 1):
        t0 = time.time()
        r = predict_clip(det, p, lab, stride=args.stride, positive_level=args.level)
        results.append(r)
        print(f"[{i}/{len(clips)}] {p.name}: thực tế={LABEL_NAMES[lab]} dự đoán={'—' if r.error else LABEL_NAMES[r.pred_label]} "
              f"({r.outcome}) {time.time() - t0:.1f}s {r.error}")
    cm = confusion_matrix(results)
    print(f"\n                 Dự đoán Khỏe mạnh   Dự đoán Bất thường")
    print(f"Thực tế Khỏe mạnh      TN = {cm.tn:<10d}  FP = {cm.fp}")
    print(f"Thực tế Bất thường     FN = {cm.fn:<10d}  TP = {cm.tp}")
    for k, v in cm.metrics.items():
        print(f"{k:12s}: {v:.4f}")
    print("Đã lưu:", save_csv(results, cm, args.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
