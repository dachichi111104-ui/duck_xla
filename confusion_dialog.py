"""
Hộp thoại "ĐÁNH GIÁ & MA TRẬN NHẦM LẪN" cho ứng dụng DUCKCARE AI (môn Xử lý ảnh & Thị giác máy tính).

Chạy pipeline YOLOv8n + BoT-SORT + quy tắc hình học - thời gian trên một tập clip đã gán nhãn
(thư mục con binh_thuong/ và lat_ngua/), sau đó lập ma trận nhầm lẫn 2x2 Khỏe mạnh / Bất thường
và tính Accuracy, Precision, Recall, Specificity, F1. Việc xử lý chạy trong QThread để giao diện
không bị treo.
"""
from __future__ import annotations

import time
from pathlib import Path

import qtawesome as qta
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton, QFileDialog, QFrame,
    QComboBox, QProgressBar, QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QWidget,
)

from duck_cv_project.evaluation import (
    LABEL_NAMES, ClipResult, collect_clips, confusion_matrix, predict_clip, save_csv,
)


class EvaluationWorker(QThread):
    progress = pyqtSignal(int, int, str, float)   # clip hiện tại (1-based), tổng số clip, tên clip, % trong clip
    clip_done = pyqtSignal(object)                # ClipResult
    finished_all = pyqtSignal(list)               # list[ClipResult]
    failed = pyqtSignal(str)

    def __init__(self, clips, detector_kwargs: dict, stride: int, positive_level: str, parent=None):
        super().__init__(parent)
        self.clips = clips
        self.detector_kwargs = detector_kwargs
        self.stride = stride
        self.positive_level = positive_level
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            from duck_cv_project.detector import DuckCVDetector
            # Bộ phát hiện riêng cho luồng đánh giá: không ảnh hưởng trạng thái theo dõi của màn hình chính
            detector = DuckCVDetector(**self.detector_kwargs)
        except Exception as e:  # pragma: no cover - lỗi môi trường
            self.failed.emit(f"Không khởi tạo được mô hình: {e}")
            return
        results: list[ClipResult] = []
        n = len(self.clips)
        for i, (path, label) in enumerate(self.clips, 1):
            if self._stop:
                break
            self.progress.emit(i, n, path.name, 0.0)
            r = predict_clip(
                detector, path, label, stride=self.stride, positive_level=self.positive_level,
                progress_cb=lambda f, i=i, name=path.name: self.progress.emit(i, n, name, f),
                should_stop=lambda: self._stop,
            )
            results.append(r)
            self.clip_done.emit(r)
        self.finished_all.emit(results)


class ConfusionMatrixDialog(QDialog):
    COLS = ["STT", "Tên clip", "Nhãn thực tế", "Dự đoán", "Kết quả", "Cảnh báo đầu tiên", "Thời gian ngửa lớn nhất"]

    def __init__(self, detector_kwargs: dict, default_dir: Path, out_dir: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ĐÁNH GIÁ & MA TRẬN NHẦM LẪN — Khối phân tích hành vi lật ngửa")
        self.resize(1080, 760)
        self.detector_kwargs = detector_kwargs
        self.data_dir: Path | None = None
        self.default_dir = default_dir
        self.out_dir = out_dir
        self.clips: list = []
        self.results: list[ClipResult] = []
        self.worker: EvaluationWorker | None = None
        self.t_start = 0.0
        self._build_ui()
        self._apply_style()
        self._update_matrix(None)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Hàng 1: chọn dữ liệu & tham số
        bar = QFrame(); bar.setObjectName("Card")
        bl = QHBoxLayout(bar); bl.setContentsMargins(12, 10, 12, 10); bl.setSpacing(10)
        self.btn_dir = QPushButton("  Chọn thư mục dữ liệu đánh giá...")
        self.btn_dir.setIcon(qta.icon("fa5s.folder-open", color="#FFFFFF"))
        self.btn_dir.setObjectName("BtnPrimary")
        self.btn_dir.clicked.connect(self._choose_dir)
        bl.addWidget(self.btn_dir)
        self.lbl_dir = QLabel("Chưa chọn thư mục. Cấu trúc: <b>binh_thuong/</b> và <b>lat_ngua/</b> chứa các clip video.")
        self.lbl_dir.setObjectName("Muted")
        bl.addWidget(self.lbl_dir, 1)

        bl.addWidget(QLabel("Tiêu chí dự đoán:"))
        self.cmb_level = QComboBox()
        self.cmb_level.addItem("Cảnh báo đỏ (≥ ngưỡng nguy cấp)", "ALERT")
        self.cmb_level.addItem("Nghi vấn trở lên (≥ ngưỡng nghi vấn)", "SUSPECT")
        bl.addWidget(self.cmb_level)
        bl.addWidget(QLabel("Xử lý khung:"))
        self.cmb_stride = QComboBox()
        self.cmb_stride.addItem("Mọi khung hình (chuẩn)", 1)
        self.cmb_stride.addItem("1/2 khung hình (nhanh)", 2)
        self.cmb_stride.addItem("1/3 khung hình (rất nhanh)", 3)
        bl.addWidget(self.cmb_stride)
        root.addWidget(bar)

        # Hàng 2: nút chạy + tiến trình
        run = QHBoxLayout(); run.setSpacing(10)
        self.btn_run = QPushButton("  Bắt đầu đánh giá")
        self.btn_run.setIcon(qta.icon("fa5s.play", color="#FFFFFF"))
        self.btn_run.setObjectName("BtnPrimary")
        self.btn_run.clicked.connect(self._start)
        self.btn_stop = QPushButton("  Dừng")
        self.btn_stop.setIcon(qta.icon("fa5s.stop", color="#B91C1C"))
        self.btn_stop.setObjectName("BtnDanger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop)
        self.progress = QProgressBar(); self.progress.setRange(0, 1000); self.progress.setValue(0)
        self.lbl_prog = QLabel("Sẵn sàng"); self.lbl_prog.setObjectName("Muted")
        run.addWidget(self.btn_run); run.addWidget(self.btn_stop); run.addWidget(self.progress, 1); run.addWidget(self.lbl_prog)
        root.addLayout(run)

        # Hàng 3: ma trận + chỉ số | bảng kết quả từng clip
        mid = QHBoxLayout(); mid.setSpacing(12)
        left = QFrame(); left.setObjectName("Card")
        ll = QVBoxLayout(left); ll.setContentsMargins(14, 12, 14, 12); ll.setSpacing(8)
        t = QLabel("MA TRẬN NHẦM LẪN 2x2 (MỨC CLIP VIDEO)"); t.setObjectName("Title")
        ll.addWidget(t)
        self.matrix_widget = QWidget()
        g = QGridLayout(self.matrix_widget); g.setSpacing(6); g.setContentsMargins(0, 0, 0, 0)
        g.addWidget(self._axis("Thực tế \\ Dự đoán", True), 0, 0)
        g.addWidget(self._axis("Khỏe mạnh"), 0, 1)
        g.addWidget(self._axis("Bất thường"), 0, 2)
        g.addWidget(self._axis("Khỏe mạnh"), 1, 0)
        g.addWidget(self._axis("Bất thường"), 2, 0)
        self.cell = {}
        for key, r, c in (("tn", 1, 1), ("fp", 1, 2), ("fn", 2, 1), ("tp", 2, 2)):
            lab = QLabel(); lab.setAlignment(Qt.AlignmentFlag.AlignCenter); lab.setMinimumSize(150, 92)
            g.addWidget(lab, r, c); self.cell[key] = lab
        ll.addWidget(self.matrix_widget)
        self.lbl_metrics = QLabel(); self.lbl_metrics.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_metrics.setObjectName("Metrics")
        ll.addWidget(self.lbl_metrics)
        ll.addStretch()
        mid.addWidget(left, 4)

        right = QFrame(); right.setObjectName("Card")
        rl = QVBoxLayout(right); rl.setContentsMargins(14, 12, 14, 12); rl.setSpacing(8)
        t2 = QLabel("KẾT QUẢ TỪNG CLIP"); t2.setObjectName("Title")
        rl.addWidget(t2)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        hv = self.table.horizontalHeader()
        hv.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hv.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        rl.addWidget(self.table, 1)
        mid.addWidget(right, 6)
        root.addLayout(mid, 1)

        # Hàng 4: xuất kết quả
        foot = QHBoxLayout(); foot.addStretch()
        self.btn_csv = QPushButton("  Xuất CSV")
        self.btn_csv.setIcon(qta.icon("fa5s.file-csv", color="#1E293B"))
        self.btn_png = QPushButton("  Lưu ảnh ma trận")
        self.btn_png.setIcon(qta.icon("fa5s.image", color="#1E293B"))
        for b in (self.btn_csv, self.btn_png):
            b.setObjectName("BtnSecondary"); b.setEnabled(False); foot.addWidget(b)
        self.btn_csv.clicked.connect(self._export_csv)
        self.btn_png.clicked.connect(self._export_png)
        btn_close = QPushButton("Đóng"); btn_close.setObjectName("BtnSecondary"); btn_close.clicked.connect(self.close)
        foot.addWidget(btn_close)
        root.addLayout(foot)

    def _axis(self, text: str, corner: bool = False) -> QLabel:
        lab = QLabel(text)
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lab.setObjectName("AxisCorner" if corner else "Axis")
        lab.setMinimumHeight(34)
        return lab

    def _apply_style(self):
        self.setStyleSheet("""
            QDialog { background-color: #F8FAFC; font-family: "Segoe UI", "Arial"; font-size: 12px; color: #1E293B; }
            #Card { background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; }
            #Title { font-size: 13px; font-weight: 800; color: #0F5132; }
            #Muted { color: #64748B; }
            #Axis { background-color: #F1F5F9; border: 1px solid #E2E8F0; border-radius: 6px; font-weight: 700; padding: 4px 8px; }
            #AxisCorner { color: #64748B; font-style: italic; padding: 4px 8px; }
            #Metrics { font-size: 12px; padding-top: 6px; }
            #BtnPrimary { background-color: #16A34A; color: white; font-weight: 700; border: none; border-radius: 8px; padding: 8px 14px; }
            #BtnPrimary:hover { background-color: #15803D; }
            #BtnPrimary:disabled { background-color: #94A3B8; }
            #BtnDanger { background-color: #FEE2E2; color: #B91C1C; font-weight: 700; border: 1px solid #FCA5A5; border-radius: 8px; padding: 8px 14px; }
            #BtnDanger:disabled { color: #94A3B8; background-color: #F1F5F9; border-color: #E2E8F0; }
            #BtnSecondary { background-color: #F1F5F9; color: #1E293B; font-weight: 700; border: 1px solid #CBD5E1; border-radius: 8px; padding: 7px 14px; }
            #BtnSecondary:disabled { color: #94A3B8; }
            QProgressBar { border: 1px solid #CBD5E1; border-radius: 6px; background: #FFFFFF; height: 16px; text-align: center; }
            QProgressBar::chunk { background-color: #22C55E; border-radius: 5px; }
            QTableWidget { border: 1px solid #E2E8F0; gridline-color: #E2E8F0; alternate-background-color: #F8FAFC; }
            QHeaderView::section { background-color: #F1F5F9; font-weight: 700; padding: 6px; border: none; border-bottom: 1px solid #E2E8F0; }
        """)

    # ------------------------------------------------------------ actions
    def _choose_dir(self):
        start = str(self.default_dir if self.default_dir.exists() else Path.home())
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa binh_thuong/ và lat_ngua/", start)
        if d:
            self.set_data_dir(d)

    def set_data_dir(self, d: str | Path):
        self.data_dir = Path(d)
        self.clips = collect_clips(self.data_dir)
        n_pos = sum(1 for _, lab in self.clips if lab == 1)
        n_neg = len(self.clips) - n_pos
        if not self.clips:
            self.lbl_dir.setText(f"<span style='color:#B91C1C'>Không tìm thấy clip trong {self.data_dir}. "
                                 f"Cần thư mục con binh_thuong/ và lat_ngua/.</span>")
        else:
            self.lbl_dir.setText(f"<b>{self.data_dir.name}</b>: {len(self.clips)} clip "
                                 f"({n_neg} Khỏe mạnh, {n_pos} Bất thường)")

    def _start(self):
        if not self.clips:
            QMessageBox.warning(self, "Chưa có dữ liệu", "Hãy chọn thư mục có binh_thuong/ và lat_ngua/ chứa clip video.")
            return
        self.results = []
        self.table.setRowCount(0)
        self._update_matrix(None)
        self.worker = EvaluationWorker(self.clips, self.detector_kwargs, int(self.cmb_stride.currentData()),
                                       str(self.cmb_level.currentData()), self)
        self.worker.progress.connect(self._on_progress)
        self.worker.clip_done.connect(self._on_clip_done)
        self.worker.finished_all.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self._set_running(True)
        self.t_start = time.time()
        self.worker.start()

    def _stop(self):
        if self.worker is not None:
            self.worker.stop()
            self.lbl_prog.setText("Đang dừng...")

    def _set_running(self, running: bool):
        self.btn_run.setEnabled(not running)
        self.btn_dir.setEnabled(not running)
        self.cmb_level.setEnabled(not running)
        self.cmb_stride.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_csv.setEnabled(not running and bool(self.results))
        self.btn_png.setEnabled(not running and bool(self.results))

    def _on_progress(self, i: int, n: int, name: str, frac: float):
        self.progress.setValue(int(1000 * ((i - 1) + frac) / max(1, n)))
        self.lbl_prog.setText(f"Clip {i}/{n}: {name}")

    def _on_clip_done(self, r: ClipResult):
        self.results.append(r)
        self._add_row(r)
        self._update_matrix(confusion_matrix(self.results))

    def _on_finished(self, results: list):
        self._set_running(False)
        self.progress.setValue(1000 if results and len(results) == len(self.clips) else self.progress.value())
        self.lbl_prog.setText(f"Hoàn tất {len(results)}/{len(self.clips)} clip trong {time.time() - self.t_start:.0f} s")
        if self.results:
            cm = confusion_matrix(self.results)
            try:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                save_csv(self.results, cm, self.out_dir / f"ma_tran_nham_lan_{ts}.csv")
                self.matrix_widget.grab().save(str(self.out_dir / f"ma_tran_nham_lan_{ts}.png"))
                self.lbl_prog.setText(self.lbl_prog.text() + f"  •  Đã tự lưu vào {self.out_dir.name}/")
            except Exception:
                pass

    def _on_failed(self, msg: str):
        self._set_running(False)
        QMessageBox.critical(self, "Lỗi đánh giá", msg)

    def _add_row(self, r: ClipResult):
        row = self.table.rowCount()
        self.table.insertRow(row)
        vals = [str(row + 1), r.path.name, LABEL_NAMES[r.true_label],
                "—" if r.error else LABEL_NAMES[r.pred_label], r.outcome,
                "—" if r.first_alert_sec is None else f"{r.first_alert_sec:.1f} s",
                f"{r.max_inv_sec:.1f} s"]
        for c, v in enumerate(vals):
            it = QTableWidgetItem(v)
            if c != 1:
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if r.error:
                it.setToolTip(r.error)
            if c == 4:
                it.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                it.setForeground(QColor("#15803D" if r.correct else "#DC2626"))
            self.table.setItem(row, c, it)

    def _update_matrix(self, cm):
        vals = {"tn": 0, "fp": 0, "fn": 0, "tp": 0} if cm is None else {"tn": cm.tn, "fp": cm.fp, "fn": cm.fn, "tp": cm.tp}
        total = sum(vals.values())
        style = {  # đúng: xanh, sai: đỏ
            "tn": ("#DCFCE7", "#166534", "Âm tính thật (TN)"),
            "tp": ("#DCFCE7", "#166534", "Dương tính thật (TP)"),
            "fp": ("#FEE2E2", "#991B1B", "Dương tính giả (FP)"),
            "fn": ("#FEE2E2", "#991B1B", "Âm tính giả (FN)"),
        }
        for k, lab in self.cell.items():
            bg, fg, name = style[k]
            pct = f"{100 * vals[k] / total:.1f}%" if total else "–"
            lab.setText(f"<div style='font-size:26px;font-weight:800'>{vals[k]}</div>"
                        f"<div style='font-size:11px'>{name}<br>{pct}</div>")
            lab.setStyleSheet(f"background-color:{bg};color:{fg};border:1px solid #CBD5E1;border-radius:8px;")
        if cm is None or total == 0:
            self.lbl_metrics.setText("<span style='color:#64748B'>Chưa có kết quả. Chọn thư mục dữ liệu và nhấn "
                                     "<b>Bắt đầu đánh giá</b>.</span>")
            return
        m = cm.metrics
        self.lbl_metrics.setText(
            "<table cellspacing='4'>"
            f"<tr><td><b>Accuracy</b></td><td>= (TP+TN)/Tổng</td><td><b>{m['accuracy']:.1%}</b></td></tr>"
            f"<tr><td><b>Precision</b></td><td>= TP/(TP+FP)</td><td><b>{m['precision']:.1%}</b></td></tr>"
            f"<tr><td><b>Recall</b></td><td>= TP/(TP+FN)</td><td><b>{m['recall']:.1%}</b></td></tr>"
            f"<tr><td><b>Specificity</b></td><td>= TN/(TN+FP)</td><td><b>{m['specificity']:.1%}</b></td></tr>"
            f"<tr><td><b>F1-Score</b></td><td>= 2PR/(P+R)</td><td><b>{m['f1']:.1%}</b></td></tr>"
            f"<tr><td colspan='3' style='color:#64748B'>Tổng số clip hợp lệ: {total}</td></tr></table>")

    def _export_csv(self):
        if not self.results:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Lưu kết quả CSV", str(self.out_dir / "ma_tran_nham_lan.csv"), "CSV (*.csv)")
        if path:
            save_csv(self.results, confusion_matrix(self.results), path)
            QMessageBox.information(self, "Đã lưu", f"Đã lưu kết quả:\n{path}")

    def _export_png(self):
        if not self.results:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh ma trận", str(self.out_dir / "ma_tran_nham_lan.png"), "PNG (*.png)")
        if path:
            self.matrix_widget.grab().save(path)
            QMessageBox.information(self, "Đã lưu", f"Đã lưu ảnh ma trận:\n{path}")

    def reject(self):
        # Nút Đóng, nút X và phím Esc đều đi qua đây: dừng luồng đánh giá trước khi đóng
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
        super().reject()
