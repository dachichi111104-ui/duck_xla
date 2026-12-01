"""
Trang "MA TRẬN NHẦM LẪN" cho ứng dụng DUCKCARE AI.

Ma trận được tính từ chính các video đã chạy phân tích ở màn hình chính (lịch sử test), không phải chọn
lại video. Nhãn thực tế tự suy ra nếu video nằm trong thư mục binh_thuong/ hoặc lat_ngua/; video khác thì
gán nhãn ngay trong bảng. Chỉ các video đã có nhãn mới được tính vào ma trận 2x2 Khỏe mạnh / Bất thường
và các chỉ số Accuracy, Precision, Recall, Specificity, F1.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import qtawesome as qta
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton, QFileDialog, QFrame,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QWidget,
)

from duck_cv_project.evaluation import LABEL_NAMES, ClipResult, confusion_matrix


class ConfusionMatrixDialog(QDialog):
    COLS = ["STT", "Video đã test", "Nhãn thực tế", "Dự đoán", "Kết quả", "Cảnh báo đầu",
            "Ngửa lớn nhất", "Thời điểm test"]

    def __init__(self, history, out_dir: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("MA TRẬN NHẦM LẪN — Các video đã chạy phân tích")
        self.resize(1000, 520)
        self.setMinimumSize(900, 460)
        self.history = history
        self.out_dir = Path(out_dir)
        self.results: list[ClipResult] = []
        self._build_ui()
        self._apply_style()
        self.refresh()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        top = QHBoxLayout()
        btn_back = QPushButton("  Quay lại")
        btn_back.setIcon(qta.icon("fa5s.arrow-left", color="#1E293B"))
        btn_back.setObjectName("BtnSecondary")
        btn_back.clicked.connect(self.close)
        top.addWidget(btn_back)
        note = QLabel("Tính từ các video đã phân tích hết. Dự đoán Bất thường = có cảnh báo đỏ. "
                      "Video chưa có nhãn: chọn Nhãn thực tế trong bảng.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        top.addWidget(note, 1)
        root.addLayout(top)

        mid = QHBoxLayout(); mid.setSpacing(12)
        left = QFrame(); left.setObjectName("Card")
        ll = QVBoxLayout(left); ll.setContentsMargins(10, 8, 10, 8); ll.setSpacing(6)
        t = QLabel("MA TRẬN NHẦM LẪN 2x2 (MỨC VIDEO)"); t.setObjectName("Title")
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
            lab = QLabel(); lab.setAlignment(Qt.AlignmentFlag.AlignCenter); lab.setMinimumSize(90, 60)
            g.addWidget(lab, r, c); self.cell[key] = lab
        ll.addWidget(self.matrix_widget)
        self.lbl_metrics = QLabel(); self.lbl_metrics.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_metrics.setObjectName("Metrics")
        ll.addWidget(self.lbl_metrics)
        ll.addStretch()
        mid.addWidget(left, 2)

        right = QFrame(); right.setObjectName("Card")
        rl = QVBoxLayout(right); rl.setContentsMargins(10, 8, 10, 8); rl.setSpacing(6)
        t2 = QLabel("CÁC VIDEO ĐÃ TEST"); t2.setObjectName("Title")
        rl.addWidget(t2)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        hv = self.table.horizontalHeader()
        hv.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hv.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnHidden(0, True)   # STT và thời điểm test ẩn cho gọn (thời điểm xem ở tooltip)
        self.table.setColumnHidden(7, True)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rl.addWidget(self.table, 1)
        mid.addWidget(right, 3)
        root.addLayout(mid, 1)

        foot = QHBoxLayout()
        self.btn_clear = QPushButton("  Xóa lịch sử")
        self.btn_clear.setIcon(qta.icon("fa5s.trash", color="#B91C1C"))
        self.btn_clear.setObjectName("BtnDanger")
        self.btn_clear.clicked.connect(self._clear_history)
        foot.addWidget(self.btn_clear)
        foot.addStretch()
        self.btn_csv = QPushButton("  Xuất CSV")
        self.btn_csv.setIcon(qta.icon("fa5s.file-csv", color="#1E293B"))
        self.btn_png = QPushButton("  Lưu ảnh ma trận")
        self.btn_png.setIcon(qta.icon("fa5s.image", color="#1E293B"))
        for b in (self.btn_csv, self.btn_png):
            b.setObjectName("BtnSecondary"); foot.addWidget(b)
        self.btn_csv.clicked.connect(self._export_csv)
        self.btn_png.clicked.connect(self._export_png)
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
            #Metrics { font-size: 11px; padding-top: 2px; }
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
    def refresh(self):
        """Nạp lại bảng và ma trận từ lịch sử test."""
        self.history.load()
        self.results = []
        self.table.setRowCount(0)
        recs = sorted(self.history.records, key=lambda r: r.tested_at)
        for rec in recs:
            row = self.table.rowCount()
            self.table.insertRow(row)
            cr = None
            if rec.true_label is not None:
                cr = ClipResult(path=Path(rec.path), true_label=rec.true_label, pred_label=rec.pred_label)
                self.results.append(cr)
            pred_txt = LABEL_NAMES[rec.pred_label]
            vals = {0: str(row + 1), 1: rec.name, 3: pred_txt,
                    4: cr.outcome if cr else "—",
                    5: "—" if rec.first_alert_sec is None else f"{rec.first_alert_sec:.1f} s",
                    6: f"{rec.max_inv_sec:.1f} s", 7: rec.tested_at}
            for c, v in vals.items():
                it = QTableWidgetItem(v)
                if c != 1:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c == 1:
                    it.setToolTip(f"{rec.path}\nTest lúc {rec.tested_at}")
                if c == 4 and cr:
                    it.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                    it.setForeground(QColor("#15803D" if cr.correct else "#DC2626"))
                self.table.setItem(row, c, it)
            combo = QComboBox()
            combo.addItem("Chưa gán nhãn", None)
            combo.addItem(LABEL_NAMES[0], 0)
            combo.addItem(LABEL_NAMES[1], 1)
            combo.setCurrentIndex(0 if rec.true_label is None else rec.true_label + 1)
            combo.currentIndexChanged.connect(lambda _i, p=rec.path, cb=combo: self._on_label_changed(p, cb))
            self.table.setCellWidget(row, 2, combo)
        self._update_matrix(confusion_matrix(self.results) if self.results else None)
        has = bool(self.results)
        self.btn_csv.setEnabled(has)
        self.btn_png.setEnabled(has)
        self.btn_clear.setEnabled(bool(recs))

    def _on_label_changed(self, path: str, combo: QComboBox):
        self.history.set_label(path, combo.currentData())
        self.refresh()

    def _clear_history(self):
        if QMessageBox.question(self, "Xóa lịch sử", "Xóa toàn bộ lịch sử các video đã test?") \
                == QMessageBox.StandardButton.Yes:
            self.history.clear()
            self.refresh()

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
            lab.setText(f"<div style='font-size:20px;font-weight:800'>{vals[k]}</div>"
                        f"<div style='font-size:11px'>{name}<br>{pct}</div>")
            lab.setStyleSheet(f"background-color:{bg};color:{fg};border:1px solid #CBD5E1;border-radius:8px;")
        if cm is None or total == 0:
            self.lbl_metrics.setText("<span style='color:#64748B'>Chưa có video nào được test và gán nhãn. Hãy chạy phân tích video ở màn hình chính, "
                                     "rồi gán <b>Nhãn thực tế</b> trong bảng.</span>")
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
        if not path:
            return
        cm = confusion_matrix(self.results)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["video", "nhan_thuc_te", "du_doan", "ket_qua", "canh_bao_dau_tien_s",
                        "thoi_gian_ngua_lon_nhat_s", "thoi_diem_test"])
            for r in self.history.records:
                if r.true_label is None:
                    continue
                res = ClipResult(path=Path(r.path), true_label=r.true_label, pred_label=r.pred_label)
                w.writerow([r.name, LABEL_NAMES[r.true_label], LABEL_NAMES[r.pred_label], res.outcome,
                            "" if r.first_alert_sec is None else r.first_alert_sec, r.max_inv_sec, r.tested_at])
            w.writerow([])
            w.writerow(["TN", cm.tn, "FP", cm.fp, "FN", cm.fn, "TP", cm.tp])
            for k, v in cm.metrics.items():
                w.writerow([k, round(v, 4)])
        QMessageBox.information(self, "Đã lưu", f"Đã lưu kết quả:\n{path}")

    def _export_png(self):
        if not self.results:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        default = self.out_dir / f"ma_tran_nham_lan_{time.strftime('%Y%m%d_%H%M%S')}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh ma trận", str(default), "PNG (*.png)")
        if path:
            self.matrix_widget.grab().save(path)
            QMessageBox.information(self, "Đã lưu", f"Đã lưu ảnh ma trận:\n{path}")
