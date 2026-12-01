"""
DUCKCARE AI — PHÁT HIỆN BỆNH LẬT NGỬA Ở VỊT
Giao diện Chuyên nghiệp Môn Xử lý ảnh & Thị giác máy tính
Kiến trúc: YOLOv8n Object Detection + BoT-SORT Tracking + Spatial-Temporal Rules

Tone màu: Trắng - Xanh lá Emerald (Modern Clean SaaS Style).
100% Vector Icon chuẩn QtAwesome (FontAwesome 5 Solid).
Hai màn hình Input / Output độc lập, bộ điều khiển riêng biệt, có cuộn trang mượt mà.
"""
from __future__ import annotations

import sys
import time
import threading
from pathlib import Path
import cv2
import numpy as np
import qtawesome as qta

from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QImage, QPixmap, QFont, QColor
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QFrame, QSlider, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QCheckBox, QMessageBox,
    QStackedWidget, QSizePolicy, QScrollArea
)

# Thêm đường dẫn project (xem bootstrap.py)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap import ROOT_DIR, OUTPUT_DIR

from duck_cv_project.detector import DuckCVDetector
from duck_cv_project.confusion_dialog import ConfusionMatrixDialog
from duck_cv_project.test_history import TestHistory


class DuckCVDemoApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DUCKCARE AI — HỆ THỐNG THỊ GIÁC MÁY TÍNH PHÁT HIỆN BỆNH LẬT NGỬA Ở VỊT")
        self.resize(1340, 860)
        self.setMinimumSize(1080, 680)

        # Trạng thái file video
        self.video_path: str | None = None
        self.fps: float = 25.0
        self.total_frames: int = 0
        self.video_w: int = 0
        self.video_h: int = 0

        # Trạng thái phát Video Đầu Vào (Input)
        self.input_cap: cv2.VideoCapture | None = None
        self.input_frame_idx: int = 0
        self.input_is_playing: bool = False
        self.input_speed: float = 1.0

        # Trạng thái xử lý AI Output
        self.ai_cap: cv2.VideoCapture | None = None
        self.ai_frame_idx: int = 0
        self.ai_is_playing: bool = False
        self.ai_speed: float = 0.5  # Mặc định 0.5x để quan sát rõ chuyển động và quy tắc hình học

        # Khởi tạo lõi AI Detector (Sử dụng model Kaggle s0 mới nhất)
        model_path = Path(__file__).resolve().parent / "models" / "best.pt"
        if not model_path.exists():
            model_path = ROOT_DIR / "duckai_package" / "best.pt"
        tracker_path = ROOT_DIR / "duckai_package" / "configs" / "duck_botsort.yaml"

        # Tham số dùng chung cho màn hình chính và hộp thoại đánh giá ma trận nhầm lẫn
        self.detector_kwargs = dict(
            model_path=model_path,
            tracker_config=tracker_path,
            conf_thresh=0.30,
            suspect_sec=1.0,
            alert_sec=2.5
        )
        self.detector = DuckCVDetector(**self.detector_kwargs)

        # Hai timer độc lập cho 2 bên
        self.input_timer = QTimer(self)
        self.input_timer.timeout.connect(self._on_input_timer_tick)

        self.ai_timer = QTimer(self)
        self.ai_timer.timeout.connect(self._on_ai_timer_tick)

        # Trạng thái Âm thanh cảnh báo & Lưu bằng chứng & Bộ lọc
        self.sound_alert_enabled: bool = True
        self.last_beep_time: float = 0.0
        self.current_ai_frame: np.ndarray | None = None
        self.current_input_frame: np.ndarray | None = None
        self.last_stats: dict = {}
        self.evidence_dir: Path = OUTPUT_DIR / "evidence"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.auto_saved_first_alert: bool = False
        # Lịch sử các video đã chạy test (nguồn dữ liệu của trang Ma trận nhầm lẫn)
        self.history = TestHistory(OUTPUT_DIR / "ket_qua_danh_gia" / "lich_su_test.json")
        self._reset_run_stats()

        # Xây dựng giao diện & Áp dụng theme
        self._init_ui()
        self._apply_modern_theme()
        self._set_empty_state()

    # ==================== KHỞI TẠO GIAO DIỆN ====================

    def _init_ui(self):
        root_widget = QWidget()
        root_widget.setObjectName("CentralWidget")
        self.setCentralWidget(root_widget)
        root_layout = QVBoxLayout(root_widget)
        root_layout.setContentsMargins(16, 12, 16, 12)
        root_layout.setSpacing(10)

        # 1. THANH TIÊU ĐỀ TRÊN CÙNG (TOP NAVBAR)
        topbar = QFrame()
        topbar.setObjectName("TopBarCard")
        tb_layout = QHBoxLayout(topbar)
        tb_layout.setContentsMargins(18, 10, 18, 10)
        tb_layout.setSpacing(14)

        logo_lbl = QLabel()
        logo_lbl.setPixmap(qta.icon("fa5s.feather-alt", color="#15803D").pixmap(QSize(28, 28)))
        tb_layout.addWidget(logo_lbl)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        lbl_brand = QLabel("DUCKCARE AI — HỆ THỐNG PHÁT HIỆN BỆNH LẬT NGỬA Ở VỊT")
        lbl_brand.setObjectName("BrandTitle")
        lbl_desc = QLabel("Đồ án Xử lý ảnh & Thị giác máy tính  •  Mô hình: YOLOv8n (than, chan) + BoT-SORT + Spatial-Temporal Rules")
        lbl_desc.setObjectName("BrandDesc")
        lbl_brand.setWordWrap(True)  # cửa sổ hẹp thì xuống dòng thay vì bị cắt chữ
        lbl_desc.setWordWrap(True)
        title_box.addWidget(lbl_brand)
        title_box.addWidget(lbl_desc)
        tb_layout.addLayout(title_box, 1)

        # Nút nạp video
        self.btn_open = QPushButton("  Tải Video Lên...")
        self.btn_open.setIcon(qta.icon("fa5s.folder-open", color="#FFFFFF"))
        self.btn_open.setIconSize(QSize(16, 16))
        self.btn_open.setObjectName("BtnUpload")
        self.btn_open.setFixedHeight(38)
        self.btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open.clicked.connect(self._choose_video_file)
        tb_layout.addWidget(self.btn_open)

        # Nút mở hộp thoại Đánh giá & Ma trận nhầm lẫn
        self.btn_confusion = QPushButton("  Ma Trận Nhầm Lẫn")
        self.btn_confusion.setIcon(qta.icon("fa5s.th-large", color="#15803D"))
        self.btn_confusion.setIconSize(QSize(16, 16))
        self.btn_confusion.setFixedHeight(38)
        self.btn_confusion.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_confusion.setToolTip("Ma trận nhầm lẫn của các video đã chạy phân tích")
        self.btn_confusion.setStyleSheet("""
            QPushButton {
                background-color: #FFFFFF;
                color: #15803D;
                border: 1px solid #86EFAC;
                font-size: 13px;
                font-weight: 700;
                padding: 0 14px;
                border-radius: 8px;
            }
            QPushButton:hover { background-color: #F0FDF4; }
        """)
        self.btn_confusion.clicked.connect(self._open_confusion_dialog)
        tb_layout.addWidget(self.btn_confusion)

        # Nhãn hiển thị tiêu chuẩn đề tài
        lbl_std_badge = QLabel("Tiêu chuẩn Lật ngửa: Cửa sổ trượt 30 frames (1-1.5s)\nNghi vấn ≥ 1.0s  •  Cảnh báo đỏ ≥ 2.5s")
        lbl_std_badge.setStyleSheet("font-size: 11px; font-weight: 700; color: #15803D; background-color: #DCFCE7; border: 1px solid #86EFAC; border-radius: 6px; padding: 6px 12px;")
        lbl_std_badge.setToolTip("Chuẩn khoa học cho Lật ngửa: Cửa sổ trượt 30 khung hình (~1.5s, flip_ratio ≥ 70%) xác nhận hành vi và tích lũy ≥ 2.5s chuyển trạng thái cảnh báo nguy cấp")
        tb_layout.addWidget(lbl_std_badge)

        root_layout.addWidget(topbar)

        # 2. KHU VỰC CUỘN NỘI DUNG CHÍNH (SCROLL AREA)
        scroll_area = QScrollArea()
        scroll_area.setObjectName("MainScrollArea")
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        scroll_content = QWidget()
        scroll_content.setObjectName("ScrollContent")
        content_layout = QVBoxLayout(scroll_content)
        content_layout.setContentsMargins(2, 4, 2, 8)
        content_layout.setSpacing(14)

        # 2.1. HAI MÀN HÌNH VIDEO CHIẾU LỚN SONG SONG (DUAL LARGE VIEWPORTS)
        screens_layout = QHBoxLayout()
        screens_layout.setSpacing(14)

        # ==================== KHUNG TRÁI: VIDEO GỐC INPUT ====================
        left_card = QFrame()
        left_card.setObjectName("ScreenCard")
        lc_layout = QVBoxLayout(left_card)
        lc_layout.setContentsMargins(14, 12, 14, 12)
        lc_layout.setSpacing(8)

        # Header khung trái
        left_header = QHBoxLayout()
        left_icon = QLabel()
        left_icon.setPixmap(qta.icon("fa5s.video", color="#15803D").pixmap(QSize(16, 16)))
        left_header.addWidget(left_icon)
        lbl_left_title = QLabel("1. Video Đầu Vào Gốc (Input Chưa Xử Lý)")
        lbl_left_title.setObjectName("ScreenCardTitle")
        left_header.addWidget(lbl_left_title, 1)

        self.lbl_input_badge = QLabel("Chưa chọn file")
        self.lbl_input_badge.setObjectName("BadgePillMuted")
        left_header.addWidget(self.lbl_input_badge)
        lc_layout.addLayout(left_header)

        # Stack Viewport trái (Màn hình chờ hoặc video)
        self.stack_input = QStackedWidget()
        self.stack_input.setObjectName("StackViewport")
        self.stack_input.setMinimumHeight(500)

        # Trang 0: Chờ
        empty_in = QWidget()
        empty_in_l = QVBoxLayout(empty_in)
        empty_in_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_in_l.setSpacing(10)
        icon_in_empty = QLabel()
        icon_in_empty.setPixmap(qta.icon("fa5s.file-video", color="#94A3B8").pixmap(QSize(60, 60)))
        icon_in_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_in_l.addWidget(icon_in_empty)
        lbl_in_empty_t = QLabel("CHƯA NẠP VIDEO ĐẦU VÀO")
        lbl_in_empty_t.setObjectName("EmptyTitle")
        lbl_in_empty_t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_in_l.addWidget(lbl_in_empty_t)
        lbl_in_empty_s = QLabel("Nhấn 'Tải Video Lên...' để xem video gốc đàn vịt")
        lbl_in_empty_s.setObjectName("EmptySubtitle")
        lbl_in_empty_s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_in_l.addWidget(lbl_in_empty_s)
        self.stack_input.addWidget(empty_in)

        # Trang 1: Viewport hiển thị video gốc
        self.lbl_input_screen = QLabel()
        self.lbl_input_screen.setObjectName("ScreenDisplay")
        self.lbl_input_screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_input_screen.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.lbl_input_screen.setScaledContents(False)
        self.stack_input.addWidget(self.lbl_input_screen)

        lc_layout.addWidget(self.stack_input, 1)

        # Thông số video trái
        self.lbl_input_footer = QLabel("Thông số: Chưa nạp video")
        self.lbl_input_footer.setObjectName("FooterText")
        lc_layout.addWidget(self.lbl_input_footer)

        # Cụm điều khiển riêng biệt cho khung Input (chia 2 hàng thoáng đãng)
        in_ctrl_frame = QFrame()
        in_ctrl_frame.setObjectName("SubControlCard")
        ic_layout = QVBoxLayout(in_ctrl_frame)
        ic_layout.setContentsMargins(10, 8, 10, 8)
        ic_layout.setSpacing(6)

        # Hàng 1: Nút Phát, Dừng, Seekbar và Đồng hồ
        ic_r1 = QHBoxLayout()
        ic_r1.setSpacing(8)

        self.btn_in_play = QPushButton(" Phát")
        self.btn_in_play.setIcon(qta.icon("fa5s.play", color="#FFFFFF"))
        self.btn_in_play.setObjectName("BtnSubPlay")
        self.btn_in_play.setFixedWidth(110)  # đủ chỗ cho chữ "Tạm Dừng"
        self.btn_in_play.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_in_play.clicked.connect(self._toggle_input_play)
        ic_r1.addWidget(self.btn_in_play)

        self.btn_in_stop = QPushButton(" Dừng")
        self.btn_in_stop.setIcon(qta.icon("fa5s.stop", color="#475569"))
        self.btn_in_stop.setObjectName("BtnSubSecondary")
        self.btn_in_stop.setFixedWidth(70)
        self.btn_in_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_in_stop.clicked.connect(self._stop_input_video)
        ic_r1.addWidget(self.btn_in_stop)

        self.slider_in_time = QSlider(Qt.Orientation.Horizontal)
        self.slider_in_time.setObjectName("SubSlider")
        self.slider_in_time.setRange(0, 100)
        self.slider_in_time.setValue(0)
        # actionTriggered bắt cả kéo, click vào rãnh và phím mũi tên; không chạy khi code tự setValue
        self.slider_in_time.actionTriggered.connect(
            lambda _: self._on_input_seek_moved(self.slider_in_time.sliderPosition()))
        ic_r1.addWidget(self.slider_in_time, 1)

        self.lbl_in_time = QLabel("00:00 / 00:00")
        self.lbl_in_time.setObjectName("SubTimeLabel")
        ic_r1.addWidget(self.lbl_in_time)
        ic_layout.addLayout(ic_r1)

        # Hàng 2: Thanh trượt chỉnh tốc độ phát
        ic_r2 = QHBoxLayout()
        ic_r2.setSpacing(8)

        lbl_in_spd_title = QLabel("Tốc độ phát:")
        lbl_in_spd_title.setStyleSheet("font-size: 11px; font-weight: 600; color: #475569;")
        ic_r2.addWidget(lbl_in_spd_title)

        self.slider_in_speed = QSlider(Qt.Orientation.Horizontal)
        self.slider_in_speed.setObjectName("SubSlider")
        self.slider_in_speed.setRange(25, 200)  # 0.25x - 2.0x
        self.slider_in_speed.setValue(100)      # 100 = 1.0x
        self.slider_in_speed.setSingleStep(25)
        self.slider_in_speed.setPageStep(25)
        self.slider_in_speed.valueChanged.connect(self._on_input_slider_speed_changed)
        ic_r2.addWidget(self.slider_in_speed, 1)

        self.lbl_in_speed_val = QLabel("1.00x (Gốc)")
        self.lbl_in_speed_val.setStyleSheet("font-size: 11px; font-weight: 700; color: #16A34A; min-width: 140px;")
        ic_r2.addWidget(self.lbl_in_speed_val)
        ic_layout.addLayout(ic_r2)

        lc_layout.addWidget(in_ctrl_frame)
        screens_layout.addWidget(left_card, 1)

        # ==================== KHUNG PHẢI: KẾT QUẢ AI OUTPUT ====================
        right_card = QFrame()
        right_card.setObjectName("ScreenCard")
        rc_layout = QVBoxLayout(right_card)
        rc_layout.setContentsMargins(14, 12, 14, 12)
        rc_layout.setSpacing(8)

        # Header khung phải
        right_header = QHBoxLayout()
        right_icon = QLabel()
        right_icon.setPixmap(qta.icon("fa5s.brain", color="#15803D").pixmap(QSize(16, 16)))
        right_header.addWidget(right_icon)
        lbl_right_title = QLabel("2. Kết Quả AI Phân Tích (Output Thời Gian Thực)")
        lbl_right_title.setObjectName("ScreenCardTitle")
        right_header.addWidget(lbl_right_title, 1)

        self.lbl_output_badge = QLabel("Chưa phân tích")
        self.lbl_output_badge.setObjectName("BadgePillMuted")
        right_header.addWidget(self.lbl_output_badge)
        rc_layout.addLayout(right_header)

        # Stack Viewport phải (Màn hình chờ kích hoạt hoặc video AI)
        self.stack_output = QStackedWidget()
        self.stack_output.setObjectName("StackViewport")
        self.stack_output.setMinimumHeight(500)

        # Trang 0: Chờ kích hoạt
        empty_out = QWidget()
        empty_out_l = QVBoxLayout(empty_out)
        empty_out_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_out_l.setSpacing(10)
        icon_out_empty = QLabel()
        icon_out_empty.setPixmap(qta.icon("fa5s.microchip", color="#16A34A").pixmap(QSize(60, 60)))
        icon_out_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_out_l.addWidget(icon_out_empty)
        lbl_out_empty_t = QLabel("SẴN SÀNG PHÂN TÍCH THỊ GIÁC MÁY TÍNH")
        lbl_out_empty_t.setObjectName("EmptyTitle")
        lbl_out_empty_t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_out_l.addWidget(lbl_out_empty_t)
        lbl_out_empty_s = QLabel("Video gốc bên trái đang phát. Nhấn nút xanh '[Bắt Đầu Phân Tích AI]' bên dưới để nhận diện thời gian thực.")
        lbl_out_empty_s.setObjectName("EmptySubtitle")
        lbl_out_empty_s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_out_empty_s.setWordWrap(True)
        empty_out_l.addWidget(lbl_out_empty_s)
        self.stack_output.addWidget(empty_out)

        # Trang 1: Viewport hiển thị video đã vẽ Bounding Box AI
        self.lbl_output_screen = QLabel()
        self.lbl_output_screen.setObjectName("ScreenDisplay")
        self.lbl_output_screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_output_screen.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.lbl_output_screen.setScaledContents(False)
        self.stack_output.addWidget(self.lbl_output_screen)

        rc_layout.addWidget(self.stack_output, 1)

        # Thông số video phải
        self.lbl_output_footer = QLabel("Trạng thái: Đang chờ lệnh kích hoạt AI")
        self.lbl_output_footer.setObjectName("FooterText")
        rc_layout.addWidget(self.lbl_output_footer)

        # Cụm điều khiển riêng biệt cho khung AI Output (chia 2 hàng thoáng đãng)
        ai_ctrl_frame = QFrame()
        ai_ctrl_frame.setObjectName("SubControlCard")
        ac_layout = QVBoxLayout(ai_ctrl_frame)
        ac_layout.setContentsMargins(10, 8, 10, 8)
        ac_layout.setSpacing(6)

        # Hàng 1: Nút Bắt Đầu Phân Tích, Dừng, Đồng Bộ và Seekbar
        ac_r1 = QHBoxLayout()
        ac_r1.setSpacing(8)

        self.btn_ai_play = QPushButton(" Bắt Đầu Phân Tích")
        self.btn_ai_play.setIcon(qta.icon("fa5s.play", color="#FFFFFF"))
        self.btn_ai_play.setObjectName("BtnAIPlay")
        self.btn_ai_play.setFixedWidth(160)
        self.btn_ai_play.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_play.clicked.connect(self._toggle_ai_play)
        ac_r1.addWidget(self.btn_ai_play)

        self.btn_ai_stop = QPushButton(" Dừng")
        self.btn_ai_stop.setIcon(qta.icon("fa5s.stop", color="#475569"))
        self.btn_ai_stop.setObjectName("BtnSubSecondary")
        self.btn_ai_stop.setFixedWidth(70)
        self.btn_ai_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_stop.clicked.connect(self._stop_ai_video)
        ac_r1.addWidget(self.btn_ai_stop)

        self.btn_ai_sync = QPushButton(" Đồng Bộ")
        self.btn_ai_sync.setIcon(qta.icon("fa5s.sync-alt", color="#15803D"))
        self.btn_ai_sync.setObjectName("BtnSubSecondary")
        self.btn_ai_sync.setToolTip("Nhảy về cùng khung hình với Video Input bên trái")
        self.btn_ai_sync.setFixedWidth(85)
        self.btn_ai_sync.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_sync.clicked.connect(self._sync_ai_with_input)
        ac_r1.addWidget(self.btn_ai_sync)

        self.slider_ai_time = QSlider(Qt.Orientation.Horizontal)
        self.slider_ai_time.setObjectName("SubSlider")
        self.slider_ai_time.setRange(0, 100)
        self.slider_ai_time.setValue(0)
        self.slider_ai_time.actionTriggered.connect(
            lambda _: self._on_ai_seek_moved(self.slider_ai_time.sliderPosition()))
        ac_r1.addWidget(self.slider_ai_time, 1)

        self.lbl_ai_time = QLabel("00:00 / 00:00")
        self.lbl_ai_time.setObjectName("SubTimeLabel")
        ac_r1.addWidget(self.lbl_ai_time)
        ac_layout.addLayout(ac_r1)

        # Hàng 2: Thanh trượt chỉnh tốc độ AI
        ac_r2 = QHBoxLayout()
        ac_r2.setSpacing(8)

        lbl_ai_spd_title = QLabel("Tốc độ AI:")
        lbl_ai_spd_title.setStyleSheet("font-size: 11px; font-weight: 600; color: #475569;")
        ac_r2.addWidget(lbl_ai_spd_title)

        self.slider_ai_speed = QSlider(Qt.Orientation.Horizontal)
        self.slider_ai_speed.setObjectName("SubSlider")
        self.slider_ai_speed.setRange(25, 100)  # 0.25x - 1.0x
        self.slider_ai_speed.setValue(50)       # 50 = 0.5x
        self.slider_ai_speed.setSingleStep(25)
        self.slider_ai_speed.setPageStep(25)
        self.slider_ai_speed.valueChanged.connect(self._on_ai_slider_speed_changed)
        ac_r2.addWidget(self.slider_ai_speed, 1)

        self.lbl_ai_speed_val = QLabel("0.50x (Khuyên dùng)")
        self.lbl_ai_speed_val.setStyleSheet("font-size: 11px; font-weight: 700; color: #16A34A; min-width: 140px;")
        ac_r2.addWidget(self.lbl_ai_speed_val)
        ac_layout.addLayout(ac_r2)

        rc_layout.addWidget(ai_ctrl_frame)
        screens_layout.addWidget(right_card, 1)

        content_layout.addLayout(screens_layout)

        # 2.2. KHU VỰC PHÂN TÍCH DỮ LIỆU & CHÚ GIẢI (BOTTOM SECTION)
        bottom_layout = QHBoxLayout()
        bottom_layout.setSpacing(14)

        # THẺ TRÁI: CHÚ GIẢI KÝ HIỆU & BOUNDING BOX
        legend_card = QFrame()
        legend_card.setObjectName("PanelCard")
        leg_layout = QVBoxLayout(legend_card)
        leg_layout.setContentsMargins(16, 12, 16, 12)
        leg_layout.setSpacing(8)

        leg_title_box = QHBoxLayout()
        leg_icon = QLabel()
        leg_icon.setPixmap(qta.icon("fa5s.info-circle", color="#15803D").pixmap(QSize(16, 16)))
        leg_title_box.addWidget(leg_icon)
        lbl_leg_t = QLabel("GIẢI THÍCH KÝ HIỆU & MÀU SẮC TRÊN BOUNDING BOX")
        lbl_leg_t.setObjectName("PanelTitle")
        leg_title_box.addWidget(lbl_leg_t, 1)
        leg_layout.addLayout(leg_title_box)

        legend_html = """
        <div style="font-size: 12px; line-height: 1.5; color: #334155;">
            <div style="margin-bottom: 5px;">
                <span style="background-color: #DCFCE7; color: #166534; border: 1px solid #86EFAC; padding: 2px 8px; border-radius: 10px; font-weight: 700;">VIỀN XANH LÁ</span> 
                <b>Vịt bình thường:</b> Chân vịt ở phía dưới thân, dáng bơi lội hoặc đứng nằm bình thường.
            </div>
            <div style="margin-bottom: 5px;">
                <span style="background-color: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; padding: 2px 8px; border-radius: 10px; font-weight: 700;">VIỀN ĐỎ RỰC</span> 
                <b>Vịt bất thường (Cảnh báo lật ngửa):</b> Chân chổng ngược lên cao xác nhận qua cửa sổ trượt 30 frames và tích lũy &ge; 2.5s báo đỏ nguy cấp.
            </div>
            <div style="margin-bottom: 5px;">
                <span style="background-color: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; padding: 2px 8px; border-radius: 10px; font-weight: 700;">VIỀN VÀNG CAM (THÂN)</span>
                <b>Nghi vấn:</b> Tích lũy &ge; 1.0s nhưng chưa tới 2.5s (chưa phát âm báo).
            </div>
            <div style="margin-bottom: 6px;">
                <span style="background-color: #FFEDD5; color: #9A3412; border: 1px solid #FDBA74; padding: 2px 8px; border-radius: 10px; font-weight: 700;">VIỀN CAM (CHÂN)</span>
                <b>Chân vịt (chan):</b> Định vị bàn chân/cẳng chân để đo độ dang chân (Span) và độ cao Y so với thân.
            </div>
            <div style="border-top: 1px solid #E2E8F0; padding-top: 6px; color: #1E293B;">
                <b>Cấu trúc thẻ nhãn:</b> <code>[ID: #X | TRẠNG THÁI | Conf%] (Thời gian ngửa)</code><br>
                • <b>ID #X:</b> Mã định danh duy nhất theo vết BoT-SORT • <b>Conf%:</b> Độ tin cậy mạng YOLOv8n.
            </div>
        </div>
        """
        lbl_legend = QLabel(legend_html)
        lbl_legend.setWordWrap(True)
        leg_layout.addWidget(lbl_legend)
        bottom_layout.addWidget(legend_card, 5)

        # THẺ PHẢI: BẢNG SỐ LIỆU ĐO LƯỜNG REALTIME
        table_card = QFrame()
        table_card.setObjectName("PanelCard")
        tc_layout = QVBoxLayout(table_card)
        tc_layout.setContentsMargins(16, 12, 16, 12)
        tc_layout.setSpacing(8)

        tbl_title_box = QHBoxLayout()
        tbl_icon = QLabel()
        tbl_icon.setPixmap(qta.icon("fa5s.table", color="#15803D").pixmap(QSize(16, 16)))
        tbl_title_box.addWidget(tbl_icon)
        lbl_tbl_t = QLabel("BẢNG SỐ LIỆU ĐO LƯỜNG TỪNG CÁ THỂ (REAL-TIME METRICS)")
        lbl_tbl_t.setObjectName("PanelTitle")
        lbl_tbl_t.setWordWrap(True)
        tbl_title_box.addWidget(lbl_tbl_t, 1)
        tc_layout.addLayout(tbl_title_box)

        # Hàng nút điều khiển tách riêng để cửa sổ nhỏ nhất không bị cuộn ngang
        tbl_action_box = QHBoxLayout()

        # NÚT BỘ LỌC BẤT THƯỜNG
        self.chk_filter_abnormal = QCheckBox("Chỉ xem bất thường (Cam/Đỏ)")
        self.chk_filter_abnormal.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_filter_abnormal.setStyleSheet("""
            QCheckBox {
                font-size: 11px;
                font-weight: 700;
                color: #C2410C;
                background-color: #FFEDD5;
                border: 1px solid #FDBA74;
                padding: 4px 8px;
                border-radius: 6px;
            }
            QCheckBox:hover { background-color: #FED7AA; }
        """)
        self.chk_filter_abnormal.toggled.connect(self._render_tracks_table)
        tbl_action_box.addWidget(self.chk_filter_abnormal)
        tbl_action_box.addStretch()

        # NÚT BẬT TẮT ÂM THANH CẢNH BÁO
        self.btn_sound_toggle = QPushButton(" Âm báo: BẬT")
        self.btn_sound_toggle.setIcon(qta.icon("fa5s.volume-up", color="#15803D"))
        self.btn_sound_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sound_toggle.setStyleSheet("""
            QPushButton {
                background-color: #DCFCE7;
                color: #15803D;
                border: 1px solid #86EFAC;
                font-size: 11px;
                font-weight: 700;
                padding: 4px 10px;
                border-radius: 6px;
            }
            QPushButton:hover { background-color: #BBF7D0; }
        """)
        self.btn_sound_toggle.clicked.connect(self._toggle_sound_alert)
        tbl_action_box.addWidget(self.btn_sound_toggle)

        # NÚT LƯU ẢNH BẰNG CHỨNG
        self.btn_export_evidence = QPushButton(" Lưu bằng chứng")
        self.btn_export_evidence.setIcon(qta.icon("fa5s.camera", color="#1E293B"))
        self.btn_export_evidence.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_export_evidence.setStyleSheet("""
            QPushButton {
                background-color: #F1F5F9;
                color: #1E293B;
                border: 1px solid #CBD5E1;
                font-size: 11px;
                font-weight: 700;
                padding: 4px 10px;
                border-radius: 6px;
            }
            QPushButton:hover { background-color: #E2E8F0; }
        """)
        self.btn_export_evidence.clicked.connect(self._export_evidence_snapshot)
        tbl_action_box.addWidget(self.btn_export_evidence)

        tc_layout.addLayout(tbl_action_box)

        self.table_tracks = QTableWidget()
        self.table_tracks.setColumnCount(6)
        self.table_tracks.setHorizontalHeaderLabels([
            "Mã Cá Thể", "Chẩn Đoán Sức Khỏe", "Độ Tin Cậy", "Thời Gian Ngửa", "Tỷ Lệ Dang Chân", "Tọa Độ Tâm (X, Y)"
        ])
        header_view = self.table_tracks.horizontalHeader()
        header_view.setMinimumSectionSize(95)
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header_view.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        header_view.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        header_view.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        header_view.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        header_view.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)

        # Cài đặt độ rộng chuẩn từng cột: "Chẩn Đoán Sức Khỏe" rộng 175px tuyệt đối không bao giờ bị đè chữ
        self.table_tracks.setColumnWidth(0, 85)   # Mã Cá Thể
        self.table_tracks.setColumnWidth(1, 175)  # Chẩn Đoán Sức Khỏe
        self.table_tracks.setColumnWidth(2, 95)   # Độ Tin Cậy
        self.table_tracks.setColumnWidth(3, 115)  # Thời Gian Ngửa
        self.table_tracks.setColumnWidth(4, 125)  # Tỷ Lệ Dang Chân
        self.table_tracks.setColumnWidth(5, 125)  # Tọa Độ Tâm (X, Y)

        self.table_tracks.verticalHeader().setVisible(False)
        self.table_tracks.setAlternatingRowColors(True)
        self.table_tracks.setMinimumHeight(150)
        self.table_tracks.setMaximumHeight(200)
        tc_layout.addWidget(self.table_tracks)

        bottom_layout.addWidget(table_card, 6)
        content_layout.addLayout(bottom_layout)

        scroll_area.setWidget(scroll_content)
        root_layout.addWidget(scroll_area, 1)

    # ==================== TRẠNG THÁI BAN ĐẦU (EMPTY STATE) ====================

    def _set_empty_state(self):
        self.stack_input.setCurrentIndex(0)
        self.stack_output.setCurrentIndex(0)
        self.lbl_input_badge.setText("Chưa chọn file")
        self.lbl_output_badge.setText("Chưa phân tích")
        self.lbl_input_footer.setText("Thông số: Chưa nạp video")
        self.lbl_output_footer.setText("Trạng thái: Đang chờ video đầu vào")

    # ==================== NẠP VIDEO ====================

    def _choose_video_file(self):
        start_dir = str(OUTPUT_DIR / "data" / "videos") if (OUTPUT_DIR / "data" / "videos").exists() else str(OUTPUT_DIR)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn tệp video đàn vịt để phân tích",
            start_dir,
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*.*)"
        )
        if file_path:
            self._load_video(file_path)

    def _load_video(self, path_str: str):
        # Mở thử 2 VideoCapture độc lập TRƯỚC: tệp hỏng thì giữ nguyên phiên đang làm việc
        input_cap = cv2.VideoCapture(path_str)
        ai_cap = cv2.VideoCapture(path_str)
        if not input_cap.isOpened() or not ai_cap.isOpened():
            input_cap.release()
            ai_cap.release()
            QMessageBox.critical(self, "Lỗi mở video", f"Không thể giải mã tệp video:\n{path_str}")
            return

        # Dừng mọi hoạt động đang chạy và xóa kết quả của video cũ
        self._pause_input_video()
        self._pause_ai_video()
        for old_cap in (self.input_cap, self.ai_cap):
            if old_cap is not None:
                old_cap.release()
        self.input_cap, self.ai_cap = input_cap, ai_cap

        self.video_path = path_str
        file_name = Path(path_str).name

        fps = self.input_cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 0 < fps < 1000 else 25.0
        total = int(self.input_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.total_frames = total if total > 0 else 100
        self.video_w = int(self.input_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.video_h = int(self.input_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Khởi tạo thanh trượt 2 bên
        self.slider_in_time.setRange(0, max(0, self.total_frames - 1))
        self.slider_in_time.setValue(0)
        self.slider_ai_time.setRange(0, max(0, self.total_frames - 1))
        self.slider_ai_time.setValue(0)

        self.input_frame_idx = 0
        self.ai_frame_idx = 0
        self.current_input_frame = None
        self._reset_ai_results()
        self.auto_saved_first_alert = False

        # Hiển thị thông số
        self.lbl_input_badge.setText(file_name)
        self._set_badge_style(self.lbl_input_badge, "BadgePillActive")
        note_text = ""
        if file_name.startswith("_annotated_"):
            note_text = " (⚠️ Tệp chứa nhãn vẽ sẵn từ lần xuất trước)"

        self.lbl_input_footer.setText(
            f"Độ phân giải: {self.video_w}x{self.video_h} px  •  FPS: {self.fps:.1f}  •  Tổng frames: {self.total_frames}{note_text}"
        )
        tot_text = self._fmt_time(self.total_frames / self.fps)
        self.lbl_in_time.setText(f"00:00 / {tot_text}")
        self.lbl_ai_time.setText(f"00:00 / {tot_text}")

        # 1. BÊN TRÁI: BẬT VÀ TỰ ĐỘNG CHẠY NGAY VIDEO GỐC INPUT
        self.stack_input.setCurrentIndex(1)
        self._start_input_video()

        # 2. BÊN PHẢI: Ở TRẠNG THÁI CHỜ KÍCH HOẠT PHÂN TÍCH
        self.btn_ai_play.setText(" Bắt Đầu Phân Tích")
        self.stack_output.setCurrentIndex(0)
        self.lbl_output_badge.setText("Sẵn sàng phân tích")
        self.lbl_output_footer.setText("Trạng thái: Nhấn '[Bắt Đầu Phân Tích]' để mô hình AI phát hiện và chẩn đoán")

    def _reset_run_stats(self):
        self.run_pred = 0
        self.run_first_alert = None
        self.run_max_inv = 0.0
        self.run_frames = 0

    def _accumulate_run_stats(self, stats: dict):
        """Gom kết quả mức video trong lúc phân tích (cùng tiêu chí với evaluation.predict_clip)."""
        self.run_frames += 1
        cur_sec = self.ai_frame_idx / self.fps if self.fps > 0 else 0.0
        for tr in stats.get("tracks", []):
            self.run_max_inv = max(self.run_max_inv, float(tr.get("inv_sec", 0.0)))
            if tr.get("level") == "ALERT":
                self.run_pred = 1
                if self.run_first_alert is None:
                    self.run_first_alert = round(cur_sec, 2)

    def _record_finished_run(self):
        if not self.video_path or self.run_frames == 0:
            return
        try:
            self.history.add_run(self.video_path, self.run_pred, self.run_first_alert, self.run_max_inv,
                                 self.total_frames / self.fps if self.fps > 0 else 0.0)
        except Exception as e:
            print(f"[DuckCVDemoApp WARNING] Khong luu duoc lich su test: {e}")

    def _reset_ai_results(self):
        self._reset_run_stats()
        """Xóa bộ đếm theo dõi, khung hình, bảng số liệu và màu cảnh báo của lần phân tích trước."""
        self.detector.reset()
        self.current_ai_frame = None
        self.last_stats = {}
        self.table_tracks.setRowCount(0)
        self._set_badge_style(self.lbl_output_badge, "BadgePillMuted")
        self.lbl_output_footer.setStyleSheet("")

    def _set_badge_style(self, label: QLabel, object_name: str):
        # Đổi objectName không tự áp lại QSS, phải unpolish/polish
        label.setStyleSheet("")
        label.setObjectName(object_name)
        label.style().unpolish(label)
        label.style().polish(label)

    # ==================== ĐIỀU KHIỂN VIDEO ĐẦU VÀO (INPUT) ====================

    def _toggle_input_play(self):
        if not self.input_cap or not self.input_cap.isOpened():
            self._choose_video_file()
            return
        if self.input_is_playing:
            self._pause_input_video()
        else:
            self._start_input_video()

    def _start_input_video(self):
        if not self.input_cap or not self.input_cap.isOpened():
            return
        self.input_is_playing = True
        self.btn_in_play.setText(" Tạm Dừng")
        self.btn_in_play.setIcon(qta.icon("fa5s.pause", color="#FFFFFF"))
        self.btn_in_play.setStyleSheet("background-color: #DC2626; color: #FFFFFF;")
        self._update_input_timer_interval()
        self.input_timer.start()

    def _pause_input_video(self):
        self.input_is_playing = False
        self.btn_in_play.setText(" Phát")
        self.btn_in_play.setIcon(qta.icon("fa5s.play", color="#FFFFFF"))
        self.btn_in_play.setStyleSheet("background-color: #16A34A; color: #FFFFFF;")
        self.input_timer.stop()

    def _stop_input_video(self):
        self.input_timer.stop()
        self.input_is_playing = False
        self.btn_in_play.setText(" Phát")
        self.btn_in_play.setIcon(qta.icon("fa5s.play", color="#FFFFFF"))
        self.btn_in_play.setStyleSheet("background-color: #16A34A; color: #FFFFFF;")
        self.input_frame_idx = 0
        self.slider_in_time.setValue(0)
        if self.input_cap and self.input_cap.isOpened():
            self.input_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._render_current_input_frame()

    def _on_input_seek_moved(self, value: int):
        if not self.input_cap or not self.input_cap.isOpened():
            return
        self.input_frame_idx = value
        self.input_cap.set(cv2.CAP_PROP_POS_FRAMES, value)
        self._render_current_input_frame()

    def _on_input_slider_speed_changed(self, value: int):
        self.input_speed = max(0.25, min(2.0, value / 100.0))
        tag = " (Gốc)" if abs(self.input_speed - 1.0) < 0.05 else ""
        self.lbl_in_speed_val.setText(f"{self.input_speed:.2f}x{tag}")
        if self.input_is_playing:
            self._update_input_timer_interval()

    def _update_input_timer_interval(self):
        target_fps = max(1.0, self.fps * self.input_speed)
        interval_ms = max(10, int(1000.0 / target_fps))
        self.input_timer.setInterval(interval_ms)

    def _on_input_timer_tick(self):
        if not self.input_cap or not self.input_cap.isOpened():
            self._pause_input_video()
            return
        if self.slider_in_time.isSliderDown():  # người dùng đang kéo thanh tua
            return
        ret, frame = self.input_cap.read()
        if not ret:
            # Hết video thì lặp lại từ đầu
            self.input_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.input_cap.read()
            if not ret:
                self._stop_input_video()
                return

        # input_frame_idx luôn là chỉ số (từ 0) của khung ĐANG HIỂN THỊ
        self.input_frame_idx = max(0, int(self.input_cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        self.slider_in_time.setValue(self.input_frame_idx)
        self._display_input_frame(frame)

    def _render_current_input_frame(self):
        """Đọc và hiển thị khung input_frame_idx; lần đọc kế tiếp sẽ là khung sau nó."""
        if not self.input_cap or not self.input_cap.isOpened():
            return
        self.input_cap.set(cv2.CAP_PROP_POS_FRAMES, self.input_frame_idx)
        ret, frame = self.input_cap.read()
        if ret:
            self._display_input_frame(frame)

    def _display_input_frame(self, raw_frame: np.ndarray):
        cur_sec = self.input_frame_idx / self.fps if self.fps > 0 else 0.0
        tot_sec = self.total_frames / self.fps if self.fps > 0 else 0.0
        self.lbl_in_time.setText(f"{self._fmt_time(cur_sec)} / {self._fmt_time(tot_sec)}")

        # HIỂN THỊ NGUYÊN BẢN 100% — TUYỆT ĐỐI KHÔNG VẼ BẤT KỲ GÌ LÊN FRAME GỐC
        self.current_input_frame = raw_frame
        self._show_frame(raw_frame, self.lbl_input_screen, self.stack_input)

    def _show_frame(self, bgr_frame: np.ndarray, label: QLabel, viewport: QStackedWidget):
        """Co giãn 1 khung hình BGR vừa khung nhìn (không chạy lại AI)."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            max(10, viewport.width() - 4), max(10, viewport.height() - 4),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        label.setPixmap(pixmap)

    # ==================== ĐIỀU KHIỂN KẾT QUẢ AI PHÂN TÍCH (OUTPUT) ====================

    def _toggle_ai_play(self):
        if not self.ai_cap or not self.ai_cap.isOpened():
            self._choose_video_file()
            return
        if self.ai_is_playing:
            self._pause_ai_video()
        else:
            self._start_ai_video()

    def _start_ai_video(self):
        if not self.ai_cap or not self.ai_cap.isOpened():
            return
        self.stack_output.setCurrentIndex(1)
        self.ai_is_playing = True
        self.btn_ai_play.setText(" Tạm Dừng Phân Tích")
        self.btn_ai_play.setIcon(qta.icon("fa5s.pause", color="#FFFFFF"))
        self.btn_ai_play.setStyleSheet("background-color: #DC2626; color: #FFFFFF;")
        self._update_ai_timer_interval()
        self.ai_timer.start()

    def _pause_ai_video(self):
        self.ai_is_playing = False
        self.btn_ai_play.setText(" Tiếp Tục Phân Tích")
        self.btn_ai_play.setIcon(qta.icon("fa5s.play", color="#FFFFFF"))
        self.btn_ai_play.setStyleSheet("background-color: #16A34A; color: #FFFFFF;")
        self.ai_timer.stop()

    def _stop_ai_video(self):
        self._reset_run_stats()
        self.ai_timer.stop()
        self.ai_is_playing = False
        self.btn_ai_play.setText(" Bắt Đầu Phân Tích")
        self.btn_ai_play.setIcon(qta.icon("fa5s.play", color="#FFFFFF"))
        self.btn_ai_play.setStyleSheet("background-color: #16A34A; color: #FFFFFF;")
        self.ai_frame_idx = 0
        self.slider_ai_time.setValue(0)
        self.detector.reset()
        if self.ai_cap and self.ai_cap.isOpened():
            self.ai_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if self.stack_output.currentIndex() == 1:
                self._render_current_ai_frame()

    def _sync_ai_with_input(self):
        """Đồng bộ vị trí frame của AI bằng với khung hình Input bên trái."""
        if not self.ai_cap or not self.ai_cap.isOpened():
            return
        self.slider_ai_time.setValue(self.input_frame_idx)
        self._seek_ai(self.input_frame_idx)

    def _on_ai_seek_moved(self, value: int):
        if not self.ai_cap or not self.ai_cap.isOpened():
            return
        self._seek_ai(value)

    def _seek_ai(self, frame_idx: int):
        # Nhảy khung: tracker và bộ đếm thời gian cũ không còn hợp lệ
        self.detector.reset()
        self.ai_frame_idx = frame_idx
        self.stack_output.setCurrentIndex(1)
        self._render_current_ai_frame()

    def _on_ai_slider_speed_changed(self, value: int):
        self.ai_speed = max(0.25, min(1.0, value / 100.0))
        tag = " (Khuyên dùng)" if abs(self.ai_speed - 0.5) < 0.05 else (" (Chuẩn)" if abs(self.ai_speed - 1.0) < 0.05 else "")
        self.lbl_ai_speed_val.setText(f"{self.ai_speed:.2f}x{tag}")
        if self.ai_is_playing:
            self._update_ai_timer_interval()

    def _update_ai_timer_interval(self):
        target_fps = max(1.0, self.fps * self.ai_speed)
        interval_ms = max(10, int(1000.0 / target_fps))
        self.ai_timer.setInterval(interval_ms)

    def _on_ai_timer_tick(self):
        if not self.ai_cap or not self.ai_cap.isOpened():
            self._pause_ai_video()
            return
        if self.slider_ai_time.isSliderDown():  # người dùng đang kéo thanh tua
            return
        ret, frame = self.ai_cap.read()
        if not ret:
            # Hết video: ghi kết quả vào lịch sử test (cho Ma trận nhầm lẫn) rồi dừng ở đầu video
            self._record_finished_run()
            self._stop_ai_video()
            return

        self.ai_frame_idx = max(0, int(self.ai_cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        self.slider_ai_time.setValue(self.ai_frame_idx)
        self._process_and_display_ai(frame)

    def _render_current_ai_frame(self):
        """Đọc và phân tích khung ai_frame_idx; lần đọc kế tiếp sẽ là khung sau nó."""
        if not self.ai_cap or not self.ai_cap.isOpened():
            return
        self.ai_cap.set(cv2.CAP_PROP_POS_FRAMES, self.ai_frame_idx)
        ret, frame = self.ai_cap.read()
        if ret:
            self._process_and_display_ai(frame)

    def _process_and_display_ai(self, raw_frame: np.ndarray):
        cur_sec = self.ai_frame_idx / self.fps if self.fps > 0 else 0.0
        tot_sec = self.total_frames / self.fps if self.fps > 0 else 0.0
        self.lbl_ai_time.setText(f"{self._fmt_time(cur_sec)} / {self._fmt_time(tot_sec)}")

        # CHẠY MÔ HÌNH THỊ GIÁC MÁY TÍNH (Ngưỡng lật ngửa: >= 1.0s nghi vấn, >= 2.5s cảnh báo nguy cấp)
        out_frame, stats = self.detector.process_frame(
            raw_frame,
            frame_idx=self.ai_frame_idx,
            fps=self.fps,
            demo_quick_alert=False
        )

        self.current_ai_frame = out_frame
        self.last_stats = stats
        if self.ai_is_playing:
            self._accumulate_run_stats(stats)

        # HIỂN THỊ HÌNH ẢNH OUTPUT ĐÃ VẼ BOUNDING BOX
        self._show_frame(out_frame, self.lbl_output_screen, self.stack_output)

        # CẬP NHẬT TRẠNG THÁI & HUY HIỆU
        total_ducks = stats.get("total_ducks", 0)
        norm_cnt = stats.get("normal_count", 0)
        alert_cnt = stats.get("alert_count", 0)
        suspect_cnt = stats.get("suspect_count", 0)

        if alert_cnt:
            suspect_text = f"  •  Nghi vấn: {suspect_cnt} con" if suspect_cnt else ""
            self._set_output_status(
                f"CẢNH BÁO ĐỎ ({alert_cnt} VỊT LẬT NGỬA)", "#FEE2E2", "#B91C1C", "#FCA5A5",
                f"Phát hiện {alert_cnt} cá thể lật ngửa nguy cấp!{suspect_text}  •  "
                f"Khỏe mạnh: {norm_cnt} con  •  Tổng theo dõi: {total_ducks}",
                "color: #DC2626; font-weight: 700;"
            )

            # Phát âm thanh cảnh báo (Beep ngắt quãng 2 giây/lần trong thread riêng)
            now = time.time()
            if self.sound_alert_enabled and (now - self.last_beep_time >= 2.0):
                self.last_beep_time = now
                threading.Thread(target=self._play_alert_sound, daemon=True).start()

            # Tự động lưu 1 ảnh bằng chứng khi phát hiện cảnh báo nguy cấp lần đầu của mỗi video
            if not self.auto_saved_first_alert:
                try:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    self._save_jpeg(self.evidence_dir / f"auto_alert_{ts}_frame_{self.ai_frame_idx:04d}.jpg", out_frame)
                    self.auto_saved_first_alert = True
                except Exception as e:
                    print(f"[DuckCVDemoApp WARNING] Khong tu luu duoc anh bang chung: {e}")
        elif suspect_cnt:
            self._set_output_status(
                f"NGHI VẤN ({suspect_cnt} VỊT CẦN THEO DÕI)", "#FEF3C7", "#92400E", "#FCD34D",
                f"{suspect_cnt} cá thể nghi vấn, đang theo dõi thêm  •  "
                f"Khỏe mạnh: {norm_cnt} con  •  Tổng theo dõi: {total_ducks}",
                "color: #B45309; font-weight: 700;"
            )
        elif total_ducks:
            self._set_output_status(
                f"ĐÀN VỊT KHỎE MẠNH ({total_ducks} CON)", "#DCFCE7", "#15803D", "#86EFAC",
                f"Tất cả cá thể hoạt động bình thường  •  Tổng đàn quan sát: {total_ducks} con",
                "color: #16A34A; font-weight: 600;"
            )
        else:
            self._set_output_status(
                "KHÔNG PHÁT HIỆN VỊT", "#F1F5F9", "#64748B", "#E2E8F0",
                "Khung hình hiện tại không phát hiện được thân vịt nào",
                "color: #64748B; font-weight: 600;"
            )

        # CẬP NHẬT BẢNG SỐ LIỆU ĐO ĐẠC TỪNG CÁ THỂ (CÓ HỖ TRỢ BỘ LỌC)
        self._render_tracks_table()

    def _set_output_status(self, badge: str, bg: str, fg: str, border: str, footer: str, footer_style: str):
        self.lbl_output_badge.setText(badge)
        self.lbl_output_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            "font-weight: 700; padding: 4px 12px; border-radius: 12px;"
        )
        self.lbl_output_footer.setText(footer)
        self.lbl_output_footer.setStyleSheet(footer_style)

    def _render_tracks_table(self):
        """Hiển thị bảng số liệu theo thời gian thực kèm tính năng lọc cá thể bất thường."""
        tracks = self.last_stats.get("tracks", [])
        if hasattr(self, "chk_filter_abnormal") and self.chk_filter_abnormal.isChecked():
            display_tracks = [t for t in tracks if t.get("level") in ("ALERT", "SUSPECT")]
        else:
            display_tracks = tracks

        self.table_tracks.setRowCount(len(display_tracks))
        for row, tr in enumerate(display_tracks):
            # Mã ID
            it_id = QTableWidgetItem(f"#{tr['track_id']}" if tr['track_id'] >= 0 else "#?")
            it_id.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            it_id.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))

            # Trạng thái chẩn đoán
            it_status = QTableWidgetItem(tr["status"])
            if tr["level"] == "ALERT":
                it_status.setForeground(QColor("#DC2626"))
                it_status.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            elif tr["level"] == "SUSPECT":
                it_status.setForeground(QColor("#D97706"))
                it_status.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            else:
                it_status.setForeground(QColor("#16A34A"))
                it_status.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))

            # Độ tin cậy
            it_conf = QTableWidgetItem(f"{tr['conf']:.1%}")
            it_conf.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            # Thời gian ngửa
            it_inv = QTableWidgetItem(f"{tr['inv_sec']:.1f} s")
            it_inv.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if tr['inv_sec'] > 0:
                it_inv.setForeground(QColor("#DC2626" if tr["level"] == "ALERT" else "#D97706"))
                it_inv.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))

            # Tỷ lệ dang chân
            it_span = QTableWidgetItem(f"{tr['span_ratio']:.2f} W")
            it_span.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            # Tọa độ tâm
            it_center = QTableWidgetItem(f"({tr['cx']}, {tr['cy']})")
            it_center.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.table_tracks.setItem(row, 0, it_id)
            self.table_tracks.setItem(row, 1, it_status)
            self.table_tracks.setItem(row, 2, it_conf)
            self.table_tracks.setItem(row, 3, it_inv)
            self.table_tracks.setItem(row, 4, it_span)
            self.table_tracks.setItem(row, 5, it_center)

    def _play_alert_sound(self):
        """Phát âm thanh cảnh báo ngắn (Bíp Bíp) bằng winsound hoặc QApplication.beep."""
        if not self.sound_alert_enabled:
            return
        try:
            import winsound
            winsound.Beep(1400, 100)
            time.sleep(0.05)
            winsound.Beep(1800, 140)
        except Exception:
            try:
                QApplication.beep()
            except Exception:
                pass

    def _toggle_sound_alert(self):
        """Bật / Tắt âm thanh cảnh báo khẩn cấp."""
        self.sound_alert_enabled = not self.sound_alert_enabled
        if self.sound_alert_enabled:
            self.btn_sound_toggle.setText(" Âm báo: BẬT")
            self.btn_sound_toggle.setIcon(qta.icon("fa5s.volume-up", color="#15803D"))
            self.btn_sound_toggle.setStyleSheet("""
                QPushButton {
                    background-color: #DCFCE7;
                    color: #15803D;
                    border: 1px solid #86EFAC;
                    font-size: 11px;
                    font-weight: 700;
                    padding: 4px 10px;
                    border-radius: 6px;
                }
                QPushButton:hover { background-color: #BBF7D0; }
            """)
        else:
            self.btn_sound_toggle.setText(" Âm báo: TẮT")
            self.btn_sound_toggle.setIcon(qta.icon("fa5s.volume-mute", color="#64748B"))
            self.btn_sound_toggle.setStyleSheet("""
                QPushButton {
                    background-color: #F1F5F9;
                    color: #64748B;
                    border: 1px solid #CBD5E1;
                    font-size: 11px;
                    font-weight: 700;
                    padding: 4px 10px;
                    border-radius: 6px;
                }
                QPushButton:hover { background-color: #E2E8F0; }
            """)

    def _save_jpeg(self, path: Path, frame: np.ndarray):
        """Lưu ảnh JPEG; báo lỗi nếu thất bại (cv2.imwrite chỉ trả False, dễ báo "đã lưu" nhầm)."""
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            raise OSError("Không mã hóa được ảnh JPEG")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.tobytes())

    def _export_evidence_snapshot(self):
        """Lưu khung hình hiện tại đang có bounding box AI vào thư mục bằng chứng."""
        if self.current_ai_frame is None:
            QMessageBox.warning(self, "Chưa có khung hình", "Vui lòng phân tích hoặc tạm dừng video để chụp ảnh bằng chứng!")
            return

        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        filename = f"evidence_{timestamp_str}_frame_{self.ai_frame_idx:04d}.jpg"
        save_path = self.evidence_dir / filename
        try:
            self._save_jpeg(save_path, self.current_ai_frame)
            msg = QMessageBox(self)
            msg.setIcon(QMessageBox.Icon.Information)
            msg.setWindowTitle("Đã lưu ảnh bằng chứng")
            msg.setText(f"Đã lưu thành công ảnh bằng chứng viền AI!\n\n📁 File: {filename}\n📁 Thư mục: {self.evidence_dir}")
            btn_open = msg.addButton("Mở thư mục ảnh", QMessageBox.ButtonRole.ActionRole)
            msg.addButton("Đóng", QMessageBox.ButtonRole.RejectRole)
            msg.exec()
            if msg.clickedButton() == btn_open:
                import os
                os.startfile(str(self.evidence_dir))
        except Exception as e:
            QMessageBox.critical(self, "Lỗi lưu ảnh", f"Không thể lưu file ảnh: {e}")

    # ==================== ĐÁNH GIÁ & MA TRẬN NHẦM LẪN ====================

    def _open_confusion_dialog(self):
        """Mở trang Ma trận nhầm lẫn tính từ các video đã chạy phân tích."""
        if self.ai_is_playing:
            self._pause_ai_video()
        dlg = ConfusionMatrixDialog(history=self.history, out_dir=OUTPUT_DIR / "ket_qua_danh_gia", parent=self)
        dlg.exec()
        dlg.deleteLater()

    # ==================== TIỆN ÍCH & GIAO DIỆN THEME ====================

    def _fmt_time(self, seconds: float) -> str:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Chỉ co giãn lại khung đã có; chạy lại AI ở đây sẽ cộng dồn thời gian ngửa khi đang tạm dừng
        if self.current_input_frame is not None:
            self._show_frame(self.current_input_frame, self.lbl_input_screen, self.stack_input)
        if self.current_ai_frame is not None:
            self._show_frame(self.current_ai_frame, self.lbl_output_screen, self.stack_output)

    def _apply_modern_theme(self):
        self.setStyleSheet("""
            * {
                font-family: "Segoe UI", "Inter", "Arial", sans-serif;
                outline: none;
            }
            #CentralWidget {
                background-color: #F8FAFC;
            }
            #TopBarCard {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
            }
            #BrandTitle {
                font-size: 16px;
                font-weight: 800;
                color: #0F5132;
                letter-spacing: -0.3px;
            }
            #BrandDesc {
                font-size: 11px;
                color: #64748B;
                font-weight: 500;
            }
            #BtnUpload {
                background-color: #16A34A;
                color: #FFFFFF;
                font-size: 12px;
                font-weight: 700;
                border: none;
                border-radius: 8px;
                padding: 6px 18px;
            }
            #BtnUpload:hover {
                background-color: #15803D;
            }
            #ChkQuickDemo {
                color: #334155;
                font-size: 12px;
                font-weight: 600;
                padding-left: 6px;
            }
            #ScreenCard {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
            }
            #ScreenCardTitle {
                font-size: 13px;
                font-weight: 700;
                color: #0F5132;
            }
            #BadgePillMuted {
                background-color: #F1F5F9;
                color: #64748B;
                font-size: 11px;
                font-weight: 600;
                padding: 3px 10px;
                border-radius: 12px;
                border: 1px solid #E2E8F0;
            }
            #BadgePillActive {
                background-color: #F0FDF4;
                color: #15803D;
                font-size: 11px;
                font-weight: 700;
                padding: 3px 10px;
                border-radius: 12px;
                border: 1px solid #BBF7D0;
            }
            #StackViewport {
                background-color: #0B0F19;
                border: 1px solid #1E293B;
                border-radius: 12px;
            }
            #ScreenDisplay {
                background-color: #0B0F19;
                border-radius: 10px;
            }
            #EmptyTitle {
                font-size: 14px;
                font-weight: 800;
                color: #E2E8F0;
                letter-spacing: -0.2px;
            }
            #EmptySubtitle {
                font-size: 12px;
                color: #94A3B8;
                line-height: 1.4;
            }
            #FooterText {
                font-size: 11px;
                color: #64748B;
            }
            #SubControlCard {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
            }
            #BtnSubPlay {
                background-color: #16A34A;
                color: #FFFFFF;
                font-size: 11px;
                font-weight: 700;
                border: none;
                border-radius: 6px;
                padding: 6px 10px;
            }
            #BtnSubPlay:hover {
                background-color: #15803D;
            }
            #BtnAIPlay {
                background-color: #16A34A;
                color: #FFFFFF;
                font-size: 11px;
                font-weight: 700;
                border: none;
                border-radius: 6px;
                padding: 6px 12px;
            }
            #BtnAIPlay:hover {
                background-color: #15803D;
            }
            #BtnSubSecondary {
                background-color: #FFFFFF;
                color: #334155;
                font-size: 11px;
                font-weight: 600;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 6px 10px;
            }
            #BtnSubSecondary:hover {
                background-color: #F1F5F9;
                border-color: #94A3B8;
            }
            #SubSlider::groove:horizontal {
                height: 5px;
                background: #E2E8F0;
                border-radius: 2px;
            }
            #SubSlider::sub-page:horizontal {
                background: #16A34A;
                border-radius: 2px;
            }
            #SubSlider::handle:horizontal {
                background: #16A34A;
                border: 2px solid #FFFFFF;
                width: 14px;
                margin-top: -4px;
                margin-bottom: -4px;
                border-radius: 7px;
            }
            #SubTimeLabel {
                font-size: 11px;
                font-weight: 700;
                color: #0F5132;
                min-width: 80px;
            }
            #SubCombo {
                background-color: #FFFFFF;
                color: #334155;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 3px 6px;
                font-size: 11px;
                font-weight: 600;
            }
            #PanelCard {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
            }
            #PanelTitle {
                font-size: 12px;
                font-weight: 700;
                color: #0F5132;
            }
            QTableWidget {
                background-color: #FFFFFF;
                color: #334155;
                gridline-color: #F1F5F9;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                font-size: 11px;
            }
            QTableWidget::item {
                padding: 4px;
            }
            QTableWidget::item:alternate {
                background-color: #F8FAFC;
            }
            QHeaderView::section {
                background-color: #F1F5F9;
                color: #475569;
                border: 1px solid #E2E8F0;
                padding: 4px 6px;
                min-height: 28px;
                font-size: 11px;
                font-weight: 700;
            }
            QScrollBar:vertical {
                border: none;
                background: #F1F5F9;
                width: 8px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #CBD5E1;
                min-height: 20px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background: #94A3B8;
            }
        """)


def main():
    app = QApplication(sys.argv)
    window = DuckCVDemoApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
