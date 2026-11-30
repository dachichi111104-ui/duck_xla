"""
Lõi xử lý Thị giác máy tính: YOLOv8n + BoT-SORT + Spatial-Temporal Rules
Dành riêng cho đồ án Xử lý ảnh và Thị giác máy tính.
"""
from __future__ import annotations

from collections import deque, defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch

from ultralytics import YOLO

from duckai_package.tools.flip_geometry import FlipGeometryConfig, assign_legs_to_bodies, body_scale, evaluate_flip


class DuckCVDetector:
    def __init__(
        self,
        model_path: str | Path,
        tracker_config: str | Path,
        conf_thresh: float = 0.30,  # ngưỡng tin cậy vận hành (báo cáo 3.3.2: conf >= 0.30)
        margin: float = 0.25,
        span_ratio: float = 1.15,
        move_thresh: float = 0.35,
        suspect_sec: float = 1.0,  # Lật ngửa: tích lũy >= 1.0s -> NGHI VẤN
        alert_sec: float = 2.5,    # Lật ngửa: tích lũy >= 2.5s -> CẢNH BÁO NGUY CẤP (30s/40s là nhánh tách đàn, không dùng ở đây)
        flank_min_offset: float = 0.25,  # chân lệch khỏi trục thân >= 0.25 * bề ngang thân
        flank_span_ratio: float = 0.75,  # 2 chân dang 2 bên thân >= 0.75 * bề ngang thân
        overlap_min: float = 0.60,       # >= 60% diện tích box chân nằm trong box thân = chân đè lên thân
        overlap_min_legs: int = 2,
        leg_hold_frames: int = 15,       # giữ trạng thái cũ tối đa N khung khi chân bị che/mờ
        handover_max_gap_sec: float = 1.5,  # chỉ kế thừa bộ đếm từ track vừa mới mất trong vòng N giây
    ):
        self.model_path = str(model_path)
        self.tracker_config = str(tracker_config)
        self.conf_thresh = conf_thresh
        self.margin = margin
        self.span_ratio = span_ratio
        self.move_thresh = move_thresh
        self.geometry_cfg = FlipGeometryConfig(
            margin=margin,
            span_ratio=span_ratio,
            flank_min_offset=flank_min_offset,
            flank_span_ratio=flank_span_ratio,
            overlap_min=overlap_min,
            overlap_min_legs=overlap_min_legs,
        )
        self.leg_hold_frames = leg_hold_frames
        self.handover_max_gap_sec = handover_max_gap_sec
        self.suspect_sec = suspect_sec
        self.alert_sec = alert_sec

        self.model = YOLO(self.model_path)
        self.flip_history = defaultdict(lambda: deque(maxlen=30))
        self.pos_history = defaultdict(lambda: deque(maxlen=30))
        self.size_history = defaultdict(lambda: deque(maxlen=30))
        self.alert_start_times = {}  # track_id -> first_flipped_timestamp
        self.track_time_inverted = defaultdict(float)
        self.last_flip_state = {}  # track_id -> (is_flipped, reason) lần cuối nhìn thấy chân
        self.leg_miss_frames = defaultdict(int)  # track_id -> số khung liên tiếp không thấy chân
        self.last_seen_frame = {}  # track_id -> frame_idx lần cuối xuất hiện

        # Mapping tên lớp từ model
        self.names = self.model.names

    def reset(self):
        """Đặt lại bộ đếm theo dõi khi chuyển video hoặc tua lại từ đầu."""
        self.flip_history.clear()
        self.pos_history.clear()
        self.size_history.clear()
        self.alert_start_times.clear()
        self.track_time_inverted.clear()
        self.last_flip_state.clear()
        self.leg_miss_frames.clear()
        self.last_seen_frame.clear()
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            for tracker in getattr(self.model.predictor, "trackers", []):
                tracker.reset()

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        fps: float = 25.0,
        demo_quick_alert: bool = False
    ) -> tuple[np.ndarray, dict]:
        """
        Xử lý 1 khung hình qua pipeline:
        YOLOv8 -> BoT-SORT -> Phân tích hình học chân/thân -> Chuỗi thời gian.
        Trả về: (annotated_frame, stats_dict)
        """
        if frame is None:
            return frame, {}

        h, w = frame.shape[:2]
        out_frame = frame.copy()
        current_time = frame_idx / fps if fps > 0 else 0.0

        # Độ dày viền và kích cỡ font chữ tỉ lệ theo kích thước ảnh (định nghĩa toàn cục cho cả khung hình)
        base_dim = max(h, w)
        box_thick = max(3, int(base_dim / 350))
        font_scale = max(0.60, min(1.0, base_dim / 1400.0))
        txt_thick = max(2, int(font_scale * 2.2))

        # Ngưỡng thời gian: Hỗ trợ linh hoạt chế độ demo nhanh và giám sát tiêu chuẩn
        if demo_quick_alert:
            effective_suspect_sec = 0.8
            effective_alert_sec = 2.0
        else:
            effective_suspect_sec = self.suspect_sec
            effective_alert_sec = self.alert_sec

        # 1. Chạy YOLOv8 Tracking với BoT-SORT (Bọc an toàn chống lỗi oneDNN / Memory trên Windows CPU)
        frame_input = np.ascontiguousarray(frame)
        results = None

        try:
            with torch.inference_mode():
                results = self.model.track(
                    frame_input,
                    conf=self.conf_thresh,
                    persist=True,
                    tracker=self.tracker_config,
                    verbose=False,
                    imgsz=640
                )[0]
        except Exception as e:
            err_str = str(e).lower()
            try:
                # Nếu oneDNN gặp lỗi primitive, tắt tạm thời và chạy lại
                if "primitive" in err_str and hasattr(torch.backends, "mkldnn"):
                    torch.backends.mkldnn.enabled = False
                with torch.inference_mode():
                    results = self.model.track(
                        frame_input,
                        conf=self.conf_thresh,
                        persist=True,
                        tracker=self.tracker_config,
                        verbose=False,
                        imgsz=640
                    )[0]
            except Exception:
                # Nếu tracking BoT-SORT vẫn lỗi, fallback sang inference phát hiện thuần
                try:
                    with torch.inference_mode():
                        results = self.model.predict(
                            frame_input,
                            conf=self.conf_thresh,
                            verbose=False,
                            imgsz=640
                        )[0]
                except Exception as final_e:
                    print(f"[DuckCVDetector WARNING] Khong the chay inference frame #{frame_idx}: {final_e}")
                    results = None

        boxes = []
        if results is not None and getattr(results, "boxes", None) is not None and len(results.boxes) > 0:
            track_ids = getattr(results.boxes, "id", None)
            for i, box in enumerate(results.boxes):
                cls_id = int(box.cls[0])
                cls_name = self.names.get(cls_id, str(cls_id))
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                # Phát hiện chưa được tracker cấp ID: dùng ID âm tạm thời để không trùng ID thật
                # (nếu trùng, nó sẽ cộng dồn/xóa nhầm bộ đếm của con vịt khác).
                tid = int(track_ids[i]) if track_ids is not None and track_ids[i] is not None else -(i + 1)
                boxes.append({
                    "cls": cls_name,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "track_id": tid,
                    "conf": conf
                })

        than_boxes = [b for b in boxes if b["cls"] == "than"]
        chan_boxes = [b for b in boxes if b["cls"] == "chan"]

        # 2. Chuẩn bị thông tin thân vịt
        than_info = []
        for than in than_boxes:
            x1, y1, x2, y2 = than["x1"], than["y1"], than["x2"], than["y2"]
            than_info.append({
                "box": than,
                "track_id": than["track_id"],
                "cx": (x1 + x2) / 2.0,
                "cy": (y1 + y2) / 2.0,
                "w": max(1, x2 - x1),
                "h": max(1, y2 - y1),
                "conf": than["conf"],
                "chans": [],
            })

        # 3. Ghép cặp chân vào thân (ưu tiên thân chứa tâm chân; chuẩn hóa theo từng trục nên
        #    không phụ thuộc vịt nằm ngang hay dọc)
        assigned = assign_legs_to_bodies(
            [(t["box"]["x1"], t["box"]["y1"], t["box"]["x2"], t["box"]["y2"]) for t in than_info],
            [(c["x1"], c["y1"], c["x2"], c["y2"]) for c in chan_boxes],
        )
        for i, leg_idx in enumerate(assigned):
            than_info[i]["chans"] = [chan_boxes[j] for j in leg_idx]

        # 4. Phân tích hình học & thời gian cho từng cá thể
        track_metrics = []
        risky_track_ids = set()
        alert_track_ids = set()
        active_ids = {t["track_id"] for t in than_info}

        # Kế thừa bám vết nếu BoT-SORT bị đổi ID do bàn tay che khuất hoặc va chạm (Spatial Handover)
        for t in than_info:
            tid = t["track_id"]
            # Chỉ ID MỚI xuất hiện mới có thể là con vịt bị đổi ID. Con vịt đang được bám vết sẵn
            # mà đứng gần vị trí track vừa mất thì không được thừa hưởng bộ đếm (báo động giả).
            if tid < 0 or tid in self.last_seen_frame:
                continue
            than_cx, than_cy, than_h, than_w = t["cx"], t["cy"], t["h"], t["w"]
            cur_time = self.track_time_inverted[tid]
            max_gap_frames = max(1, int(self.handover_max_gap_sec * fps)) if fps > 0 else 45
            for old_tid, old_pos_list in list(self.pos_history.items()):
                # Chỉ kế thừa từ track VỪA MẤT (không còn trong khung này, mất < handover_max_gap_sec).
                # Nếu không giới hạn, vịt bình thường đi ngang vị trí cũ của 1 con lật ngửa đã biến mất
                # từ lâu (hoặc sau khi cắt cảnh) sẽ bị thừa hưởng bộ đếm và báo động giả.
                if old_tid != tid and old_tid not in active_ids and len(old_pos_list) > 0:
                    if frame_idx - self.last_seen_frame.get(old_tid, -10**9) > max_gap_frames:
                        continue
                    old_time = self.track_time_inverted[old_tid]
                    if old_time > cur_time:
                        last_cx, last_cy = old_pos_list[-1]
                        dist = np.hypot(than_cx - last_cx, than_cy - last_cy)
                        if dist < max(than_h, than_w) * 0.85:
                            self.track_time_inverted[tid] = old_time
                            self.track_time_inverted[old_tid] = 0.0  # bộ đếm đã chuyển sang ID mới
                            cur_time = old_time
                            if old_tid in self.flip_history and len(self.flip_history[old_tid]) > len(self.flip_history[tid]):
                                self.flip_history[tid] = deque(self.flip_history[old_tid], maxlen=30)
                            break

        for t in than_info:
            tid = t["track_id"]
            active_ids.add(tid)
            self.last_seen_frame[tid] = frame_idx
            than_cx, than_cy, than_h, than_w = t["cx"], t["cy"], t["h"], t["w"]
            chans = t["chans"]

            # Quy tắc hình học dùng chung (xem duckai_package/tools/flip_geometry.py):
            #   y_rule  : chân cao hơn thân (nhìn nghiêng)
            #   span    : 2 chân dang rất rộng
            #   flank   : 2 box chân nằm 2 bên trục thân (nhìn từ trên, vịt ngửa bụng)
            #   overlap : >= 2 box chân đè lên box thân
            body_xyxy = (t["box"]["x1"], t["box"]["y1"], t["box"]["x2"], t["box"]["y2"])
            leg_xyxy = [(c["x1"], c["y1"], c["x2"], c["y2"]) for c in chans]
            verdict = evaluate_flip(body_xyxy, leg_xyxy, self.geometry_cfg)
            y_diff = verdict.y_diff
            span_val = verdict.span_val
            is_flipped_frame = verdict.flipped
            flip_reason = verdict.reason

            if chans:
                self.last_flip_state[tid] = (verdict.flipped, verdict.reason)
                self.leg_miss_frames[tid] = 0
            else:
                # Chân bị tay/mờ che trong thời gian ngắn: giữ trạng thái cũ thay vì reset về "bình thường".
                self.leg_miss_frames[tid] += 1
                prev = self.last_flip_state.get(tid)
                if prev is not None and self.leg_miss_frames[tid] <= self.leg_hold_frames:
                    is_flipped_frame, flip_reason = prev[0], (prev[1] + "(giữ)" if prev[1] else "")

            # Cập nhật lịch sử
            self.flip_history[tid].append(is_flipped_frame)
            self.pos_history[tid].append((than_cx, than_cy))
            self.size_history[tid].append(body_scale(than_w, than_h))

            # Kiểm tra bất động (Immobility Check)
            positions = np.array(self.pos_history[tid])
            is_still = True
            if len(positions) >= 5:
                std_x, std_y = positions[:, 0].std(), positions[:, 1].std()
                # Chuẩn hóa theo kích thước thân không phụ thuộc hướng (không chia riêng cho chiều cao)
                move_ratio = (std_x + std_y) / 2.0 / body_scale(than_w, than_h)
                is_still = move_ratio < self.move_thresh

            # Tỷ lệ lật ngửa trong cửa sổ
            hist = self.flip_history[tid]
            flip_ratio = sum(hist) / len(hist) if hist else 0.0
            is_currently_at_risk = (flip_ratio >= 0.70) and is_still and (len(hist) >= 3)

            # Cập nhật thời gian tích lũy
            time_delta = 1.0 / fps if fps > 0 else 0.04
            if is_currently_at_risk:
                self.track_time_inverted[tid] += time_delta
            else:
                self.track_time_inverted[tid] = max(0.0, self.track_time_inverted[tid] - time_delta * 0.25)

            inv_sec = self.track_time_inverted[tid]

            # Xác định trạng thái chẩn đoán
            if inv_sec >= effective_alert_sec:
                status_label = "LẬT NGỬA (NGUY CẤP)"
                health_level = "ALERT"  # Đỏ
                risky_track_ids.add(tid)
                alert_track_ids.add(tid)
            elif inv_sec >= effective_suspect_sec:
                status_label = "NGHI VẤN CO GIẬT"
                health_level = "SUSPECT"  # Cam/Vàng
                risky_track_ids.add(tid)
            else:
                status_label = "BÌNH THƯỜNG"
                health_level = "NORMAL"  # Xanh

            track_metrics.append({
                "track_id": tid,
                "status": status_label,
                "level": health_level,
                "conf": t["conf"],
                "inv_sec": round(inv_sec, 1),
                "cx": int(than_cx),
                "cy": int(than_cy),
                "w": int(than_w),
                "h": int(than_h),
                "span_ratio": round(max(span_val, verdict.flank_span), 2),
                "y_diff": round(y_diff, 1),
                "num_chans": len(chans),
                "flip_reason": flip_reason,
                "orientation": verdict.orientation,
                "flipped_now": bool(is_flipped_frame)
            })

            # 5. Vẽ Bounding Box & Badge lên khung hình với kích thước thích ứng độ phân giải
            box = t["box"]
            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]


            if health_level == "ALERT":
                box_color = (0, 0, 230)       # Đỏ rực
                text_color = (255, 255, 255)
            elif health_level == "SUSPECT":
                box_color = (0, 165, 255)     # Cam vàng
                text_color = (0, 0, 0)
            else:
                box_color = (34, 150, 46)     # Xanh lá Emerald đậm
                text_color = (255, 255, 255)

            cv2.rectangle(out_frame, (x1, y1), (x2, y2), box_color, box_thick)

            # Badge thông tin to rõ nét
            id_text = tid if tid >= 0 else "?"
            badge_text = f"ID:#{id_text} | {status_label} | {t['conf']:.0%}"
            if inv_sec > 0.5:
                badge_text += f" ({inv_sec:.1f}s)"

            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), baseline = cv2.getTextSize(badge_text, font, font_scale, txt_thick)

            badge_h = th + 12
            badge_w = tw + 14
            badge_y1 = max(42, y1 - badge_h)
            badge_y2 = badge_y1 + badge_h
            # Box sát mép phải: dịch badge sang trái để chữ không bị cắt
            badge_x1 = max(0, min(x1, w - badge_w - 2))
            badge_x2 = min(w - 2, badge_x1 + badge_w)

            # Nền badge
            cv2.rectangle(out_frame, (badge_x1, badge_y1), (badge_x2, badge_y2), box_color, -1)
            # Viền badge trắng nổi bật
            cv2.rectangle(out_frame, (badge_x1, badge_y1), (badge_x2, badge_y2), (255, 255, 255), 1)
            # Chữ badge sắc nét
            cv2.putText(
                out_frame,
                badge_text,
                (badge_x1 + 7, badge_y1 + th + 6),
                font,
                font_scale,
                text_color,
                txt_thick,
                lineType=cv2.LINE_AA
            )

        # 6. Vẽ các hộp chân phát hiện được với nhãn rõ ràng
        for chan in chan_boxes:
            cx1, cy1, cx2, cy2 = chan["x1"], chan["y1"], chan["x2"], chan["y2"]
            chan_thick = max(2, int(box_thick * 0.7))
            cv2.rectangle(out_frame, (cx1, cy1), (cx2, cy2), (0, 140, 255), chan_thick)
            chan_text = f"chan {chan['conf']:.0%}"
            (ctw, cth), _ = cv2.getTextSize(chan_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            label_y2 = max(42 + cth + 6, cy1)  # không để nhãn chui vào dưới banner trên cùng
            cv2.rectangle(out_frame, (cx1, label_y2 - cth - 6), (cx1 + ctw + 6, label_y2), (0, 140, 255), -1)
            cv2.putText(
                out_frame,
                chan_text,
                (cx1 + 3, label_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                lineType=cv2.LINE_AA
            )

        # 7. Vẽ OSD Banner trên đầu khung hình Output
        banner_h = 42
        cv2.rectangle(out_frame, (0, 0), (w, banner_h), (20, 24, 22), -1)
        banner_color = (0, 0, 220) if risky_track_ids else (46, 125, 50)
        cv2.line(out_frame, (0, banner_h), (w, banner_h), banner_color, 2)

        osd_left = f"FRAME #{frame_idx:04d} | TIME: {current_time:05.2f}s | FPS: {fps:.1f}"
        osd_right = f"TONG SO VIT: {len(than_info)}  |  BAT THUONG: {len(risky_track_ids)}"

        osd_scale = max(0.55, min(0.85, base_dim / 1500.0))
        # Đo bề rộng thật của chữ; thu nhỏ cho tới khi 2 cụm chữ không bị cắt hoặc đè nhau
        while True:
            left_w = cv2.getTextSize(osd_left, cv2.FONT_HERSHEY_SIMPLEX, osd_scale, 1)[0][0]
            right_w = cv2.getTextSize(osd_right, cv2.FONT_HERSHEY_SIMPLEX, osd_scale, 1)[0][0]
            if left_w + right_w + 48 <= w or osd_scale <= 0.3:
                break
            osd_scale -= 0.05

        cv2.putText(out_frame, osd_left, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, osd_scale, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            out_frame,
            osd_right,
            (max(10, w - right_w - 14), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            osd_scale,
            (0, 180, 255) if risky_track_ids else (120, 240, 120),
            1,
            cv2.LINE_AA
        )

        # ID âm chỉ có nghĩa trong 1 khung hình: không giữ trạng thái sang khung sau
        for tid in [t["track_id"] for t in than_info if t["track_id"] < 0]:
            for state in (self.flip_history, self.pos_history, self.size_history, self.track_time_inverted,
                          self.last_flip_state, self.leg_miss_frames, self.last_seen_frame):
                state.pop(tid, None)

        stats = {
            "frame_idx": frame_idx,
            "current_time": current_time,
            "total_ducks": len(than_info),
            "normal_count": len(than_info) - len(risky_track_ids),
            "abnormal_count": len(risky_track_ids),
            "tracks": track_metrics,
            "has_alert": len(risky_track_ids) > 0,  # gồm cả NGHI VẤN; cảnh báo đỏ xem alert_count
            "alert_count": len(alert_track_ids),
            "suspect_count": len(risky_track_ids) - len(alert_track_ids),
        }

        return out_frame, stats
