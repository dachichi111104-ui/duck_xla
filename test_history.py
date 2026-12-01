"""Lịch sử các video đã chạy phân tích trong màn hình chính (dùng cho trang Ma trận nhầm lẫn).

Mỗi video chỉ giữ kết quả của lần chạy gần nhất. Nhãn thực tế được tự suy ra nếu video nằm trong thư mục
binh_thuong/ hoặc lat_ngua/; nếu không thì người dùng gán thủ công trong trang Ma trận nhầm lẫn.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from duck_cv_project.evaluation import label_from_folder


@dataclass
class TestRecord:
    path: str
    name: str
    tested_at: str
    pred_label: int                   # 1 = đã có cảnh báo đỏ trong video
    first_alert_sec: float | None
    max_inv_sec: float
    duration_sec: float
    true_label: int | None = None     # None = chưa gán nhãn


def guess_label(path: str | Path) -> int | None:
    """Suy nhãn từ tên các thư mục cha (binh_thuong / lat_ngua ...)."""
    for part in reversed(Path(path).parts[:-1]):
        lab = label_from_folder(part)
        if lab is not None:
            return lab
    return None


class TestHistory:
    def __init__(self, file: Path):
        self.file = Path(file)
        self.records: list[TestRecord] = []
        self.load()

    def load(self):
        self.records = []
        try:
            data = json.loads(self.file.read_text(encoding="utf-8"))
            self.records = [TestRecord(**d) for d in data]
        except (OSError, ValueError, TypeError):
            pass

    def save(self):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps([asdict(r) for r in self.records], ensure_ascii=False, indent=1),
                             encoding="utf-8")

    def add_run(self, path: str, pred_label: int, first_alert_sec: float | None,
                max_inv_sec: float, duration_sec: float):
        key = str(Path(path).resolve())
        old = next((r for r in self.records if r.path == key), None)
        rec = TestRecord(
            path=key, name=Path(path).name, tested_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            pred_label=pred_label, first_alert_sec=first_alert_sec, max_inv_sec=round(max_inv_sec, 2),
            duration_sec=round(duration_sec, 2),
            true_label=old.true_label if old and old.true_label is not None else guess_label(path),
        )
        self.records = [r for r in self.records if r.path != key] + [rec]
        self.save()

    def set_label(self, path: str, label: int | None):
        for r in self.records:
            if r.path == path:
                r.true_label = label
        self.save()

    def clear(self):
        self.records = []
        self.save()
