"""
Cấu hình đường dẫn để chạy được cả khi nằm trong dự án chính (wild_duck_farm/duck_cv_project)
lẫn khi clone riêng repo này (thư mục mang tên bất kỳ).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent

# Trong dự án chính dùng ../duckai_package; bản clone riêng dùng ./duckai_package đi kèm.
# ROOT_DIR cũng là nơi chứa thư mục evidence/ và ket_qua_danh_gia/.
ROOT_DIR = APP_DIR.parent if (APP_DIR.parent / "duckai_package").is_dir() else APP_DIR

# Kết quả sinh ra khi chạy (evidence/, ket_qua_danh_gia/) luôn nằm TRONG thư mục này, không ghi ra thư mục cha.
OUTPUT_DIR = APP_DIR

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Cho phép `import duck_cv_project.xxx` dù thư mục clone mang tên khác (vd. duck_xla-main)
if "duck_cv_project" not in sys.modules:
    _package = types.ModuleType("duck_cv_project")
    _package.__path__ = [str(APP_DIR)]
    sys.modules["duck_cv_project"] = _package
