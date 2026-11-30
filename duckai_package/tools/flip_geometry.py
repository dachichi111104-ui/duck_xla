"""Quy tắc hình học "lật ngửa" dùng chung: so khớp box thân (than) với các box chân (chan).

Mô hình YOLO chỉ phát hiện 2 lớp (than, chan). "Lật ngửa" là suy luận hình học từ vị trí
tương đối giữa box chân và box thân, nên sửa ngưỡng/luật ở đây KHÔNG cần train lại model.

HƯỚNG THÂN VỊT (ngang / dọc / vuông) - vì sao không dùng được 1 công thức cho tất cả
-----------------------------------------------------------------------------------
Box thân là hình chữ nhật song song trục ảnh nên nó cho biết trục dài của vịt:

* ``H`` (ngang, rộng/cao >= ``orient_ratio``): trục dài của vịt nằm ngang ảnh, trục "bên hông"
  của thân là trục Y ảnh. Nhìn nghiêng thì trọng lực song song trục Y => "chân cao hơn thân"
  (y_rule) có ý nghĩa vật lý đầy đủ.
* ``V`` (dọc, cao/rộng >= ``orient_ratio``): trục dài nằm dọc ảnh, trục "bên hông" là trục X.
  Chân bình thường nằm gọn dưới thân hoặc ở đầu đuôi (dọc theo trục dài). Nếu vịt quay đầu xuống
  dưới ảnh thì đuôi/chân tự nhiên nằm ở nửa trên box => y_rule "chân cao hơn tâm thân" sẽ báo
  GIẢ. Với box dọc, tín hiệu đáng tin là chân lòi RA HAI BÊN/MỘT BÊN thân theo trục X
  (flank / protrude), còn y_rule chỉ tính khi chân nhô hẳn lên sát mép trên của box.
* ``S`` (vuông, ở giữa 2 ngưỡng - vịt nằm chéo hoặc đang cuộn): không biết trục dài, dùng luật
  cũ + xét bên hông ở cả 2 trục.

Các tín hiệu (chỉ cần 1 tín hiệu đúng là khung hình đó bị coi là "nghi lật ngửa"):

1. ``y_rule``   - chân nằm CAO hơn thân (H/S: tâm chân cao hơn tâm thân; V: chân nằm ở vùng sát
                  mép trên box).
2. ``span``     - 2 chân dang rất rộng so với bề ngang thân (luật cũ, ngưỡng cao).
3. ``flank``    - 2 box chân nằm HAI BÊN trục thân, xét theo trục bên hông (V: trục X; H: trục Y;
                  S: cả hai) và theo trục X cũ (nhìn từ trên xuống, vịt ngửa bụng dang chân).
4. ``protrude`` - (mới, chỉ box dọc V/S) từ 2 chân trở lên có TÂM nằm ngoài mép bên của thân.
5. ``overlap``  - từ 2 box chân trở lên nằm ĐÈ lên box thân (chân co lên che bụng).

Module chỉ dùng thư viện chuẩn để dùng được cả trong app (PyQt) lẫn gói duckai_package.
Box có dạng (x1, y1, x2, y2).
"""

from __future__ import annotations

from dataclasses import dataclass

Box = tuple[float, float, float, float]

ORIENT_H = "H"  # thân nằm ngang
ORIENT_V = "V"  # thân nằm dọc
ORIENT_S = "S"  # gần vuông / không rõ trục


@dataclass(frozen=True)
class FlipGeometryConfig:
    margin: float = 0.25
    """Y rule: tâm chân phải cao hơn tâm thân ít nhất margin * chiều cao thân (box ngang/vuông)."""

    span_ratio: float = 1.15
    """Span rule cũ: khoảng cách ngang 2 tâm chân / bề ngang thân."""

    flank_min_offset: float = 0.25
    """Flank rule: mỗi chân phải lệch khỏi trục thân ít nhất giá trị này * kích thước thân (theo trục xét)."""

    flank_span_ratio: float = 0.75
    """Flank rule: khoảng cách giữa chân xa nhất 2 bên / kích thước thân (theo trục xét)."""

    overlap_min: float = 0.60
    """Overlap rule: tỉ lệ diện tích box chân nằm trong box thân để tính là "đè lên thân"."""

    overlap_min_legs: int = 2
    """Overlap rule: số box chân tối thiểu cùng đè lên thân."""

    orient_ratio: float = 1.2
    """Phân loại hướng: rộng/cao >= giá trị này => H; cao/rộng >= giá trị này => V; còn lại => S."""

    top_zone: float = 0.15
    """Y rule cho box DỌC: tâm chân phải nằm trong top_zone * chiều cao thân tính từ mép trên (hoặc cao hơn)."""

    protrude_min: float = 0.45
    """Protrude rule (box dọc/vuông): |lệch ngang tâm chân| / bề ngang thân >= giá trị này
    (0.5 = tâm chân đúng mép thân)."""

    protrude_min_legs: int = 2
    """Protrude rule: số chân tối thiểu lòi ra ngoài thân."""


DEFAULT_CONFIG = FlipGeometryConfig()


@dataclass(frozen=True)
class FlipVerdict:
    flipped: bool
    reason: str  # "", "y_rule", "span", "flank", "protrude", "overlap" (có thể ghép bằng "+")
    y_diff: float = 0.0  # than_cy - chan_cy (pixel, dương = chân cao hơn thân)
    span_val: float = 0.0  # khoảng cách ngang 2 chân / bề ngang thân (luật cũ)
    flank_span: float = 0.0  # khoảng cách chân trái nhất .. phải nhất khi chân ở 2 bên thân
    overlap_legs: int = 0  # số chân đè lên thân
    num_chans: int = 0
    orientation: str = ORIENT_S  # "H" | "V" | "S"
    protrude_legs: int = 0  # số chân lòi ra ngoài mép bên của thân


def classify_orientation(body: Box, ratio: float = DEFAULT_CONFIG.orient_ratio) -> str:
    """Hướng trục dài của thân vịt theo tỉ lệ box: ``H`` ngang, ``V`` dọc, ``S`` gần vuông."""
    bw = max(1e-6, body[2] - body[0])
    bh = max(1e-6, body[3] - body[1])
    if bw >= ratio * bh:
        return ORIENT_H
    if bh >= ratio * bw:
        return ORIENT_V
    return ORIENT_S


def body_scale(w: float, h: float) -> float:
    """Kích thước đặc trưng của thân KHÔNG phụ thuộc hướng (trung bình hình học rộng x cao).

    Dùng để chuẩn hóa mức di chuyển: chia cho chiều cao sẽ làm vịt nằm ngang (h nhỏ) trông "di chuyển
    nhiều" hơn vịt nằm dọc dù cùng số pixel.
    """
    return max(1e-6, (max(w, 0.0) * max(h, 0.0)) ** 0.5)


def _overlap_fraction(leg: Box, body: Box) -> float:
    """Tỉ lệ diện tích box chân nằm bên trong box thân (0..1)."""
    ix = max(0.0, min(leg[2], body[2]) - max(leg[0], body[0]))
    iy = max(0.0, min(leg[3], body[3]) - max(leg[1], body[1]))
    area = max(1e-6, (leg[2] - leg[0]) * (leg[3] - leg[1]))
    return (ix * iy) / area


def _flank(offsets: list[float], cfg: FlipGeometryConfig) -> float:
    """Trả về khoảng cách giữa chân xa nhất 2 bên nếu có chân ở cả 2 bên và dang đủ rộng, ngược lại 0."""
    low = [d for d in offsets if d <= -cfg.flank_min_offset]
    high = [d for d in offsets if d >= cfg.flank_min_offset]
    if low and high:
        span = max(high) - min(low)
        if span >= cfg.flank_span_ratio:
            return span
    return 0.0


def evaluate_flip(body: Box, legs: list[Box], cfg: FlipGeometryConfig = DEFAULT_CONFIG) -> FlipVerdict:
    """Đánh giá 1 khung hình: vịt (box thân ``body``) có đang lật ngửa không, dựa trên các box chân đã ghép."""
    bw = max(1e-6, body[2] - body[0])
    bh = max(1e-6, body[3] - body[1])
    bcx = (body[0] + body[2]) / 2.0
    bcy = (body[1] + body[3]) / 2.0
    orient = classify_orientation(body, cfg.orient_ratio)

    if not legs:
        return FlipVerdict(False, "", orientation=orient)

    reasons: list[str] = []

    leg_dx = [((c[0] + c[2]) / 2.0 - bcx) / bw for c in legs]  # lệch theo trục X, chuẩn hóa bằng bề ngang
    leg_dy = [((c[1] + c[3]) / 2.0 - bcy) / bh for c in legs]  # lệch theo trục Y, chuẩn hóa bằng chiều cao

    # 1. Y rule: chân cao hơn thân (trọng lực theo trục Y ảnh).
    closest = min(legs, key=lambda c: abs((c[0] + c[2]) / 2.0 - bcx))
    leg_cy = (closest[1] + closest[3]) / 2.0
    y_diff = bcy - leg_cy
    if orient == ORIENT_V:
        # Box dọc: chân ở nửa trên thường chỉ là đuôi/chân của vịt quay đầu xuống => chỉ tính khi
        # chân nhô sát mép trên box (hoặc vượt lên trên) như vịt bị nhấc ngược/chân chổng lên.
        if leg_cy <= body[1] + cfg.top_zone * bh:
            reasons.append("y_rule")
    elif leg_cy < bcy - cfg.margin * bh:
        reasons.append("y_rule")

    # 2. Span rule cũ: 2 chân dang rất rộng theo trục X.
    span_val = 0.0
    if len(legs) >= 2:
        span_val = max(leg_dx) - min(leg_dx)
        if span_val >= cfg.span_ratio:
            reasons.append("span")

    # 3. Flank rule: có chân ở cả 2 bên trục thân và 2 chân dang đủ rộng.
    #    Luôn xét theo X (luật cũ); thêm trục bên hông theo hướng thân: H -> Y, S -> cả X và Y.
    flank_span = _flank(leg_dx, cfg)
    if orient != ORIENT_V:
        flank_span = max(flank_span, _flank(leg_dy, cfg))
    if flank_span > 0.0:
        reasons.append("flank")

    # 4. Protrude rule (box dọc/vuông): chân lòi ra ngoài mép bên của thân theo trục X.
    protrude_legs = 0
    if orient != ORIENT_H:
        protrude_legs = sum(1 for d in leg_dx if abs(d) >= cfg.protrude_min)
        if protrude_legs >= cfg.protrude_min_legs:
            reasons.append("protrude")

    # 5. Overlap rule: nhiều chân cùng đè lên thân.
    overlap_legs = sum(1 for c in legs if _overlap_fraction(c, body) >= cfg.overlap_min)
    if overlap_legs >= cfg.overlap_min_legs:
        reasons.append("overlap")

    return FlipVerdict(
        flipped=bool(reasons),
        reason="+".join(reasons),
        y_diff=y_diff,
        span_val=span_val,
        flank_span=flank_span,
        overlap_legs=overlap_legs,
        num_chans=len(legs),
        orientation=orient,
        protrude_legs=protrude_legs,
    )


def assign_legs_to_bodies(
    bodies: list[Box],
    legs: list[Box],
    max_dx_ratio: float = 1.2,
    max_dy_ratio: float = 1.0,
) -> list[list[int]]:
    """Ghép mỗi box chân vào đúng 1 box thân. Trả về, cho từng thân, danh sách chỉ số chân.

    Ưu tiên thân CHỨA tâm chân (tránh "cướp" chân của vịt đang đè lên nhau); nếu không có thân nào
    chứa thì lấy thân gần nhất theo khoảng cách chuẩn hóa trong giới hạn (max_dx_ratio, max_dy_ratio).
    Khoảng cách chuẩn hóa theo từng trục nên không phụ thuộc hướng ngang/dọc của thân.
    """
    assigned: list[list[int]] = [[] for _ in bodies]
    info = []
    for b in bodies:
        w = max(1e-6, b[2] - b[0])
        h = max(1e-6, b[3] - b[1])
        info.append(((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, w, h))

    for li, leg in enumerate(legs):
        lx = (leg[0] + leg[2]) / 2.0
        ly = (leg[1] + leg[3]) / 2.0
        best_in, best_in_d = None, float("inf")
        best_near, best_near_d = None, float("inf")
        for bi, (cx, cy, w, h) in enumerate(info):
            dx = abs(lx - cx) / w
            dy = abs(ly - cy) / h
            d = dx + dy
            if dx <= 0.5 and dy <= 0.5 and d < best_in_d:  # tâm chân nằm trong box thân
                best_in, best_in_d = bi, d
            if dx <= max_dx_ratio and dy <= max_dy_ratio and d < best_near_d:
                best_near, best_near_d = bi, d
        target = best_in if best_in is not None else best_near
        if target is not None:
            assigned[target].append(li)
    return assigned
