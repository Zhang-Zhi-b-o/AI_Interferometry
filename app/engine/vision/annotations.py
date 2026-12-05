"""检测标注样式；Qt 预览、单帧图片及录像共享类别配色。"""
from __future__ import annotations
import math

STYLES = {
    "zero_order": ("零级条纹", "#22c55e"),
    "near_fringe": ("近场条纹", "#3b82f6"),
    "far_fringe": ("远场条纹", "#f59e0b"),
    "end_blur": ("端部模糊", "#f59e0b"),
    "middle_blur": ("中间模糊", "#a855f7"),
    "sodium_clear": ("钠灯条纹清晰", "#22c55e"),
    "sodium_blur": ("钠灯条纹模糊", "#f59e0b"),
    "sodium_transition": ("钠灯条纹过渡", "#38bdf8"),
    "sodium_unknown": ("钠灯当前画面无法判断", "#94a3b8"),
}


def detection_style(name, confidence=None, *, chinese=False, compact=False):
    name = str(name or "unknown")
    title, color = STYLES.get(name, (name, "#c084fc"))
    text = f"{title} ({name})" if chinese and title != name else name
    if compact:
        titles = ({"zero_order": "中心", "near_fringe": "非中心", "far_fringe": "远场"}
                  if chinese else {"zero_order": "C", "near_fringe": "N", "far_fringe": "F"})
        text = titles.get(name, title if chinese else name)
    return text, color


def detection_order(boxes, names):
    """Draw the center last, independently of model confidence/order."""
    return sorted(range(len(boxes)), key=lambda i: i < len(names) and names[i] == "zero_order")


def visible_detection_indices(boxes, names=(), confs=()):
    """中心类只显示最高分框，其他类别和无类别的手动 ROI 保留显示。"""
    if not len(names):
        return list(range(len(boxes)))
    centers = [i for i in range(min(len(boxes), len(names))) if names[i] == "zero_order"]
    others = [i for i in range(len(boxes)) if i >= len(names) or names[i] != "zero_order"]
    if not centers:
        return others

    def score(index):
        value = float(confs[index]) if index < len(confs) else 0.0
        return value if math.isfinite(value) else float("-inf")

    return others + [max(centers, key=score)]


def draw_detections(frame, boxes, names=(), confs=()):
    """在 BGR 图像上绘制模型原始类别名称，避免 OpenCV 中文字体缺字。"""
    import cv2

    height, width = frame.shape[:2]
    for index in visible_detection_indices(boxes, names, confs):
        box = boxes[index]
        x1, y1, x2, y2 = map(int, box[:4])
        name = names[index] if index < len(names) else "unknown"
        confidence = confs[index] if index < len(confs) else None
        text, color = detection_style(name, confidence, compact=True)
        rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
        bgr = rgb[::-1]
        cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 2)
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .42, 1)
        tx = max(0, min(x1, width-tw-8))
        ty = max(th+baseline+6, min(y1, height-1))
        cv2.rectangle(frame, (tx, ty-th-baseline-6), (min(width-1, tx+tw+8), ty), bgr, -1)
        cv2.putText(frame, text, (tx+4, ty-baseline-3), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (10, 15, 20), 1, cv2.LINE_AA)
    return frame
