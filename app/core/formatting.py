"""Presentation precision; calculation records always retain their numeric values.

厚度显示保留几位小数是**可手动设置**的：界面上的「⑤ 计算厚度 → 结果小数位」调
:func:`set_thickness_decimals`，默认值来自 ``config.yaml`` 的
``measurement.thickness_decimals``。所有厚度显示（结果、表格、统计、导出、报告、
状态卡）共用这一个位数，原始数值始终不截断。
"""

THICKNESS_DECIMALS = 2
MIN_THICKNESS_DECIMALS = 0
MAX_THICKNESS_DECIMALS = 6

_decimals = THICKNESS_DECIMALS


def get_thickness_decimals() -> int:
    return _decimals


def set_thickness_decimals(digits) -> int:
    """设置厚度显示小数位，越界时夹到 [MIN, MAX]；返回实际生效的位数。"""
    global _decimals
    try:
        digits = int(digits)
    except (TypeError, ValueError):
        return _decimals
    _decimals = max(MIN_THICKNESS_DECIMALS, min(MAX_THICKNESS_DECIMALS, digits))
    return _decimals


def format_thickness_mm(value, missing="未评定", decimals: int | None = None):
    digits = _decimals if decimals is None else int(decimals)
    return missing if value is None else f"{value:.{digits}f}"


def thickness_display_data(value):
    """Format a UI copy of structured tool output without changing raw evidence."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            thickness = key in {"thickness_mm", "thickness_mean_mm", "mean_thickness_mm", "h_mm"}
            thickness |= key == "value_mm" and "d1" in value and "d2" in value
            result[key] = format_thickness_mm(item) if thickness and isinstance(item, (int, float)) else thickness_display_data(item)
        return result
    if isinstance(value, (list, tuple)):
        return [thickness_display_data(item) for item in value]
    return value
