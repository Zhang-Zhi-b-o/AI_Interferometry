"""钠灯程序识别与逐处模糊停车测量；无模型加载。"""
from collections import deque

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox, QWidget

from app.engine.vision.sodium_visibility import BlurSequence, SodiumVisibility
from app.ui.pages.base import Page
from app.ui.widgets.common import Card, MetricCard, form_grid, hstack, label, primary_button, secondary_button


class ModulationPlot(QWidget):
    """Small bounded live plot: dimensionless score, never confidence percent."""
    def __init__(self):
        super().__init__()
        self.values = deque(maxlen=240)
        self.threshold = SodiumVisibility.default_threshold
        self.setMinimumHeight(100)

    def add_value(self, value):
        self.values.append(value)
        self.update()

    def clear(self):
        self.values.clear()
        self.update()

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(8, 20, -8, -8)
        painter.fillRect(self.rect(), QColor("#121b2a"))
        top = max(self.threshold*4, max((v for v in self.values if v is not None), default=0)*1.1)
        painter.setPen(QColor("#cbd5e1"))
        painter.drawText(8, 14, f"条纹调制度 · 越低越模糊（纵轴 0～{top:.3f}；横轴最近240次采样）")
        def y(value):
            return int(rect.bottom()-value/top*rect.height())
        painter.setPen(QPen(QColor("#f59e0b"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(rect.left(), y(self.threshold), rect.right(), y(self.threshold))
        painter.setPen(QPen(QColor("#38bdf8"), 2))
        previous = None
        for i, value in enumerate(self.values):
            point = None if value is None else (int(rect.left()+i/239*rect.width()), y(value))
            if point and previous:
                painter.drawLine(*previous, *point)
            previous = point


class SodiumPage(Page):
    key = "sodium"
    title = "⑦ 钠灯拍频"
    hint = "程序分析条纹调制度；支持只识别，或固定方向逐处模糊停车记录。"

    def __init__(self, ctx, parent=None):
        super().__init__(ctx, parent)
        self.preview_enabled = False
        self.preview_generation = 0
        self._preview_closed = False
        self.preview_detector = None
        self.preview_sequence = None
        self._recorded = None
        self._logged_records = set()
        self._last_message = ""
        self._last_plot_sample = None
        ctx.stop_sodium_preview = self.stop_preview

        setup = Card("识别模式与分析区域", "无需加载模型。先打开干涉相机，在实时画面用 Shift＋左键框选光斑内部条纹。")
        self.mode = QComboBox()
        self.mode.addItem("只识别（不控制电机）", "recognize")
        self.mode.addItem("固定方向旋转 · 模糊停车测量", "control")
        self.orientation = QComboBox()
        self.orientation.addItem("近似竖向条纹", "vertical")
        self.orientation.addItem("近似横向条纹", "horizontal")
        setup.add(form_grid([("运行模式", self.mode), ("条纹方向", self.orientation)], columns=1))
        self.region_status = label("尚未框选分析区域", name="Hint", wrap=True)
        setup.add(self.region_status)
        setup.add(label("框选光斑上部有条纹的区域，避开中央过曝亮斑、黑色边缘和固定结构。每帧独立判断，不与历史画面对比；更改区域后需重新开始。", name="Hint", wrap=True))
        self.show_boxes = QCheckBox("显示分析区域与条纹状态")
        self.show_boxes.setChecked(True)
        self.show_boxes.toggled.connect(lambda enabled: (
            ctx.set_overlay_flag("sodium_boxes", enabled), ctx.bridge.state.emit()))
        setup.add(self.show_boxes)
        self.add(setup)

        settings = Card("识别与转动参数")
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(.0005, .2)
        self.threshold.setDecimals(4)
        self.threshold.setSingleStep(.005)
        self.threshold.setValue(float(ctx.config.get("sodium.modulation_threshold", SodiumVisibility.default_threshold)))
        self.threshold.setToolTip("默认0.05：不高于阈值判模糊；至少达到阈值两倍且周期条纹一致才判清晰。停车另需持续稳定。不是模型置信度。")
        self.stable_seconds = QDoubleSpinBox()
        self.stable_seconds.setRange(.2, 5)
        self.stable_seconds.setSingleStep(.2)
        self.stable_seconds.setValue(float(ctx.config.get("sodium.stable_seconds", .8)))
        self.direction = QComboBox()
        self.direction.addItem("正转", "forward")
        self.direction.addItem("反转", "reverse")
        self.gear = QSpinBox()
        self.gear.setRange(1, 10)
        self.gear.setValue(10)
        self.gear.setToolTip("1最快，10最慢；初次测量建议最慢档")
        self.max_seconds = QSpinBox()
        self.max_seconds.setRange(10, 3600)
        self.max_seconds.setValue(int(ctx.config.get("sodium.max_seconds", 3600)))
        settings.add(form_grid([("模糊调制度阈值", self.threshold), ("稳定时间 (s)", self.stable_seconds),
                                ("固定旋转方向", self.direction), ("电机档位", self.gear),
                                ("每段超时 (s)", self.max_seconds)], columns=2))
        self.start_button = primary_button("开始只识别", self.start)
        self.stop_button = secondary_button("停止", self.stop)
        self.continue_button = primary_button("继续寻找下一处", self.resume)
        settings.add(hstack(self.start_button, self.stop_button))
        self.action_status = label("等待开始", wrap=True)
        settings.add(self.action_status)
        settings.add(self.continue_button)
        self.flow_hint = label("只识别只需相机，不连接电机或微分表也能使用。", name="Hint", wrap=True)
        settings.add(self.flow_hint)
        self.add(settings)

        status = Card("实时条纹状态")
        self.model_status = label("程序分析已就绪；无需模型", name="Hint", wrap=True)
        self.message = label("待机", wrap=True)
        self.scores = label("条纹调制度 —", wrap=True)
        self.plot = ModulationPlot()
        status.add(self.model_status)
        status.add(self.message)
        status.add(self.scores)
        status.add(self.plot)
        status.add(label("这是相对图像调制度。稳定低可见度触发停车，不代表唯一数学谷底；曲线只作辅助观察。", name="Hint", wrap=True))
        self.add(status)

        readings = Card("模糊停车读数", "第一次模糊 → 清晰 → 第二次模糊；第一次停车后点击继续，第二次记录后结束。")
        self.first = MetricCard("第一次模糊读数", "mm", decimals=4)
        self.second = MetricCard("第二次模糊读数", "mm", decimals=4)
        readings.add(hstack(self.first, self.second))
        self.record_status = label("尚无停车记录", name="Hint", wrap=True)
        readings.add(self.record_status)
        readings.add(label("停车指令写入后等待至少0.3秒，再接受新收到的有效读数。仅记录两次模糊处的微分表示值，按扫描顺序命名，同步保存至当前会话日志。", name="Hint", wrap=True))
        self.add(readings)
        self.add_stretch()
        self.mode.currentIndexChanged.connect(self._mode_changed)
        ctx.bridge.sodium_update.connect(self._on_update)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def _mode_changed(self):
        self.stop_preview()
        self.refresh()

    def start(self):
        if self.mode.currentData() == "recognize":
            self._toggle_recognition()
            return
        self.stop_preview()
        roi = self.ctx.roi
        if roi:
            x, y, w, h = roi
            roi = (x, y, x+w, y+h)
        ok, message = self.ctx.sodium.start(
            direction=self.direction.currentData(), gear=self.gear.value(),
            threshold=self.threshold.value(), stable_seconds=self.stable_seconds.value(),
            max_seconds=self.max_seconds.value(), roi=roi, orientation=self.orientation.currentData())
        if ok:
            self.plot.clear()
            self._last_plot_sample = None
            self.ctx.state.update(detecting=False, center_x=None, center_conf=None)
        self.action_status.setText(message)
        self.ctx.log(message)
        self.refresh()

    def _toggle_recognition(self):
        if self.preview_enabled:
            self.stop_preview()
        else:
            if not self.ctx.camera.is_open:
                self._recognition_blocked("请先在实时页打开干涉相机")
                return
            if not self.ctx.roi:
                self._recognition_blocked("请先用 Shift＋左键框选光斑内部条纹区域")
                return
            if self.ctx.sodium.active or self.ctx.search.active or self.ctx.target.active:
                self._recognition_blocked("请先停止自动运动，再开始只识别")
                return
            self.preview_generation += 1
            self.preview_detector = SodiumVisibility(self.threshold.value(), self.orientation.currentData())
            self.preview_sequence = BlurSequence(self.stable_seconds.value())
            self.preview_enabled = True
            self.ctx.state.update(detecting=False, center_x=None, center_conf=None)
            self.plot.clear()
            self.model_status.setText("程序识别中；不控制电机")
            self.action_status.setText("已开始只识别：每帧独立分析，不控制电机")
            self.message.setText("等待当前相机画面")
        self.refresh()

    def _recognition_blocked(self, message):
        self.action_status.setText(message)
        self.ctx.log(message)

    def show_preview_result(self, result):
        self._show_score(result)
        self.plot.add_value(result.get("modulation"))
        count = result.get("blur_count", 0)
        self.message.setText(result.get("reason") or f"只识别：已识别 {count} 处模糊；不停车、不记录设备读数")

    def _show_score(self, result):
        title = {"blur": "条纹模糊", "clear": "条纹清晰", "transition": "过渡", "unknown": "当前画面无法判断"}.get(result.get("observed"), "等待画面")
        value = result.get("modulation")
        text = "—" if value is None else f"{value:.5f}"
        self.scores.setText(f"{title} · 调制度 {text} · 有效条带 {result.get('used_bands', 0)}")
        self.plot.threshold = self.threshold.value()

    def resume(self):
        _, message = self.ctx.sodium.resume()
        self.ctx.log(message)
        self.refresh()

    def stop(self):
        self.stop_preview()
        self.ctx.sodium.stop("手动停止钠灯测量")
        self.refresh()

    def stop_preview(self):
        self.preview_generation += 1
        self.preview_enabled = False
        self.action_status.setText("只识别已停止")
        self.model_status.setText("程序分析已就绪；无需模型")

    def shutdown(self):
        self._preview_closed = True
        self.stop_preview()
        self.timer.stop()

    def _on_update(self, payload):
        if payload.get("run_id") != self.ctx.sodium.run_id:
            return
        if payload.get("message") != self._last_message:
            self._last_message = payload.get("message", "")
            self.ctx.log(self._last_message)
        for record in payload.get("records", []):
            key = (payload["run_id"], record["number"])
            if key not in self._logged_records:
                self._logged_records.add(key)
                self.ctx.timeline.add("sodium_blur_stop", parameters={k: payload.get(k) for k in (
                    "direction", "gear", "threshold", "stable_seconds", "algorithm", "roi", "orientation")}, result=record)
        if payload.get("result") and self._recorded != payload["run_id"]:
            self._recorded = payload["run_id"]
            self.ctx.timeline.add("sodium_two_blur_measurement", result=payload["result"])
        # Only service updates append to the control curve, not the UI timer.
        self.plot.add_value(payload.get("modulation"))
        self.refresh()

    def refresh(self):
        payload = self.ctx.sodium.snapshot()
        active = self.ctx.sodium.active
        control = self.mode.currentData() == "control"
        locked = active or self.preview_enabled
        self.mode.setEnabled(not locked)
        self.start_button.setEnabled(not locked)
        self.start_button.setText("开始固定方向测量" if control else "开始只识别")
        self.stop_button.setEnabled(locked)
        self.continue_button.setVisible(control)
        self.continue_button.setEnabled(payload.get("phase") == "paused" and self.ctx.sodium.running)
        for field in (self.orientation, self.threshold, self.stable_seconds):
            field.setEnabled(not locked)
        for field in (self.direction, self.gear, self.max_seconds):
            field.setEnabled(control and not locked)
        self.flow_hint.setText("每处模糊均停车记录；点击继续沿原方向转动。需要电机、相机、微分表全部在线。" if control else
                               "只识别只需相机，不连接电机或微分表也能使用。")
        roi = getattr(self.ctx, "roi", None)
        self.region_status.setText(f"当前分析区域 (x,y,宽,高)：{roi}" if roi else "尚未框选分析区域")
        if not self.preview_enabled:
            self.message.setText(payload.get("message", "待机"))
            self._show_score(payload)
        self.first.set_value(payload.get("first_mm"))
        self.second.set_value(payload.get("second_mm"))
        records = payload.get("records", [])
        self.record_status.setText("\n".join(f"{r['label']}：{r['reading_mm']:.4f} mm" for r in records) or "尚无停车记录")

    def on_state(self, state):
        self.refresh()
