"""Model-free sodium scan: stop at each blur, await fresh reading and user resume."""
from __future__ import annotations

import copy
import math
import logging
import threading
import time

from app.engine.vision.sodium_visibility import BlurSequence, SodiumVisibility


class SodiumService:
    def __init__(self, *, camera, reading, motion, busy=lambda: False,
                 on_update=None, on_detection=None, analyzer_factory=SodiumVisibility):
        self.camera, self.reading, self.motion = camera, reading, motion
        self._busy, self._on_update = busy, on_update
        self._on_detection, self._analyzer_factory = on_detection, analyzer_factory
        self._lock = motion.control_lock
        self._thread = self._watch = None
        self._stop = threading.Event()
        self.running = False
        self.run_id = 0
        self.status = {"phase": "idle", "message": "待机", "running": False, "records": []}

    @property
    def active(self):
        return self.running or bool(self._thread and self._thread.is_alive()) or bool(
            self._watch and self._watch.is_alive())

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self.status)

    def _reading_sample(self):
        return self.reading.latest_stable()

    @staticmethod
    def _fresh(value, at):
        return (value is not None and math.isfinite(float(value)) and math.isfinite(at)
                and 0 <= time.time()-at <= 1.5)

    def _device_problem(self):
        if not self.motion.connected or not self.reading.connected:
            return "请连接电机并启动微分表读数"
        if not self.camera.is_open or self.camera.frame_age > 1.5:
            return "相机画面过期或断开"
        # Readings may arrive only when the indicator changes. Their age must
        # not stop a scan; _capture_reading still requires a post-stop sample.
        return ""

    def _sample(self):
        return getattr(self.camera, "latest_analysis_sample", self.camera.latest_sample)()

    def start(self, *, direction="forward", gear=10, threshold=SodiumVisibility.default_threshold,
              stable_seconds=.8, max_seconds=3600, roi=None, orientation="vertical"):
        """Control only; read-only recognition does not call this service."""
        with self._lock:
            if self.active or self._busy():
                return False, "已有运动闭环运行或正在停止"
            if direction not in ("forward", "reverse") or not 1 <= int(gear) <= 10:
                return False, "请选择正转/反转及有效档位"
            if not math.isfinite(max_seconds) or max_seconds <= 0:
                return False, "最长运行时间无效"
            problem = self._device_problem()
            if problem:
                return False, problem
            if getattr(self.motion, "direction", "stopped") != "stopped":
                return False, "请先停止手动转动，再开始测量"
            if roi is None:
                return False, "请先用 Shift＋左键框选光斑内部的条纹区域"
            try:
                analyzer = self._analyzer_factory(threshold=threshold, orientation=orientation)
                sequence = BlurSequence(stable_seconds)
                x1, y1, x2, y2 = map(int, roi)
                region = (x1, y1, x2-x1, y2-y1)
                frame, at = self._sample()
                if frame is None or not 0 <= time.monotonic()-at <= 1.5:
                    return False, "请等待新相机画面"
                initial = analyzer.detect(frame, roi=region, at=at)
                if not initial["valid"] or initial["carrier_period_px"] is None:
                    return False, initial.get("reason") or "请在清晰条纹处开始测量"
                if initial["observed"] != "clear":
                    return False, "请先显示清晰条纹；测量需从清晰区开始，防止重复记录同一模糊区"
            except (ValueError, TypeError) as exc:
                return False, str(exc)
            self.analyzer, self.sequence = analyzer, sequence
            self.direction, self.gear = direction, int(gear)
            self.threshold, self.max_seconds = float(threshold), float(max_seconds)
            self.roi, self.region = tuple(map(int, roi)), region
            self._shape, self._initial_at = frame.shape[:2], at
            self.run_id += 1
            self._stop = threading.Event()
            self.running = True
            self._started = self._last_vision = time.monotonic()
            self.status = dict(run_id=self.run_id, running=True, phase="arming",
                               message="正在确认当前条纹持续清晰；确认后按所选方向转动",
                               records=[], first_mm=None, second_mm=None,
                               result=None, direction=direction, gear=gear,
                               threshold=threshold, stable_seconds=stable_seconds,
                               algorithm=SodiumVisibility.algorithm, roi=self.roi,
                               orientation=orientation, modulation=initial["modulation"])
            self._thread = threading.Thread(target=self._run, name="sodium-measure", daemon=True)
            self._watch = threading.Thread(target=self._watchdog, name="sodium-safety", daemon=True)
            self._thread.start()
            self._watch.start()
        self._emit()
        return True, "已开始程序分析；每次模糊停车记录，点击继续后沿原方向转动"

    def resume(self):
        with self._lock:
            if not self.running or self.status["phase"] != "paused":
                return False, "当前没有等待继续的钠灯测量"
            problem = self._device_problem()
            if problem:
                return False, problem
            if self._busy() or not self.status.get("valid", False) or time.monotonic()-self._last_vision > 1.5:
                return False, "请等待有效识别结果，并停止其他自动运动"
            self.sequence.reset_confirmation()
            self._started = time.monotonic()
            self.motion.set_speed(self.gear)
            getattr(self.motion, self.direction)()
            self.status.update(phase="leaving", message="沿原方向继续；先离开当前模糊区，再寻找下一处")
        self._emit()
        return True, "已继续，方向保持不变"

    def stop(self, reason="手动停止"):
        with self._lock:
            if not self.running:
                return
            self.motion.stop()
            self.running = False
            self._stop.set()
            self.status.update(running=False, phase="stopped", message=reason)
        self._emit()

    def _emit(self):
        message = self.snapshot().get("message", "")
        if message != getattr(self, "_logged_message", None):
            self._logged_message = message
            logging.getLogger("michelson").info("钠灯测量：%s", message)
        if self._on_update:
            self._on_update(self.snapshot())

    def _watchdog(self):
        while not self._stop.wait(.1):
            try:
                phase = self.snapshot()["phase"]
                reason = self._device_problem()
                if not reason and phase != "paused" and time.monotonic()-self._started > self.max_seconds:
                    reason = "本段测量超时"
                if not reason and phase != "reading" and time.monotonic()-self._last_vision > 1.5:
                    reason = "识别超过1.5秒无有效结果"
                if reason:
                    self.stop(reason+"，已请求停车")
            except Exception as exc:
                self.stop(f"测量监视异常：{exc}")

    def _capture_reading(self, number, detection_at, modulation):
        with self._lock:
            if not self.running:
                return False
            requested_at = time.time()
            self.motion.stop()
            self.status.update(phase="reading", message=f"第{number}处模糊：已请求停车，等待停车后新读数")
        self._emit()
        limit = time.monotonic()+4
        while not self._stop.wait(.05):
            ack = self.motion.stop_written_at
            value, at = self._reading_sample()
            if ack >= requested_at and at >= ack+.3 and self._fresh(value, at):
                with self._lock:
                    if not self.running:
                        return False
                    records = self.status["records"]
                    record = dict(number=number, label=("第一次模糊", "第二次模糊")[number-1],
                                  reading_mm=float(value), reading_at=at, stop_written_at=ack,
                                  detection_capture_monotonic_s=detection_at, modulation=modulation,
                                  carrier_period_px=self.status.get("carrier_period_px"),
                                  used_bands=self.status.get("used_bands"))
                    records.append(record)
                    which = ("first", "second")[number-1]
                    self.status.update({f"{which}_mm": float(value), f"{which}_reading_at": at,
                                        f"{which}_stop_written_at": ack})
                    self._last_vision = time.monotonic()
                    if number < 2:
                        self.status.update(phase="paused", message=f"已记录{record['label']}；电机保持停止，点击继续寻找下一处")
                    else:
                        result = {k: self.status.get(k) for k in (
                            "first_mm", "second_mm", "first_reading_at", "second_reading_at",
                            "first_stop_written_at", "second_stop_written_at", "direction", "gear",
                            "threshold", "stable_seconds", "algorithm", "roi", "orientation")}
                        result.update(records=copy.deepcopy(records),
                                      reading_timestamp_kind="received_or_captured_by_reading_service",
                                      stopped_at=time.time())
                        self.status.update(result=result, phase="done", running=False,
                                           message="第一次与第二次模糊均已停车记录，测量结束")
                        self.running = False
                        self._stop.set()
                self._emit()
                return True
            if time.monotonic() > limit:
                raise TimeoutError("停车指令未确认或没有停车后新读数；测量中止")
        return False

    def _run(self):
        try:
            last_at = self._initial_at
            while not self._stop.is_set():
                frame, at = self._sample()
                if frame is None or at == last_at:
                    self._stop.wait(.03)
                    continue
                if at < last_at or not 0 <= time.monotonic()-at <= 1.5:
                    raise RuntimeError("采集帧过期或时间倒退")
                last_at = at
                if frame.shape[:2] != self._shape:
                    raise RuntimeError("相机画面尺寸已改变")
                detection = self.analyzer.detect(frame, roi=self.region, at=at)
                if time.monotonic()-at > 1.5:
                    raise RuntimeError("识别结果过期")
                if self._on_detection:
                    self._on_detection({"run_id": self.run_id, "at": at, "result": detection})
                with self._lock:
                    if not self.running:
                        break
                    self.status.update(observed=detection["observed"], modulation=detection["modulation"],
                                       valid=detection["valid"], capture_at=at,
                                       used_bands=detection["used_bands"],
                                       carrier_period_px=detection["carrier_period_px"])
                    # A valid blur has no periodic carrier. It is still a fresh
                    # recognition result, including while waiting for resume.
                    if detection["valid"]:
                        self._last_vision = time.monotonic()
                    if self.status["phase"] == "paused":
                        action = None
                    else:
                        action = self.sequence.observe(detection["observed"] if detection["valid"] else "unknown", at)
                        if self.status["phase"] == "arming" and self.sequence.armed:
                            self.motion.set_speed(self.gear)
                            getattr(self.motion, self.direction)()
                            self.status.update(phase="scanning", message="沿固定方向寻找第一处模糊")
                        elif self.status["phase"] == "leaving" and self.sequence.armed:
                            self.status.update(phase="scanning", message="已离开当前模糊区，寻找下一处模糊")
                self._emit()
                if action and not self._capture_reading(action, at, detection["modulation"]):
                    break
        except Exception as exc:
            self.stop(f"钠灯测量中止：{exc}")
        finally:
            if self.running:
                self.stop("钠灯测量结束")
