"""Model-free image modulation; not probability or calibrated optical visibility."""
import math

import cv2
import numpy as np


class SodiumVisibility:
    algorithm = "sodium_modulation_v3_frame"
    default_threshold = .05

    def __init__(self, threshold=default_threshold, orientation="vertical"):
        if not math.isfinite(threshold) or not .0005 <= threshold <= .2:
            raise ValueError("模糊调制度阈值需在0.0005～0.2之间")
        if orientation not in ("vertical", "horizontal"):
            raise ValueError("请选择竖向或横向条纹")
        self.threshold, self.orientation = float(threshold), orientation
        self.reset()

    def reset(self):
        self._key = None
        self._last_at = None

    def detect(self, frame, *, roi, at):
        """ROI is xywh in corrected frame; at is capture monotonic seconds."""
        if (frame is None or frame.ndim != 3 or frame.shape[2] != 3
                or frame.dtype != np.uint8 or not math.isfinite(at)):
            raise ValueError("需要有效的8位BGR相机画面及采集时间")
        if roi is None or len(roi) != 4:
            raise ValueError("请先在实时画面用 Shift＋左键框选光斑内部的条纹区域")
        x, y, w, h = map(int, roi)
        if not (0 <= x < x+w <= frame.shape[1] and 0 <= y < y+h <= frame.shape[0]):
            raise ValueError("分析区域超出相机画面")
        if min(w, h) < 30 or (w if self.orientation == "vertical" else h) < 64:
            raise ValueError("分析区域过小：沿明暗变化方向至少64像素，另一方向至少30像素")
        key = (frame.shape, (x, y, w, h))
        if key != self._key:
            self.reset()
            self._key = key
        if self._last_at is not None and at <= self._last_at:
            raise ValueError("不能重复分析同一采集帧或倒序帧")
        self._last_at = at
        green = frame[y:y+h, x:x+w, 1]
        if self.orientation == "horizontal":
            green = green.T
        if green.shape[1] > 360:
            green = cv2.resize(green, (360, max(30, round(green.shape[0]*360/green.shape[1]))),
                               interpolation=cv2.INTER_AREA)
        bands = np.array_split(green.astype(float), 5, axis=0)
        good = np.array([b.mean() >= 12 and (b >= 250).mean() <= .05
                         and (b < 5).mean() <= .2 for b in bands])
        selected = np.flatnonzero(good)
        result = dict(algorithm=self.algorithm, valid=False, observed="unknown", modulation=None,
                      roi=[x, y, w, h], carrier_period_px=None, used_bands=0,
                      boxes_xyxy=[[x, y, x+w, y+h]], class_names=["sodium_unknown"], confs=[])
        if len(selected) < 2:
            result["reason"] = "有效条带不足、过暗或过曝；请框选光斑上部，避开亮斑和边缘"
            return result
        profiles = np.array([bands[i].mean(axis=0) for i in selected])
        width = profiles.shape[1]
        axis = np.linspace(-1, 1, width)
        design = np.column_stack([np.ones(width), axis, axis**2])
        trend = (design @ np.linalg.lstsq(design, profiles.T, rcond=None)[0]).T
        window = np.hanning(width)
        amplitude = 2*np.abs(np.fft.rfft((profiles-trend)*window, axis=1))/window.sum()
        amplitude /= profiles.mean(axis=1)[:, None]
        freq = np.fft.rfftfreq(width)
        possible = (freq >= max(3/width, 1/24)) & (freq <= 1/5)
        pooled = np.median(amplitude, axis=0)
        peak_index = np.flatnonzero(possible)[np.argmax(pooled[possible])]
        # Every score uses this frame's bands and spectral peak only. No stored
        # carrier or temporal smoothing may carry a previous clear result here.
        carrier = float(freq[peak_index])
        band = possible & (np.abs(freq-carrier) <= 2/width)
        values = np.sqrt(np.sum(amplitude[:, band]**2, axis=1)/1.5)
        broad = np.sqrt(np.sum(amplitude[:, possible]**2, axis=1)/1.5)
        raw = float(np.median(values))
        score = raw
        noise_bins = possible & ~band
        noise = float(np.median(pooled[noise_bins])) if noise_bins.any() else 0.
        periodic = pooled[peak_index] >= max(.012, 3*noise)
        # A texture may have one large FFT bin without forming stripes. Require
        # most spatial bands to support the same narrow frequency range.
        powers = amplitude**2
        concentration = np.sum(powers[:, band], axis=1) / np.maximum(
            np.sum(powers[:, possible], axis=1), 1e-12)
        local_peaks = np.flatnonzero(possible)[np.argmax(amplitude[:, possible], axis=1)]
        support = (np.abs(freq[local_peaks]-carrier) <= 2/width) & (concentration >= .5)
        stripe_support = float(np.mean(support))
        periodic = periodic and stripe_support >= .6
        observed = ("blur" if score <= self.threshold else
                    "clear" if periodic and score >= self.threshold*2 else "transition")
        result.update(valid=True, observed=observed, modulation=score, raw_modulation=raw,
                      band_modulations=values.tolist(), used_bands=len(selected),
                      broadband_modulation=float(np.median(broad)),
                      stripe_support=stripe_support,
                      spectral_concentration=float(np.median(concentration)),
                      carrier_period_px=1/carrier if periodic else None,
                      class_names=["sodium_"+observed],
                      reason="当前帧周期性条纹不足，无法确认清晰" if observed == "transition" and not periodic else "")
        return result


class BlurSequence:
    """Two blur events, separated by stable clear intervals. Duplicate frames ignored."""
    def __init__(self, stable_seconds=.8):
        if not math.isfinite(stable_seconds) or stable_seconds < .2:
            raise ValueError("稳定时间至少0.2秒")
        self.seconds = stable_seconds
        self.count = 0
        self.armed = False
        self.reset_confirmation()

    def reset_confirmation(self):
        self._kind, self._since, self._frames, self._last_at = None, 0, 0, None

    def observe(self, kind, at):
        if self._last_at is not None and at <= self._last_at:
            return None
        if self._last_at is not None and at-self._last_at > 1.5:
            self.reset_confirmation()
        self._last_at = at
        if kind != self._kind:
            self._kind, self._since, self._frames = kind, at, 0
        self._frames += 1
        if self._frames < 3 or at-self._since < self.seconds:
            return None
        if kind == "clear":
            self.armed = True
        elif kind == "blur" and self.armed and self.count < 2:
            self.count += 1
            self.armed = False
            self._kind, self._frames = None, 0
            return self.count
        return None
