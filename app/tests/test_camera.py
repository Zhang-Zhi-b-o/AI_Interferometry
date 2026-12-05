import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app.engine.camera.manager import CameraManager
from app.engine.camera.registry import CameraRegistry


class _FakeCapture:
    def __init__(self):
        self.counter = 0
        self.released = False
        self.props = {}

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        return self.props.get(prop, 30)

    def read(self):
        time.sleep(0.002)
        self.counter += 1
        return True, np.full((8, 12, 3), self.counter % 255, dtype=np.uint8)

    def release(self):
        self.released = True


class CameraManagerTests(unittest.TestCase):
    def test_analysis_sample_excludes_software_enhancement(self):
        capture = _FakeCapture()
        with patch.object(CameraManager, "_open_device", return_value=(capture, "fake")):
            camera = CameraManager(index=1, resolution=(12, 8), fps=30)
            camera._update_clarity_assist = lambda *args: setattr(camera, '_clarity_applied', True)
            camera._motion_enhancer.apply = lambda frame, **kwargs: np.full_like(frame, 240)
            try:
                self.assertTrue(camera.start())
                deadline = time.monotonic()+.5
                while time.monotonic() < deadline:
                    enhanced, at = camera.latest_sample()
                    original, original_at = camera.latest_analysis_sample()
                    if at == original_at and np.all(enhanced == 240):
                        self.assertTrue(np.all(original < 240))
                        original[:] = 255
                        self.assertTrue(np.all(camera.latest_analysis_sample()[0] < 240))
                        break
                    time.sleep(.005)
                else:
                    self.fail('No enhanced/analysis frame pair received')
            finally:
                camera.stop()

    def test_registry_prevents_duplicate_ownership_and_scan(self):
        registry = CameraRegistry()
        self.assertTrue(registry.acquire(1, "main"))
        self.assertFalse(registry.acquire(1, "micrometer"))
        with patch.object(
            CameraManager, "_open_device", return_value=(None, ""),
        ) as opener:
            self.assertEqual(CameraManager.detect_all(
                max_index=1, registry=registry), [])
            opener.assert_called_once_with(0)
        self.assertEqual(registry.owner_of(1), "main")
        registry.release(1, "main")
        self.assertIsNone(registry.owner_of(1))

    def test_capture_thread_keeps_latest_frame_for_multiple_consumers(self):
        capture = _FakeCapture()
        with patch.object(CameraManager, "_open_device", return_value=(capture, "fake")):
            camera = CameraManager(index=1, resolution=(12, 8), fps=30)
            self.assertTrue(camera.start())
            deadline = time.monotonic() + 0.5
            first = None
            while first is None and time.monotonic() < deadline:
                first = camera.read()
                time.sleep(0.005)
            self.assertIsNotNone(first)
            time.sleep(0.02)
            second = camera.read()
            self.assertIsNotNone(second)
            self.assertGreater(int(second[0, 0, 0]), int(first[0, 0, 0]))
            second[0, 0, 0] = 0
            self.assertNotEqual(int(camera.read()[0, 0, 0]), 0)
            camera.stop()
        self.assertTrue(capture.released)

    def test_clarity_assist_switches_profiles_without_reopening_camera(self):
        capture = _FakeCapture()
        settings = {
            "enabled": True,
            "preview_exposure": -6,
            "preview_gain": 0,
            "motion_exposure": -7,
            "motion_gain": 80,
            "check_frames": 1,
            # 本测试只验证配置切换；禁用随假画面触发的自适应增益。
            "trigger_checks": 100,
        }
        with patch.object(CameraManager, "_open_device", return_value=(capture, "fake")):
            camera = CameraManager(
                index=1, resolution=(12, 8), fps=30,
                clarity_config=settings,
            )
            self.assertTrue(camera.start())
            self.assertEqual(capture.props.get(cv2.CAP_PROP_EXPOSURE), -6)
            camera.set_clarity_assist(True)
            deadline = time.monotonic() + 0.5
            while not camera.clarity_status()["enabled"] and time.monotonic() < deadline:
                time.sleep(0.005)
            status = camera.clarity_status()
            self.assertTrue(status["enabled"])
            self.assertTrue(status["software_enabled"])
            self.assertEqual(status["exposure"], -7)
            self.assertEqual(status["gain"], 80)
            camera.set_clarity_assist(False)
            deadline = time.monotonic() + 0.5
            while camera.clarity_status()["enabled"] and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertFalse(camera.clarity_status()["enabled"])
            camera.stop()

    def test_motion_clarity_accepts_runtime_exposure_and_gain(self):
        capture = _FakeCapture()
        settings = {
            "enabled": True,
            "preview_exposure": -6,
            "preview_gain": 0,
            "motion_exposure": -7,
            "motion_gain": 80,
            "check_frames": 100,
        }
        with patch.object(CameraManager, "_open_device", return_value=(capture, "fake")):
            camera = CameraManager(
                index=1, resolution=(12, 8), fps=30,
                clarity_config=settings,
            )
            self.assertTrue(camera.start())
            camera.configure_motion_clarity(
                exposure=-7.0, gain=80.0, enabled=True)
            deadline = time.monotonic() + 0.5
            while not camera.clarity_status()["enabled"] and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(capture.props[cv2.CAP_PROP_EXPOSURE], -7.0)
            self.assertEqual(capture.props[cv2.CAP_PROP_GAIN], 80.0)
            camera.configure_motion_clarity(
                exposure=-5.5, gain=60.0, enabled=True)
            deadline = time.monotonic() + 0.5
            while (capture.props[cv2.CAP_PROP_EXPOSURE] != -5.5
                   and time.monotonic() < deadline):
                time.sleep(0.005)
            self.assertEqual(capture.props[cv2.CAP_PROP_EXPOSURE], -5.5)
            self.assertEqual(capture.props[cv2.CAP_PROP_GAIN], 60.0)
            camera.stop()


if __name__ == "__main__":
    unittest.main()
