import os
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.core.state import AppState
from app.engine.vision.sodium_visibility import BlurSequence
from app.ui.main_window import MainWindow
from app.ui.pages.sodium import SodiumPage


def context():
    class Bridge(QObject):
        sodium_update = Signal(dict)

    return NS(config=AppConfig(), bridge=Bridge(), log=Mock(),
              sodium=NS(active=False, running=False, run_id=1, start=Mock(return_value=(True, 'ok')),
                        resume=Mock(return_value=(True, 'ok')), stop=Mock(), snapshot=lambda: {}),
              camera=NS(is_open=True), state=AppState(), motion=Mock(), roi=(10, 20, 180, 100),
              search=NS(active=False), target=NS(active=False), timeline=NS(add=Mock()))


def test_recognition_mode_needs_no_model_motor_or_reading():
    app = QApplication.instance() or QApplication([])
    ctx = context()
    page = SodiumPage(ctx)
    try:
        assert page.mode.count() == 2
        assert not hasattr(page, 'load_model_button')
        assert not page.direction.isEnabled()
        page.start()
        assert page.preview_enabled
        assert page.stop_button.isEnabled()
        assert not page.mode.isEnabled()
        ctx.sodium.start.assert_not_called()
        assert ctx.motion.mock_calls == []
        page.stop()
        assert not page.preview_enabled
        page.mode.setCurrentIndex(1)
        page.start()
        assert ctx.sodium.start.call_args.kwargs['roi'] == (10, 20, 190, 120)
        assert ctx.sodium.start.call_args.kwargs['threshold'] == .05
        assert ctx.sodium.start.call_args.kwargs['direction'] == 'forward'
        assert not any('model' in k for k in ctx.sodium.start.call_args.kwargs)
    finally:
        page.shutdown()
        page.close()
        app.processEvents()


@pytest.mark.parametrize('problem, expected', [('camera', '打开干涉相机'), ('roi', '框选'), ('busy', '停止自动运动')])
def test_start_button_explains_blocker_and_refresh_preserves_it(problem, expected):
    app = QApplication.instance() or QApplication([])
    ctx = context()
    if problem == 'camera':
        ctx.camera.is_open = False
    elif problem == 'roi':
        ctx.roi = None
    else:
        ctx.search.active = True
    page = SodiumPage(ctx)
    try:
        page.start_button.click()
        page.refresh()
        assert expected in page.action_status.text()
        assert not page.preview_enabled
        ctx.sodium.start.assert_not_called()
        assert ctx.motion.mock_calls == []
    finally:
        page.shutdown()
        page.close()
        app.processEvents()


@pytest.mark.parametrize('cancelled', [False, True])
def test_preview_uses_unenhanced_roi_and_discards_late_results(cancelled):
    frame = np.zeros((200, 300, 3), np.uint8)
    at = time.monotonic()
    result = dict(valid=True, observed='clear', modulation=.1, used_bands=3,
                  boxes_xyxy=[[10, 20, 190, 120]], class_names=['sodium_clear'], confs=[])
    page = NS(preview_enabled=True, preview_generation=1,
              preview_detector=NS(detect=Mock(return_value=result)), preview_sequence=BlurSequence(),
              model_status=Mock(), show_preview_result=Mock())
    ctx = NS(roi=(10, 20, 180, 100), run_async=Mock())
    window = NS(ctx=ctx, camera=NS(is_open=True, latest_sample=Mock(),
                                  latest_analysis_sample=lambda: (frame, at)),
                search=NS(active=False), target=NS(active=False), sodium=NS(active=False),
                _detect_busy=False, _vision_epoch=1, _apply_detection=Mock(), _on_message=Mock())
    MainWindow._pump_sodium_preview(window, page)
    returned = ctx.run_async.call_args.args[0]()
    assert page.preview_detector.detect.call_args.kwargs == dict(roi=ctx.roi, at=at)
    window.camera.latest_sample.assert_not_called()
    if cancelled:
        page.preview_generation += 1
        page.preview_enabled = False
    ctx.run_async.call_args.kwargs['on_done'](returned)
    assert window._apply_detection.call_count == (0 if cancelled else 1)
    assert page.show_preview_result.call_count == (0 if cancelled else 1)
    assert not window._detect_busy


def test_control_detection_ignores_stopped_or_old_runs():
    applied = Mock()
    window = NS(sodium=NS(run_id=7, running=True), _apply_detection=applied)
    payload = dict(run_id=7, at=time.monotonic(), result={'class_names': ['sodium_blur']})
    MainWindow._on_sodium_detection(window, payload)
    applied.assert_called_once_with(payload['result'])
    applied.reset_mock()
    window.sodium.running = False
    MainWindow._on_sodium_detection(window, payload)
    applied.assert_not_called()


def test_repeated_cached_preview_frame_cannot_keep_stale_clear_result():
    at = time.monotonic()-2
    page = NS(stop_preview=Mock(), model_status=Mock(), show_preview_result=Mock())
    window = NS(camera=NS(is_open=True, latest_sample=lambda: (np.zeros((100, 100, 3), np.uint8), at)),
                search=NS(active=False), target=NS(active=False), _detect_busy=False,
                _sodium_preview_capture=at)
    MainWindow._pump_sodium_preview(window, page)
    page.stop_preview.assert_called_once()
    assert page.show_preview_result.call_args.args[0]['observed'] == 'unknown'


def test_navigation_keeps_preview_and_white_results_cannot_overwrite_it():
    sodium_page = NS(preview_enabled=True, stop_preview=Mock())
    search_page = NS(on_show=Mock(), on_state=Mock())
    window = NS(_pages={'sodium': sodium_page, 'search': search_page}, page_host=Mock(),
                _nav_buttons={}, state=AppState(), sodium=NS(active=False), _apply_detection=Mock())
    MainWindow._navigate(window, 'search')
    sodium_page.stop_preview.assert_not_called()
    MainWindow._on_white_detection(window, {'class_names': ['zero_order']})
    window._apply_detection.assert_not_called()
    sodium_page.preview_enabled = False
    MainWindow._on_white_detection(window, {'class_names': ['zero_order']})
    window._apply_detection.assert_called_once()


def test_explicit_white_detection_switches_off_sodium_preview():
    from app.ui.pages.live import LivePage
    ctx = NS(state=AppState(), stop_sodium_preview=Mock())
    ctx.state.camera_open = True
    LivePage._toggle_detect(NS(ctx=ctx))
    ctx.stop_sodium_preview.assert_called_once()
    assert ctx.state.detecting


def test_paused_ui_records_first_blur_once_and_keeps_continue_direction():
    app = QApplication.instance() or QApplication([])
    ctx = context()
    status = dict(run_id=1, phase='paused', first_mm=1.25,
                  records=[dict(number=1, label='第一次模糊', reading_mm=1.25)])
    ctx.sodium.active = ctx.sodium.running = True
    ctx.sodium.snapshot = lambda: status
    page = SodiumPage(ctx)
    try:
        page.mode.setCurrentIndex(1)
        assert page.continue_button.isEnabled()
        assert not page.start_button.isEnabled()
        assert not page.direction.isEnabled()
        assert page.first._value.text() == '1.2500'
        assert page.second._value.text() == '—'
        page._on_update(status)
        page._on_update(status)
        assert ctx.timeline.add.call_count == 1  # each record saved exactly once
        page.resume()
        ctx.sodium.resume.assert_called_once()
    finally:
        page.shutdown()
        page.close()
        app.processEvents()
