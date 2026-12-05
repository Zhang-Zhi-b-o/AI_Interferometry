"""No-hardware regression: model-free recognition, per-blur stops and resume races."""
import threading
import time

import numpy as np
import pytest

from app.engine.vision.sodium_visibility import BlurSequence, SodiumVisibility
from app.services.sodium import SodiumService
from app.services.motion import MotionService


def stripe(amplitude=30, horizontal=False):
    image = np.full((100, 180, 3), 100, dtype=np.uint8)
    image[:] = np.rint(100+amplitude*np.cos(2*np.pi*np.arange(180)/9))[None, :, None]
    return image.transpose(1, 0, 2).copy() if horizontal else image


def test_modulation_is_frame_local_and_handles_invalid_pixels():
    detector = SodiumVisibility()
    roi = (0, 0, 180, 100)
    result = detector.detect(stripe(0), roi=roi, at=1)
    assert result['observed'] == 'blur'  # no clear reference is needed
    result = detector.detect(stripe(), roi=roi, at=2)
    assert result['observed'] == 'clear'
    assert result['carrier_period_px'] == pytest.approx(9)
    assert not result['confs']  # modulation is never passed as model probability
    result = detector.detect(stripe(0), roi=roi, at=3)
    assert result['observed'] == 'blur'
    assert result['modulation'] < .001
    result = detector.detect(np.full((100, 180, 3), 255, np.uint8), roi=roi, at=4)
    assert not result['valid'] and result['observed'] == 'unknown'
    assert result['modulation'] is None


def test_current_result_does_not_depend_on_previous_contrast_or_frequency():
    roi = (0, 0, 180, 100)
    detector = SodiumVisibility()
    for index, (amplitude, period) in enumerate([(30, 7), (0, 7), (30, 20), (1, 9), (30, 5)]):
        image = np.full((100, 180, 3), 100, np.uint8)
        image[:] = np.rint(100+amplitude*np.cos(2*np.pi*np.arange(180)/period))[None, :, None]
        result = detector.detect(image, roi=roi, at=1+index*.05)
        independent = SodiumVisibility().detect(image, roi=roi, at=1)
        for field in ('observed', 'modulation', 'carrier_period_px', 'used_bands'):
            assert result[field] == independent[field]
        if amplitude == 0:
            assert result['observed'] == 'blur'  # immediately after clear


def test_current_frame_reselects_usable_bands_without_historical_lock():
    detector = SodiumVisibility()
    image = stripe()
    image[:40] = 255
    detector.detect(image, roi=(0, 0, 180, 100), at=1)
    image = stripe()
    image[60:] = 255
    result = detector.detect(image, roi=(0, 0, 180, 100), at=1.1)
    assert result['valid'] and result['observed'] == 'clear'
    assert result['modulation'] == SodiumVisibility().detect(image, roi=(0, 0, 180, 100), at=1)['modulation']


@pytest.mark.parametrize('amplitude, expected', [(3.1, 'blur'), (7, 'transition'), (45.6, 'clear')])
def test_screenshot_contrast_levels_are_separated_without_history(amplitude, expected):
    # Synthetic counterparts of displayed scores ~0.031 and ~0.456.
    # These do not replace replay of the original unenhanced camera frames.
    result = SodiumVisibility().detect(stripe(amplitude), roi=(0, 0, 180, 100), at=1)
    assert result['observed'] == expected
    assert result['modulation'] == pytest.approx(amplitude/100, abs=.005)


def test_texture_with_inconsistent_band_periods_is_not_clear_even_at_low_threshold():
    image = np.empty((100, 180, 3), np.uint8)
    x = np.arange(180)
    for i, period in enumerate([5, 7, 12, 18, 23]):
        profile = 100+25*np.cos(2*np.pi*x/period)+3*np.cos(2*np.pi*x/9)
        image[i*20:(i+1)*20] = np.rint(profile)[None, :, None]
    result = SodiumVisibility(threshold=.004).detect(image, roi=(0, 0, 180, 100), at=1)
    assert result['observed'] != 'clear'
    assert result['stripe_support'] < .6


def test_application_configuration_uses_updated_threshold():
    from app.core.config import load_config
    assert load_config().get('sodium.modulation_threshold') == SodiumVisibility.default_threshold


@pytest.mark.parametrize('roi', [None, (0, 0, 500, 500), (0, 0, 30, 30)])
def test_invalid_roi_is_not_a_blur(roi):
    with pytest.raises(ValueError):
        SodiumVisibility().detect(stripe(), roi=roi, at=1)


def test_horizontal_stripes_and_duplicate_frames():
    detector = SodiumVisibility(orientation='horizontal')
    assert detector.detect(stripe(horizontal=True), roi=(0, 0, 100, 180), at=1)['observed'] == 'clear'
    with pytest.raises(ValueError):
        detector.detect(stripe(horizontal=True), roi=(0, 0, 100, 180), at=1)


def test_changing_fringe_spacing_is_not_mistaken_for_blur():
    detector = SodiumVisibility()
    for at, period in enumerate(np.linspace(7, 14, 40)):
        image = np.full((100, 180, 3), 100, np.uint8)
        image[:] = np.rint(100+30*np.cos(2*np.pi*np.arange(180)/period))[None, :, None]
        result = detector.detect(image, roi=(0, 0, 180, 100), at=at*.1)
        assert result['observed'] == 'clear'


def feed(seq, kind, at):
    result = None
    for i in range(4):
        result = seq.observe(kind, at+i*.1) or result
    return result


def test_two_events_require_clear_rearming_and_unknown_breaks_stability():
    seq = BlurSequence(.2)
    assert feed(seq, 'blur', 1) is None
    feed(seq, 'clear', 2)
    assert feed(seq, 'blur', 3) == 1
    assert feed(seq, 'blur', 4) is None
    feed(seq, 'clear', 5)
    seq.observe('blur', 6)
    seq.observe('unknown', 6.1)
    assert seq.observe('blur', 6.2) is None
    assert feed(seq, 'blur', 7) == 2
    feed(seq, 'clear', 8)
    assert feed(seq, 'blur', 9) is None
    assert seq.count == 2
    assert feed(seq, 'blur', 10) is None


def test_frame_gaps_and_duplicates_cannot_complete_debounce():
    seq = BlurSequence(.2)
    seq.observe('clear', 1)
    for _ in range(5):
        seq.observe('clear', 1)
    assert not seq.armed
    seq.observe('clear', 3)
    assert not seq.armed


class Motion:
    def __init__(self):
        self.control_lock = threading.RLock()
        self.connected, self.direction = True, 'stopped'
        self.stop_written_at = 0
        self.commands, self.ack = [], True

    def stop(self):
        self.commands.append('stop')
        self.direction = 'stopped'
        self.stop_written_at = time.time() if self.ack else 0

    def set_speed(self, gear):
        self.commands.append(('speed', gear))

    def forward(self):
        self.direction = 'forward'
        self.commands.append('forward')

    def reverse(self):
        self.direction = 'reverse'
        self.commands.append('reverse')


class Camera:
    is_open, frame_age = True, 0
    amplitude = 30

    def latest_sample(self):
        return stripe(self.amplitude), time.monotonic()


class Reading:
    connected, value, frozen_at = True, 1.25, None

    def latest_stable(self):
        return self.value, self.frozen_at if self.frozen_at is not None else time.time()


def make():
    return SodiumService(camera=Camera(), reading=Reading(), motion=Motion())


def wait_phase(service, phase, limit=3):
    until = time.monotonic()+limit
    while time.monotonic() < until:
        if service.snapshot()['phase'] == phase:
            return
        time.sleep(.015)
    pytest.fail(str(service.snapshot()))


def close(service):
    service.stop()
    for thread in (service._thread, service._watch):
        if thread:
            thread.join(2)


def start(service, **kwargs):
    return service.start(roi=(0, 0, 180, 100), stable_seconds=.2, **kwargs)


@pytest.mark.parametrize('direction', ['forward', 'reverse'])
def test_each_blur_stops_and_requires_explicit_resume(direction):
    service = make()
    try:
        assert start(service, direction=direction)[0]
        wait_phase(service, 'scanning')
        for number in range(1, 3):
            service.camera.amplitude = 0
            wait_phase(service, 'done' if number == 2 else 'paused')
            assert service.motion.direction == 'stopped'
            assert len(service.snapshot()['records']) == number
            assert service.status['records'][-1]['reading_at'] >= service.status['records'][-1]['stop_written_at']+.3
            if number < 2:
                commands = list(service.motion.commands)
                time.sleep(.3)
                assert service.motion.commands == commands  # no automatic restart
                service.reading.value += 1.25
                assert service.resume()[0]
                assert service.motion.direction == direction
                time.sleep(.3)
                assert len(service.snapshot()['records']) == number  # same blur cannot retrigger
                service.camera.amplitude = 30
                wait_phase(service, 'scanning')
        result = service.snapshot()['result']
        assert result['first_mm'] == 1.25
        assert result['second_mm'] == 2.5
        assert [r['label'] for r in result['records']] == ['第一次模糊', '第二次模糊']
        assert 'mean_wavelength_nm' not in result
        assert 'middle_mm' not in result
        result['records'].clear()
        assert len(service.snapshot()['records']) == 2
        assert not service.resume()[0]
    finally:
        close(service)


def test_valid_nonperiodic_blur_does_not_trip_recognition_watchdog():
    service = make()
    try:
        assert service.start(roi=(0, 0, 180, 100), stable_seconds=1.8)[0]
        assert service.max_seconds == 3600
        wait_phase(service, 'scanning', 4)
        service.camera.amplitude = 0
        # Confirmation lasts longer than the 1.5-second watchdog. A fresh valid
        # blur must keep it alive even though it has no carrier frequency.
        wait_phase(service, 'paused', 4)
        time.sleep(1.7)
        assert service.running
        assert service.snapshot()['phase'] == 'paused'
        assert service.motion.direction == 'stopped'
    finally:
        close(service)


def test_configured_motion_time_limits_are_ui_maxima():
    from app.core.config import load_config
    config = load_config()
    assert config.get('search.max_seconds') == 600
    assert config.get('search.target_max_seconds') == 900
    assert config.get('sodium.max_seconds') == 3600


@pytest.mark.parametrize('problem', ['camera', 'reading_disconnected', 'invalid_roi_pixels'])
def test_loss_or_invalid_roi_stops_motor(problem):
    service = make()
    try:
        assert start(service)[0]
        wait_phase(service, 'scanning')
        if problem == 'camera':
            service.camera.frame_age = 2
        elif problem == 'reading_disconnected':
            service.reading.connected = False
        else:
            service.camera.latest_sample = lambda: (np.full((100, 180, 3), 255, np.uint8), time.monotonic())
        wait_phase(service, 'stopped')
        assert service.motion.direction == 'stopped'
        assert not service.snapshot()['records']
    finally:
        close(service)


def test_stale_reading_does_not_block_start_or_stop_scan():
    service = make()
    service.reading.frozen_at = time.time()-60
    try:
        assert start(service)[0]
        wait_phase(service, 'scanning')
        time.sleep(1.7)
        assert service.running
        assert service.snapshot()['phase'] == 'scanning'
        assert service.motion.direction == 'forward'
        assert not service.snapshot()['records']
    finally:
        close(service)


@pytest.mark.parametrize('ack', [True, False])
def test_missing_post_stop_reading_or_ack_never_records(ack):
    service = make()
    try:
        assert start(service)[0]
        wait_phase(service, 'scanning')
        service.motion.ack = ack
        if ack:
            service.reading.frozen_at = time.time()
        service.camera.amplitude = 0
        wait_phase(service, 'reading')
        wait_phase(service, 'stopped', 5)
        assert not service.snapshot()['records']
    finally:
        close(service)


def test_cancel_during_analysis_cannot_restart_motor():
    service = make()
    entered, release = threading.Event(), threading.Event()
    original = SodiumVisibility.detect
    calls = []

    class Blocking(SodiumVisibility):
        def detect(self, *args, **kwargs):
            calls.append(1)
            if len(calls) > 1:
                entered.set()
                release.wait(2)
            return original(self, *args, **kwargs)

    service._analyzer_factory = Blocking
    try:
        assert start(service)[0]
        assert entered.wait(1)
        service.stop('急停')
        release.set()
        service._thread.join(2)
        assert 'forward' not in service.motion.commands
    finally:
        release.set()
        close(service)


def test_start_rejects_blur_no_roi_and_busy_without_any_motion():
    service = make()
    assert not service.start()[0]
    service._busy = lambda: True
    assert not start(service)[0]
    service._busy = lambda: False
    service.camera.amplitude = 0
    assert not start(service)[0]
    assert not service.motion.commands


def test_stop_ack_is_written_only_after_controller_returns():
    service = MotionService()
    entered, release = threading.Event(), threading.Event()

    class Controller:
        is_connected = True

        def stop(self):
            entered.set()
            release.wait(2)
            return True

    service._controller, service.connected = Controller(), True
    service._running.set()
    worker = threading.Thread(target=service._worker, daemon=True)
    worker.start()
    try:
        at = time.time()
        service.stop()
        assert entered.wait(1)
        assert service.stop_written_at == 0
        release.set()
        until = time.monotonic()+1
        while not service.stop_written_at and time.monotonic() < until:
            time.sleep(.01)
        assert service.stop_written_at >= at
    finally:
        release.set()
        service._running.clear()
        worker.join(2)
