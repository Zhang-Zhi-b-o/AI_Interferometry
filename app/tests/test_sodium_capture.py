import threading
from types import SimpleNamespace as NS

import numpy as np

from app.engine.vision.angle import rotate_expand
from app.services.capture import CameraService


def test_unenhanced_analysis_keeps_display_roi_rotation_and_capture_time():
    raw = np.arange(120, dtype=np.uint8).reshape(4, 10, 3)
    enhanced = np.full_like(raw, 250)
    camera = NS(latest_sample=lambda: (enhanced, 123.),
                latest_analysis_sample=lambda: (raw, 123.))
    running = threading.Event()
    running.set()
    service = CameraService(on_frame=lambda frame: running.clear())
    service._camera = camera
    service.rotation = 30
    service._loop(camera, running)
    image, at = service.latest_analysis_sample()
    np.testing.assert_array_equal(image, rotate_expand(raw, 30))
    assert at == 123.
    image[:] = 255
    assert not np.all(service.latest_analysis_sample()[0] == 255)
    assert not np.array_equal(service.latest_sample()[0], service.latest_analysis_sample()[0])
    service.configure_transform(0)
    assert service.latest_analysis_sample() == (None, 0.)
