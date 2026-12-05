import os
from types import SimpleNamespace as NS

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.ui.pages.sodium import SodiumPage


def test_page_shows_only_two_readings_and_clears_for_next_run():
    app = QApplication.instance() or QApplication([])

    class Bridge(QObject):
        sodium_update = Signal(dict)

    result = dict(first_mm=1.0, second_mm=2.5, records=[])
    status = dict(run_id=1, phase='done', first_mm=1.0, second_mm=2.5, result=result)
    events = []
    ctx = NS(config=AppConfig(), bridge=Bridge(), log=lambda _: None,
             timeline=NS(add=lambda kind, **kw: events.append((kind, kw))),
             sodium=NS(snapshot=lambda: status, active=False, running=False, run_id=1))
    page = SodiumPage(ctx)
    try:
        assert page.first._value.text() == '1.0000'
        assert page.second._value.text() == '2.5000'
        for removed in ('middle', 'adjacent_delta', 'delta', 'wavelength'):
            assert not hasattr(page, removed)
        ctx.bridge.sodium_update.emit(status)
        ctx.bridge.sodium_update.emit(status)
        assert len(events) == 1
        assert events[0] == ('sodium_two_blur_measurement', dict(result=result))
        assert not page.continue_button.isEnabled()
        status.update(run_id=2, first_mm=None, second_mm=None, result=None)
        ctx.sodium.run_id = 2
        page.refresh()
        assert page.first._value.text() == '—'
        assert page.second._value.text() == '—'
    finally:
        page.shutdown()
        page.close()
        app.processEvents()
