"""Port changes must trigger device-only setup, without repeatedly elevating."""
from contextlib import contextmanager
import unittest
from unittest.mock import Mock, patch

from app.engine.hardware import signal_setup as setup
from app.services.reading import ReadingService
from app.engine.hardware.signal_device import Device, UnboundChannels, ChannelsUnavailable


@contextmanager
def inventory(filters=None, count=1):
    yield None, None, [(None, setup.TARGET + str(i), filters or []) for i in range(count)]


class SignalSetupTests(unittest.TestCase):
    def test_attached_driver_without_input_channels_closes_probes_before_repair(self):
        device = Device.__new__(Device)
        device.k = Mock()
        device.k.CreateFileW.side_effect = range(1, 11)
        device.handle = device.event = None
        error = OSError('unbound control channel')
        error.winerror = 1
        device.ioctl = Mock(side_effect=error)
        def repair():
            self.assertEqual(device.k.CloseHandle.call_count, 10)
            self.assertIsNone(device.handle)
            raise RuntimeError('repair requested')
        with patch.object(setup, 'ensure_configured'), \
             patch.object(setup, 'repair_channels', side_effect=repair) as fix:
            with self.assertRaisesRegex(RuntimeError, 'repair requested'):
                device.open()
        fix.assert_called_once_with()
        self.assertEqual(device.k.CloseHandle.call_count, 10)
        self.assertIsNone(device.handle)

    def test_unbound_channel_repairs_once_then_retries_enumeration(self):
        device = Device.__new__(Device)
        device._open_channel = Mock(side_effect=[UnboundChannels(), ChannelsUnavailable(), None])
        with patch.object(setup, 'ensure_configured'), \
             patch.object(setup, 'repair_channels') as repair, patch('time.sleep'):
            device.open()
        repair.assert_called_once_with()
        self.assertEqual(device._open_channel.call_count, 3)

    def test_working_channel_does_not_repair_or_elevate(self):
        device = Device.__new__(Device)
        device._open_channel = Mock()
        with patch.object(setup, 'ensure_configured'), patch.object(setup, 'repair_channels') as repair:
            device.open()
        repair.assert_not_called()

    def test_busy_channel_does_not_restart_hardware(self):
        device = Device.__new__(Device)
        device._open_channel = Mock(side_effect=ChannelsUnavailable('busy'))
        with patch.object(setup, 'ensure_configured'), patch.object(setup, 'repair_channels') as repair:
            with self.assertRaisesRegex(RuntimeError, 'busy'):
                device.open()
        repair.assert_not_called()

    def test_repair_failure_is_not_retried(self):
        device = Device.__new__(Device)
        device._open_channel = Mock(side_effect=UnboundChannels())
        with patch.object(setup, 'ensure_configured'), \
             patch.object(setup, 'repair_channels', side_effect=RuntimeError('cancelled')) as repair:
            with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                device.open()
        repair.assert_called_once_with()
        device._open_channel.assert_called_once_with()

    def test_configured_port_does_not_elevate(self):
        with patch.object(setup, 'check_class_filters'), \
             patch.object(setup, 'target_devices', return_value=inventory(['keyboard'])), \
             patch.object(setup.Path, 'is_file', return_value=True), \
             patch.object(setup.subprocess, 'run') as run:
            setup.ensure_configured()
        run.assert_not_called()

    def test_new_port_is_configured_and_reenumerated(self):
        with patch.object(setup, 'check_class_filters'), \
             patch.object(setup, 'target_devices', side_effect=[inventory(), inventory(['keyboard'])]), \
             patch.object(setup.c.windll.shell32, 'IsUserAnAdmin', return_value=0), \
             patch.object(setup.subprocess, 'run', return_value=Mock(returncode=0)) as run:
            setup.ensure_configured()
        command = run.call_args.args[0][-1]
        self.assertIn('-Verb RunAs', command)
        self.assertIn('-Wait -PassThru', command)
        self.assertIn('--configure', command)
        self.assertNotIn('/install', command)

    def test_missing_driver_triggers_repair_even_on_known_port(self):
        with patch.object(setup, 'check_class_filters'), \
             patch.object(setup, 'target_devices', side_effect=[inventory(['keyboard']), inventory(['keyboard'])]), \
             patch.object(setup.Path, 'is_file', return_value=False), \
             patch.object(setup.c.windll.shell32, 'IsUserAnAdmin', return_value=1), \
             patch.object(setup, 'configure') as configure:
            setup.ensure_configured()
        configure.assert_called_once_with()

    def test_repair_elevates_with_specific_mode(self):
        with patch.object(setup.c.windll.shell32, 'IsUserAnAdmin', return_value=0), \
             patch.object(setup.subprocess, 'run', return_value=Mock(returncode=0)) as run:
            setup.repair_channels()
        self.assertIn('--repair-channels', run.call_args.args[0][-1])

    def test_channel_fix_restarts_only_single_target_after_install(self):
        events = []
        with patch.object(setup, 'check_class_filters'), \
             patch.object(setup, 'target_devices', return_value=inventory(['keyboard'])), \
             patch.object(setup.c.windll.shell32, 'IsUserAnAdmin', return_value=1), \
             patch('app.engine.hardware.signal_channel_fix.install', side_effect=lambda: events.append('fix')), \
             patch.object(setup.subprocess, 'run', side_effect=lambda *a, **k: (events.append(a[0]) or Mock(returncode=0))):
            setup.install_channel_fix()
        self.assertEqual(events, ['fix', ['pnputil.exe', '/restart-device', setup.TARGET + '0']])

    def test_missing_or_ambiguous_device_does_not_elevate(self):
        for count in (0, 2):
            with self.subTest(count=count), patch.object(setup, 'check_class_filters'), \
                 patch.object(setup, 'target_devices', return_value=inventory(count=count)), \
                 patch.object(setup.subprocess, 'run') as run:
                with self.assertRaises(RuntimeError):
                    setup.ensure_configured()
                run.assert_not_called()

    def test_failed_uac_is_reported(self):
        with patch.object(setup, 'check_class_filters'), \
             patch.object(setup, 'target_devices', return_value=inventory()), \
             patch.object(setup.c.windll.shell32, 'IsUserAnAdmin', return_value=0), \
             patch.object(setup.subprocess, 'run', return_value=Mock(returncode=1)):
            with self.assertRaisesRegex(RuntimeError, '管理员确认'):
                setup.ensure_configured()

    def test_connection_failure_remains_available_until_stop(self):
        service = ReadingService()
        with patch('app.engine.hardware.signal_micrometer.SignalMicrometerReader') as reader:
            reader.return_value.connect.side_effect = RuntimeError('USB setup failed')
            ok, message = service.start(source='signal')
        self.assertFalse(ok)
        self.assertEqual(service.last_error, message)
        service.stop()
        self.assertEqual(service.last_error, '')


if __name__ == '__main__':
    unittest.main()
