"""Validate the protected boot task and compile adapted code without applying it."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch, Mock
from app.engine.hardware import signal_channel_fix as fix

class ChannelFixTests(unittest.TestCase):
    def test_adapted_code_compiles_without_applying_system_changes(self):
        script=Path(fix.__file__).parent / 'vendor/interception-driver-fix.ps1'
        source=script.read_text()
        compile_only=source.rsplit('[MicrometerChannelAliases]::Apply()', 1)[0]
        result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',compile_only],
                              capture_output=True, timeout=30)
        self.assertEqual(result.returncode,0,result.stderr.decode(errors='replace'))
        self.assertNotIn('PointerClass',source)
        self.assertNotIn('NtSetSecurityObject',source)

    def test_task_runs_at_boot_as_system_with_quoted_script(self):
        ns={'t':'http://schemas.microsoft.com/windows/2004/02/mit/task'}
        root=ET.fromstring(fix.task_xml('C:/Windows/powershell.exe','C:/Program Files/A&B/fix.ps1'))
        self.assertIsNotNone(root.find('t:Triggers/t:BootTrigger',ns))
        self.assertEqual(root.findtext('t:Principals/t:Principal/t:UserId',namespaces=ns),'S-1-5-18')
        self.assertEqual(root.findtext('t:Actions/t:Exec/t:Command',namespaces=ns),'C:/Windows/powershell.exe')
        self.assertIn('"C:/Program Files/A&B/fix.ps1"',root.findtext('t:Actions/t:Exec/t:Arguments',namespaces=ns))

    def test_install_uses_protected_copy_and_waits_for_current_run(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(fix.os.environ,{'ProgramFiles':directory}), \
             patch.object(fix.subprocess,'run',return_value=Mock(returncode=0)) as run:
            fix.install()
            root=Path(directory)/'AI Interferometry'/'Micrometer'
            self.assertTrue((root/'interception-driver-fix.ps1').is_file())
            self.assertIn(str(root/'channels-task.xml'),run.call_args_list[0].args[0])
            self.assertIn('LastTaskResult',run.call_args_list[1].args[0][-1])

if __name__=='__main__':
    unittest.main()
