"""Install the upstream keyboard-alias fix as a short task at boot.

Adapted source and BSD license: vendor/interception-driver-fix*.
Only keyboard aliases are enabled; driver files and permissions stay unchanged.
"""
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

TASK = 'AI Interferometry Micrometer Channels'


def task_xml(executable, script):
    root = ET.Element('Task', version='1.2', xmlns='http://schemas.microsoft.com/windows/2004/02/mit/task')
    triggers = ET.SubElement(root, 'Triggers')
    ET.SubElement(ET.SubElement(triggers, 'BootTrigger'), 'Enabled').text = 'true'
    principal = ET.SubElement(ET.SubElement(root, 'Principals'), 'Principal', id='System')
    ET.SubElement(principal, 'UserId').text = 'S-1-5-18'
    ET.SubElement(principal, 'RunLevel').text = 'HighestAvailable'
    settings = ET.SubElement(root, 'Settings')
    for name, value in [('MultipleInstancesPolicy', 'IgnoreNew'),
                        ('DisallowStartIfOnBatteries', 'false'), ('StopIfGoingOnBatteries', 'false'),
                        ('ExecutionTimeLimit', 'PT1M')]:
        ET.SubElement(settings, name).text = value
    action = ET.SubElement(ET.SubElement(root, 'Actions', Context='System'), 'Exec')
    ET.SubElement(action, 'Command').text = str(executable)
    ET.SubElement(action, 'Arguments').text = subprocess.list2cmdline([
        '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden',
        '-ExecutionPolicy', 'Bypass', '-File', str(script)])
    return ET.tostring(root, encoding='unicode')


def install():
    vendor = Path(__file__).parent / 'vendor'
    root = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'AI Interferometry' / 'Micrometer'
    root.mkdir(parents=True, exist_ok=True)
    script = root / 'interception-driver-fix.ps1'
    shutil.copyfile(vendor / script.name, script)
    shutil.copyfile(vendor / 'interception-driver-fix-LICENSE.txt', root / 'LICENSE.txt')
    executable = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    manifest = root / 'channels-task.xml'
    manifest.write_text(task_xml(executable, script), encoding='utf-16')
    run(['schtasks.exe', '/Create', '/TN', TASK, '/XML', str(manifest), '/F'])
    name = "'" + TASK.replace("'", "''") + "'"
    command = ("$ErrorActionPreference='Stop'; $name=" + name + "; "
               "$before=(Get-ScheduledTaskInfo -TaskName $name).LastRunTime; "
               "Start-ScheduledTask -TaskName $name; $end=(Get-Date).AddSeconds(20); "
               "do { Start-Sleep -Milliseconds 200; "
               "$info=Get-ScheduledTaskInfo -TaskName $name; "
               "$state=(Get-ScheduledTask -TaskName $name).State; "
               "if($info.LastRunTime -gt $before -and $state -ne 'Running' -and $state -ne 'Queued') { "
               "if($info.LastTaskResult -ne 0){throw ('Channel fix failed: '+$info.LastTaskResult)}; exit 0 }; "
               "} while((Get-Date) -lt $end); throw 'Channel fix timed out'")
    run([str(executable), '-NoProfile', '-NonInteractive', '-Command', command], timeout=30)
    print('KEYBOARD CHANNEL ALIASES INSTALLED; boot task exits after applying fix')


def run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, creationflags=0x08000000, **kwargs)
    if result.returncode:
        print(result.stdout.decode(errors='replace'), result.stderr.decode(errors='replace'))
        raise RuntimeError('Channel fix command failed: %s (%d)' % (command[0], result.returncode))
