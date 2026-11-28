import subprocess,unittest
from unittest import mock
from tools.runpod.quiet_watch import quiet_function


def launch_test_children():
    subprocess.check_output(['ssh','example'],text=True,timeout=5)
    subprocess.run(['scp','example'],check=True,timeout=5)


class QuietWatcherTests(unittest.TestCase):
    def test_ssh_and_scp_are_hidden_without_changing_commands(self):
        with mock.patch.object(subprocess,'check_output') as ssh,mock.patch.object(subprocess,'run') as scp:
            quiet_function(launch_test_children,windows=True)()
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0x08000000)
        ssh.assert_called_once_with(['ssh','example'],text=True,timeout=5,creationflags=flags)
        scp.assert_called_once_with(['scp','example'],check=True,timeout=5,creationflags=flags)

    def test_non_windows_and_reference_function_unchanged(self):
        self.assertIs(quiet_function(launch_test_children,windows=False),launch_test_children)
        self.assertIs(launch_test_children.__globals__['subprocess'],subprocess)


if __name__=='__main__':unittest.main()
