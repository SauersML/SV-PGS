import subprocess
import sys


def test_the_command_says_its_version():
    completed = subprocess.run([sys.executable, "-m", "sv_pgs.cli", "--version"], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "sv-pgs" in completed.stdout
