"""The committed benchmark cannot drift: fresh runs must reproduce it and the
README must carry the benchmark's numbers. analysis/verify_report.py is the gate."""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_verify_report_passes():
    result = subprocess.run(
        [sys.executable, os.path.join(REPO, "analysis", "verify_report.py")],
        capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("PASS:")
