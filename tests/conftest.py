import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def demo(tmp_path_factory) -> Path:
    """Generate the demo datasets once per test session (about 10 s)."""
    out = tmp_path_factory.mktemp("demo")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_demo_dataset.py"), "--out", str(out)],
        check=True,
        capture_output=True,
    )
    return out
