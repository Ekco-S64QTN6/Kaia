"""All test modules must run in the shared CI suite."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_every_test_file_is_in_the_ci_suite():
    runner = (REPO / "scripts" / "run_ci_tests.sh").read_text()
    selected = set(re.findall(r"tests/test_\w+\.py", runner))
    files = {p.relative_to(REPO).as_posix() for p in (REPO / "tests").glob("test_*.py")}
    assert selected == files
