import re
import subprocess
from pathlib import Path


ABSOLUTE_HOME_PATH = re.compile(r"/home/[A-Za-z0-9_.-]+")


def test_no_absolute_home_user_paths_outside_docs():
    root = Path(__file__).resolve().parents[1]
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True,
    ).stdout.split(b"\0")
    for raw_path in listed:
        if not raw_path:
            continue
        relative = Path(raw_path.decode("utf-8"))
        if relative.parts[0] == "docs":
            continue
        path = root / relative
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        assert ABSOLUTE_HOME_PATH.search(text) is None, (
            f"{relative} contains a hard-coded absolute home path"
        )
