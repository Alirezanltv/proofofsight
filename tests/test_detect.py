import subprocess

import pytest

from proofofsight import config as cfg
from proofofsight import detect

DEV = "2018-03-05.10-00-00.10-05-00.school.G419"
HELD = "2018-03-05.10-00-00.10-05-00.school.G299"


def test_held_out_clips_are_locked():
    detect.check_allowed(DEV, False)
    with pytest.raises(PermissionError):
        detect.check_allowed(HELD, False)
    detect.check_allowed(HELD, True)


def test_threshold():
    assert detect.confident([[0, 0, 1, 1, 0.5], [0, 0, 2, 2, 0.499]]) == [[0, 0, 1, 1]]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def git(*a):
        subprocess.run(["git", "-C", tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", *a],
                       check=True, capture_output=True)

    git("init")
    (tmp_path / "code.py").write_text("1")
    git("add", ".")
    git("commit", "-m", "x")
    monkeypatch.setattr(cfg, "ROOT", tmp_path)
    monkeypatch.setattr(detect, "PREREGISTRATION", tmp_path / "PREREGISTRATION.md")
    monkeypatch.setattr(detect, "LEDGER", tmp_path / "HELD_OUT_RUN.json")
    return tmp_path, git


def test_gate_opens_exactly_once_after_commit(repo):
    root, git = repo
    with pytest.raises(PermissionError, match="not committed"):
        detect.open_held_out()
    (root / "PREREGISTRATION.md").write_text("rules")
    with pytest.raises(PermissionError, match="not committed"):
        detect.open_held_out()
    git("add", "PREREGISTRATION.md")
    git("commit", "-m", "rules")
    (root / "code.py").write_text("2")
    with pytest.raises(PermissionError, match="uncommitted"):
        detect.open_held_out()
    git("commit", "-am", "y")
    ledger = detect.open_held_out()
    detect.record(ledger, "real")
    assert detect.open_held_out()["stages"] == ["real"]  # cut short: may continue
    (root / "code.py").write_text("3")
    git("commit", "-am", "z")
    with pytest.raises(PermissionError, match="code changed"):
        detect.open_held_out()
    git("reset", "--hard", "HEAD~1")
    with pytest.raises(PermissionError, match="no finished"):
        detect.open_rebuild()
    detect.record(ledger)
    with pytest.raises(PermissionError, match="already"):
        detect.open_held_out()
    detect.open_rebuild()
    (root / "PREREGISTRATION.md").write_text("other rules")
    with pytest.raises(PermissionError, match="changed after"):
        detect.open_rebuild()
