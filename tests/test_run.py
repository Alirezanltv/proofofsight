import json

import pytest

from proofofsight import detect, run

HASHES = {"zones": "aa", "donor list": "bb"}


@pytest.fixture
def frozen(monkeypatch, tmp_path):
    state = {"zones": ["G330/1,1"], "donors_per_camera": {"G330": 5}, "sha256": dict(HASHES)}
    monkeypatch.setattr(run, "prepared", lambda: state)
    monkeypatch.setattr(run, "FROZEN", tmp_path / "frozen.json")
    monkeypatch.setattr(detect, "PREREGISTRATION", tmp_path / "PREREGISTRATION.md")
    monkeypatch.setattr(detect, "_git", lambda *args: "frozen.json")
    run.FROZEN.write_text(json.dumps(state))
    detect.PREREGISTRATION.write_text("zones aa, donor list bb")
    return state


def test_an_unchanged_preparation_passes(frozen):
    run.check_frozen()


def test_any_change_after_the_freeze_stops_the_run(frozen):
    frozen["sha256"]["donor list"] = "cc"
    with pytest.raises(SystemExit, match="donor list"):
        run.check_frozen()


def test_the_frozen_record_must_be_committed(frozen, monkeypatch):
    monkeypatch.setattr(detect, "_git", lambda *args: "")
    with pytest.raises(SystemExit, match="not committed"):
        run.check_frozen()


def test_the_preregistration_must_record_the_frozen_hashes(frozen):
    detect.PREREGISTRATION.write_text("zones aa")
    with pytest.raises(SystemExit, match="donor list"):
        run.check_frozen()
