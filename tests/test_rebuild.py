"""A rebuild writes to a new folder and can never replace what the published result was made from."""

import json
import os
import subprocess
import sys

import pytest

from proofofsight import composite, controls, detect, run, trials
from proofofsight import config as cfg

HELD = "2018-03-05.10-00-00.10-05-00.school.G299"


@pytest.fixture
def published(tmp_path, monkeypatch):
    """A repository whose held-out run is finished, with one frozen file in each folder."""
    monkeypatch.setattr(cfg, "ROOT", tmp_path)
    monkeypatch.setattr(cfg, "DATA", tmp_path / "data")
    monkeypatch.setattr(detect, "LEDGER", tmp_path / "HELD_OUT_RUN.json")
    monkeypatch.setattr(detect, "PREREGISTRATION", tmp_path / "PREREGISTRATION.md")
    detect.PREREGISTRATION.write_text("rules")
    detect.LEDGER.write_text(json.dumps({"completed": "yes", "preregistration_sha256": detect._hash()}))
    files = [tmp_path / "data" / f for f in
             ("donors/G299/00.npz", "identity/G299/000.npz", "plans/held_out.json", "raw/held_out/real.jsonl")]
    for f in files:
        f.parent.mkdir(parents=True)
        f.write_text("frozen")
    monkeypatch.setattr(composite, "DONORS", tmp_path / "data" / "donors")
    monkeypatch.setattr(cfg, "WORK", tmp_path / "data")
    monkeypatch.setattr(run, "PLANS", tmp_path / "data" / "plans")
    monkeypatch.setattr(trials, "RAW", tmp_path / "data" / "raw")
    yield tmp_path
    assert all(f.read_text() == "frozen" for f in files)


@pytest.fixture
def started(monkeypatch):
    """Records the process a rebuild starts, instead of starting it."""
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append(k) or subprocess.CompletedProcess(a, 0))
    return calls


def test_a_rebuild_goes_to_a_new_folder_by_default(published, started):
    assert run.rebuild() == 0
    folder = started[0]["env"]["PROOFOFSIGHT_WORK"]
    assert folder.startswith(str(published / "data" / "rebuilt-")) and os.listdir(folder) == []


@pytest.mark.parametrize("into, why", [
    ("data", "already exists"), ("data/donors", "already exists"), ("data/plans/again", "published data"),
    ("data/raw/../raw/again", "published data"), ("results/again", "git would see it")])
def test_a_rebuild_refuses_any_folder_that_is_not_new_and_separate(published, started, into, why):
    with pytest.raises(SystemExit, match=why):
        run.rebuild(published / into)
    assert not started


def test_a_rebuild_refuses_a_link_into_the_published_data(published, started):
    (published / "data" / "link").symlink_to(published / "data" / "donors")
    with pytest.raises(SystemExit, match="published data"):
        run.rebuild(published / "data" / "link" / "again")


@pytest.mark.parametrize("write", [
    lambda: composite.prepare_donors("G299", None), lambda: controls.cut_identity("G299", None),
    lambda: run.make_plan("held_out"), lambda: trials.save([{"clip": HELD}], "held_out", "real"),
    lambda: run.rebuild_here()])
def test_nothing_replaces_the_published_held_out_files(published, monkeypatch, write):
    monkeypatch.setattr(composite, "Heights", lambda camera: None)
    with pytest.raises(PermissionError, match="frozen"):
        write()


def test_the_lock_covers_only_the_published_held_out_files(published):
    detect.check_writable(published / "data" / "rebuilt-1" / "donors", "held_out")
    detect.check_writable(published / "data" / "donors", "development")
    detect.LEDGER.unlink()  # before the held-out run, preparing is allowed
    detect.check_writable(published / "data" / "donors", "held_out")


def test_every_output_follows_the_folder_while_inputs_stay(tmp_path):
    code = ("from proofofsight import composite as c, config as g, footage as f, run as r, trials as t\n"
            "print(*(p.relative_to(g.WORK) for p in (c.DONORS, c.ACTIVITY, r.PLANS, t.RAW)))\n"
            "print(f.BACKGROUND.relative_to(g.DATA), g.WORK)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env=os.environ | {"PROOFOFSIGHT_WORK": str(tmp_path)}).stdout.splitlines()
    assert out == ["donors activity plans raw", f"background {tmp_path}"]
