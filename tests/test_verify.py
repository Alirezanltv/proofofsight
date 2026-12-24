"""Each way a result can be untrustworthy must make verify exit non-zero."""

import hashlib
import json

import numpy as np
import pytest

from proofofsight.controls import SECONDARY
from proofofsight import detect, manifest, page, report, stats, trials, verify

DEV, HELD = "G420", "G330"


def clip(camera, n):
    return f"2018-03-11.11-{n:02}-00.11-{n + 5:02}-00.school.{camera}"


def raw_rows(camera):
    rng, box = np.random.default_rng(5), [100.0, 100.0, 140.0, 200.0]
    hit, miss = [[*box, 0.9]], []
    out = {k: [] for k in ("real", "synthetic", "placebo", "identity", "reencoded")}
    for z in range(6):
        zone, rate = f"{z},1", (z + 0.5) / 6
        base = {"camera": camera, "zone": zone, "clip": clip(camera, 0), "box": box}
        found = lambda: hit if rng.random() < rate else miss
        for u in range(25):
            row = base | {"kind": "real", "unit": f"t{z}-{u}", "frame": u, "detections": found()}
            out["real"].append(row | dict.fromkeys(SECONDARY, miss) | {"darkened": found()})
            out["reencoded"].append(row | {"kind": "reencoded"})
        for u in range(30):
            out["synthetic"].append(base | {
                "kind": "synthetic", "unit": f"s{z}-{u}", "frame": u, "detections": found(),
                **dict.fromkeys(SECONDARY, miss), "darkened": found(), "donor": f"{clip(camera, 30)}#{u % 8}"})
        for kind in ("placebo", "identity"):
            for u in range(10):
                for k in (kind, "unedited"):
                    out[kind].append(base | {"kind": k, "unit": f"{kind}{z}-{u}", "frame": u,
                                             "detections": hit if kind == "identity" else miss})
    return out


@pytest.fixture
def world(monkeypatch, tmp_path):
    def cam(camera, split):
        return {"split": split, "zones": {f"{z},1": {"median_height": 50.0 + z, "usable": True} for z in range(6)},
                "clips": [{"clip": clip(camera, 0), "role": "scored"}, {"clip": clip(camera, 30), "role": "donor"}]}

    plan = {"cameras": {DEV: cam(DEV, "development"), HELD: cam(HELD, "held_out")}}
    monkeypatch.setattr(manifest, "load", lambda: plan)
    monkeypatch.setattr(manifest, "load_tracks", lambda clip: [])
    monkeypatch.setattr(trials, "RAW", tmp_path / "raw")
    monkeypatch.setattr(report, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(stats, "RESAMPLES", 200)
    monkeypatch.setattr(report.compute, "__defaults__", (200,))
    monkeypatch.setattr(report, "hidden_share", lambda c, b, f: 0.0)
    monkeypatch.setattr(detect, "LEDGER", tmp_path / "HELD_OUT_RUN.json")
    monkeypatch.setattr(detect, "PREREGISTRATION", tmp_path / "PREREGISTRATION.md")
    for camera, split in ((DEV, "development"), (HELD, "held_out")):
        for name, rows in raw_rows(camera).items():
            trials.save(rows, split, name)
    detect.PREREGISTRATION.write_text("rules")
    detect.LEDGER.write_text(json.dumps({"preregistration_sha256": hashlib.sha256(b"rules").hexdigest()}))
    for split in ("development", "held_out"):
        report.write(split)
    report.path_of("development_before_scale_fix").write_text(report.path_of("development").read_text())
    monkeypatch.setattr(page, "REPORT", tmp_path / "REPORT.md")
    monkeypatch.setattr(page, "EXPLORATORY", tmp_path / "EXPLORATORY.md")
    page.REPORT.write_text(page.expected())
    page.EXPLORATORY.write_text(page.expected_exploratory())
    return plan


def test_a_sound_result_passes_whatever_its_verdict(world):
    assert json.loads(report.path_of("held_out").read_text())["verdict"] == "INCONCLUSIVE"
    assert verify.main() == 0


def test_a_changed_number_fails(world, capsys):
    path = report.path_of("held_out")
    numbers = json.loads(path.read_text())
    numbers["main"]["pooled"] += 0.01
    path.write_text(json.dumps(numbers))
    assert verify.main() != 0
    assert "pooled" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["REPORT", "EXPLORATORY"])
def test_an_edited_report_fails(world, name):
    path = getattr(page, name)
    path.write_text(path.read_text().replace("INCONCLUSIVE", "PASS"))
    assert verify.main() != 0


def test_changed_raw_detections_fail(world):
    rows = trials.load("development", "synthetic")
    for r in rows[:40]:
        r["detections"] = []
    trials.save(rows, "development", "synthetic")
    assert verify.main() != 0


@pytest.mark.parametrize("where", ["manifest", "raw"])
def test_a_scored_donor_clip_fails(world, where):
    if where == "manifest":
        world["cameras"][HELD]["clips"].append({"clip": clip(HELD, 0), "role": "donor"})
    else:
        rows = trials.load("held_out", "synthetic")
        rows[0]["donor"] = f"{clip(HELD, 0)}#1"
        trials.save(rows, "held_out", "synthetic")
    assert verify.main() != 0


def test_a_held_out_camera_in_development_fails(world):
    path = trials.RAW / "development" / "real.jsonl"
    stray = trials.load("held_out", "real")[0]
    path.write_text(path.read_text() + json.dumps(stray) + "\n")
    assert verify.main() != 0


@pytest.mark.parametrize("change", ["edit", "delete", "no ledger"])
def test_a_changed_preregistration_fails(world, change):
    if change == "edit":
        detect.PREREGISTRATION.write_text("rules, but nicer")
    elif change == "delete":
        detect.PREREGISTRATION.unlink()
    else:
        detect.LEDGER.unlink()
    assert verify.main() != 0
