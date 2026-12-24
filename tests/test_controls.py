import json

import cv2
import numpy as np

from proofofsight import controls, levels


def scenery(h=300, w=400):
    noise = np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 3)


def fake_window(monkeypatch, tmp_path, frames, scene, clip="c"):
    monkeypatch.setattr(controls, "BACKGROUND", tmp_path)
    cv2.imwrite(str(tmp_path / f"{clip}.png"), scene)
    monkeypatch.setattr(controls.video, "window_at", lambda c, s: [f.copy() for f in frames])
    seen = []
    monkeypatch.setattr(controls.video, "reencode", lambda images, keep: seen.append(images) or [images[k] for k in keep])
    monkeypatch.setattr(controls, "base_map", lambda c: np.zeros(scene.shape[:2], np.int32))
    return seen


def test_identity_puts_the_same_person_back(monkeypatch, tmp_path):
    scene = scenery()
    frame = scene.copy()
    frame[100:200, 150:190] = (30, 60, 200)
    seen = fake_window(monkeypatch, tmp_path, [frame] * 60, scene)
    mask = np.zeros((120, 60), bool)
    mask[10:110, 10:50] = True
    crop = {"image": frame[90:210, 140:200], "mask": mask, "corner": (140, 90)}
    np.savez(tmp_path / "p.npz", **{f"{k}{i}": v for i in range(31) for k, v in crop.items()})
    box = (150, 100, 190, 200)
    p = {"camera": "G420", "zone": "1,1", "clip": "c", "unit": "u", "start": 0,
         "path": [box] * 31, "file": str(tmp_path / "p.npz")}
    rows, frames = controls.make_identity(p)
    edited, plain = seen
    assert [r["kind"] for r in rows] == ["identity", "unedited"] and rows[0]["frame"] == 30
    assert (frames[1] == frame).all()
    change = np.abs(edited[30].astype(int) - frame).max(2)
    assert (change[104:196, 154:186] == 0).all()  # the person's inside is exactly restored
    assert (change[:95] == 0).all() and (change[:, :145] == 0).all()  # and nothing else changes
    assert not (change[98:202, 148:192] == 0).all()  # the outline did go through the blending


def test_placebo_pastes_scenery_only_inside_its_box(monkeypatch, tmp_path):
    scene = scenery()
    seen = fake_window(monkeypatch, tmp_path, [np.full_like(scene, 128)] * 60, scene)
    p = {"camera": "G420", "zone": "1,1", "clip": "c", "unit": "u", "start": 60, "source": "c",
         "box": [100, 100, 140, 200], "corner": [250, 50]}
    rows, _ = controls.make_placebo(p)
    out = seen[0][30].astype(int)
    assert np.abs(out[110:190, 110:130] - scene[60:140, 260:280]).max() <= 1
    outside = out.copy()
    outside[96:204, 96:144] = 128
    assert (outside == 128).all()
    assert rows[0]["box"] == [100, 100, 140, 200] and rows[0]["frame"] == 90


def test_blur_and_darkening_are_the_fixed_ones():
    image = scenery()
    assert np.allclose(controls.darkened(image), image * 0.35, atol=0.51)
    assert (controls.blurred(image) == cv2.GaussianBlur(image, (0, 0), 2.0)).all()
    strong = controls.CHANGES
    assert (strong["strongly_blurred"](image) == cv2.GaussianBlur(image, (0, 0), 8.0)).all()
    assert np.allclose(strong["strongly_darkened"](image), image * 0.06, atol=0.51)


def test_strong_levels_are_the_ones_the_sweep_chose():
    chosen = json.loads(levels.FILE.read_text())["chosen"]
    assert chosen == {"blur": controls.STRONG_BLUR_SIGMA, "dark": controls.STRONG_DARKER}


def test_a_person_gives_two_windows_at_most_and_never_close_together(monkeypatch, tmp_path):
    monkeypatch.setattr(controls.cfg, "DATA", tmp_path)
    (tmp_path / "footage.json").write_text('{"c": {"frames": 2000}}')
    track = {"boxes": {f: [100, 100, 130, 200] for f in range(1500)}}
    monkeypatch.setattr(controls, "clips_of", lambda camera, role: ["c"])
    monkeypatch.setattr(controls.manifest, "load_tracks", lambda clip: [track])
    monkeypatch.setattr(controls, "usable_zones", lambda camera: ["0,0"])
    monkeypatch.setattr(controls, "zone_of", lambda x, y, h: (0, 0))
    monkeypatch.setattr(controls, "clean", lambda *a: True)
    held = sorted(p["start"] for p in controls.identity_choices("G330"))
    assert len(held) == 2 and held[1] - held[0] >= controls.APART
    assert len(controls.identity_choices("G424")) == 1
