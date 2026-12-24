import json

import numpy as np
import pytest

from proofofsight import composite
from proofofsight.composite import (
    back_and_forth,
    blend,
    clean_stretches,
    light_gain,
    local_height,
    main_piece,
    mask_matches_label,
    moved_path,
    next_donor,
    sole_gap,
    soles,
    stands,
)


def person(h=100, w=40, pad=10, value=200):
    mask = np.zeros((h + 2 * pad, w + 2 * pad), bool)
    mask[pad : pad + h, pad : pad + w] = True
    image = np.full((*mask.shape, 3), value, np.uint8)
    return {"image": image, "mask": mask, "corner": (300, 400)}, (300 + pad + w / 2, 400 + pad + h)


SCENE = np.full((600, 800, 3), 50, np.uint8)
CLEAR = np.zeros((600, 800), np.int32)


@pytest.mark.parametrize("scale", [1.0, 0.5, 0.3])
def test_pasted_person_has_the_right_size_and_stands_on_the_spot(scale):
    piece, feet = person()
    out, box = blend(SCENE, piece, feet, 400, 500, scale, 1.0, CLEAR)
    assert box[3] == pytest.approx(500, abs=2)
    assert (box[0] + box[2]) / 2 == pytest.approx(400, abs=1.5)
    assert box[3] - box[1] == pytest.approx(100 * scale, abs=3)
    assert out[int(500 - 50 * scale), 400].tolist() == [200] * 3
    assert (out[:300] == 50).all()


def test_full_body_box_ignores_what_hides_the_person():
    piece, feet = person()
    wall = CLEAR.copy()
    wall[450:, :] = 550  # stands in front of feet at row 500
    out, box = blend(SCENE, piece, feet, 400, 500, 1.0, 1.0, wall)
    _, clear_box = blend(SCENE, piece, feet, 400, 500, 1.0, 1.0, CLEAR)
    assert box == clear_box
    assert (out[450:] == 50).all() and out[430, 400, 0] == 200


def test_object_behind_the_person_hides_nothing():
    piece, feet = person()
    wall = np.full_like(CLEAR, 490)
    out, _ = blend(SCENE, piece, feet, 400, 500, 1.0, 1.0, wall)
    assert out[480, 400, 0] == 200


def test_no_donor_scenery_bleeds_in():
    piece, feet = person(value=100)
    piece["image"][~piece["mask"]] = 255
    out, _ = blend(np.full_like(SCENE, 100), piece, feet, 400, 500, 0.5, 1.0, CLEAR)
    assert np.abs(out.astype(int) - 100).max() <= 1


@pytest.mark.parametrize("width", [2, 3, 6, 20])
def test_small_people_keep_their_full_width(width):
    piece, feet = person(h=50, w=width)
    out, box = blend(SCENE, piece, feet, 400, 500, 1.0, 1.0, CLEAR)
    assert box[2] - box[0] == width and box[3] - box[1] == 50
    painted = (out[475, :, 0].astype(float) - 50).sum() / 150
    assert painted == pytest.approx(width, abs=0.15)


def test_original_image_is_not_changed():
    piece, feet = person()
    scene = SCENE.copy()
    blend(scene, piece, feet, 400, 500, 1.0, 1.0, CLEAR)
    assert (scene == SCENE).all()


def test_path_is_scaled_about_the_feet():
    donor = {"boxes": [(100 + i, 100, 140 + i, 200) for i in range(60)]}
    path = moved_path(donor, 500, 300, 0.5)
    assert path[30] == (490, 250, 510, 300)
    assert path[40][0] - path[30][0] == 5


def test_light_gain_is_neutral_and_limited():
    assert light_gain(80, 80) == 1
    assert light_gain(255, 0) == 1.8 and light_gain(0, 255) == 0.5


def test_poor_outlines_are_rejected():
    piece, _ = person()
    box = (10, 10, 50, 110)
    assert mask_matches_label(piece["mask"], box)
    half = piece["mask"].copy()
    half[60:] = False  # legs missing
    assert not mask_matches_label(half, box)
    assert not mask_matches_label(np.zeros_like(half), box)
    one_leg_thread = piece["mask"].copy()
    one_leg_thread[60:95] = False
    one_leg_thread[60:95, 30] = True
    assert not mask_matches_label(one_leg_thread, box)
    shredded = piece["mask"].copy()
    shredded[60:, ::2] = False
    assert not mask_matches_label(shredded, box)


def test_stray_specks_are_dropped():
    mask = person()[0]["mask"]
    speck = mask.copy()
    speck[0:3, 0:3] = True
    assert (main_piece(speck) == mask).all()


def walker(x=300, n=100, h=100):
    return {"boxes": {i: (x, 300, x + 40, 300 + h) for i in range(n)}}


def test_clean_stretches_avoid_scenery_other_people_and_the_frame_edge():
    free = lambda box: 0.0
    found = clean_stretches([walker()], 1080, free)
    assert len(found) == 1 and len(found[0]["stretch"]) == 60 and found[0]["start"] == 20
    assert clean_stretches([walker()], 1080, lambda box: 0.5) == []
    assert clean_stretches([walker(300), walker(320)], 1080, free) == []
    assert clean_stretches([walker(0)], 1080, free) == []
    assert len(clean_stretches([walker(n=35)], 1080, free)[0]["stretch"]) == 30


def test_zone_with_fewest_donors_is_served_first():
    tall, short = np.array([True, True]), np.array([False, True])
    assert next_donor([short, tall], []) == 1  # zone 0 has none and only the second person suits it
    assert next_donor([short, tall], [tall]) == 1
    assert next_donor([short], [tall]) == 0
    assert next_donor([short], [tall] * 15) is None and next_donor([], []) is None


@pytest.mark.parametrize("n", [30, 45, 60])
def test_short_stretches_play_back_and_forth_without_jumps(n):
    order = back_and_forth(n)
    assert len(order) == 60 and set(order) == set(range(n))
    assert all(abs(a - b) == 1 for a, b in zip(order, order[1:]))


def test_a_donor_who_leaves_the_zone_does_not_use_up_the_attempts(tmp_path, monkeypatch):
    """Zone 2,1 is 320 px wide; donor 0 walks 900 px and can never stay inside it."""
    steps = [900, 0, 0, 0, 0, 0]
    donors = [{"donor": f"d{n}", "file": str(n), "gap": 0.02, "soles": [(520, 398)] * 60,
               "boxes": [(500 + s * i / 60, 300, 540 + s * i / 60, 400) for i in range(60)]}
              for n, s in enumerate(steps)]
    (tmp_path / "donors" / "G420").mkdir(parents=True)
    (tmp_path / "donors" / "G420" / "donors.json").write_text(json.dumps(donors))
    (tmp_path / "footage.json").write_text(json.dumps({"c": {"frames": 9000}}))

    class Flat:
        def __init__(self, camera): pass
        def at(self, x, y): return 100

    for name, value in {
        "DONORS": tmp_path / "donors", "Heights": Flat, "usable_zones": lambda c: {"2,1": {}},
        "real_rows": lambda c: [{"zone": "2,1", "unit": "a", "clip": "c", "box": (780, 200, 820, 300)}],
        "clips_of": lambda c, role: ["c"], "can_stand": lambda *a: True, "on_vehicle": lambda *a: False, "is_empty": lambda *a: True,
    }.items():
        monkeypatch.setattr(composite, name, value)
    monkeypatch.setattr(composite.cfg, "DATA", tmp_path)
    out, notes = composite.plan("G420")
    assert notes["2,1"] == {"placements": 30, "donors": 5}


def ground(rows, noise=0.0):
    """Labels on flat ground: height is 0.45 times the distance below the horizon at row 20."""
    rng = np.random.default_rng(1)
    heights = 0.45 * (np.array(rows, float) - 20) * (1 + noise * rng.standard_normal(len(rows)))
    return np.c_[rng.uniform(800, 1100, len(rows)), rows, heights]


def test_height_is_right_where_labels_are_few_and_lie_to_one_side():
    """The case that made people on G340 1.5 times too tall: neighbours all far away in the scene."""
    rows = [*np.linspace(50, 460, 140), *np.linspace(640, 1060, 5)]
    labels = ground(rows, noise=0.05)
    nearest = labels[np.argsort(abs(labels[:, 1] - 676))[:15], 2]
    assert np.median(nearest) < 0.75 * 0.45 * 656  # the old rule
    assert local_height(labels, 1000, 676, 50) == pytest.approx(0.45 * 656, rel=0.1)
    assert local_height(labels, 1000, 60, 50) == pytest.approx(0.45 * 40, rel=0.1)


def test_height_ignores_people_who_bend_and_stays_within_real_heights():
    labels = ground(np.linspace(100, 400, 60), noise=0.03)
    labels[::7, 2] *= 0.5
    assert local_height(labels, 900, 250, 50) == pytest.approx(0.45 * 230, rel=0.06)
    assert local_height(labels, 900, 5, 50) >= labels[:, 2].min()


def test_sole_gap_is_the_loose_part_of_a_label_below_the_feet():
    piece, (x, y) = person()
    found = soles([piece] * 3)
    assert found == [(x - 0.5, y)] * 3
    assert sole_gap(found, [(x - 20, y - 100, x + 20, y)] * 3) == 0
    assert sole_gap(found, [(x - 20, y - 95, x + 20, y + 5)] * 3) == pytest.approx(0.05)
    empty = piece | {"mask": np.zeros_like(piece["mask"])}
    found = soles([piece, empty, piece])
    assert found[1] is None and sole_gap(found, [(x - 20, y - 100, x + 20, y)] * 3) == 0


def test_someone_who_bends_down_in_a_scored_frame_is_not_a_donor():
    class Usual:
        def at(self, x, y): return 100

    upright, bent = (0, 0, 40, 95), (0, 30, 60, 95)
    assert stands({"boxes": [upright] * 60}, Usual())
    assert not stands({"boxes": [upright] * 45 + [bent] * 15}, Usual())


def one_zone(tmp_path, monkeypatch, donors, heights, can_stand):
    (tmp_path / "donors" / "G420").mkdir(parents=True)
    (tmp_path / "donors" / "G420" / "donors.json").write_text(json.dumps(donors))
    (tmp_path / "footage.json").write_text(json.dumps({"c": {"frames": 9000}}))

    class Known:
        def __init__(self, camera): pass
        def at(self, x, y): return heights(y)

    for name, value in {
        "DONORS": tmp_path / "donors", "Heights": Known, "usable_zones": lambda c: {"2,1": {}},
        "real_rows": lambda c: [{"zone": "2,1", "unit": "a", "clip": "c", "box": (780, 300, 820, 350)}],
        "clips_of": lambda c, role: ["c"], "can_stand": can_stand, "on_vehicle": lambda *a: False, "is_empty": lambda *a: True,
    }.items():
        monkeypatch.setattr(composite, name, value)
    monkeypatch.setattr(composite.cfg, "DATA", tmp_path)
    return composite.plan("G420")


def test_size_and_soles_follow_real_labels(tmp_path, monkeypatch):
    # Filmed at the same spot, where people are usually 200 tall: one is 200, one 200, one 260.
    donors = [{"donor": f"d{n}", "file": str(n), "gap": gap, "boxes": [(500, top, 540, 600)] * 60,
               "soles": [(520, 600 - gap * (600 - top))] * 60}
              for n, (gap, top) in enumerate([(0.02, 400), (0.02, 400), (0.06, 340)])]
    out, _ = one_zone(tmp_path, monkeypatch, donors, lambda y: y / 3.0, lambda *a: True)
    assert {round(p["scale"] * p["donor_height"], 3) for p in out} == {round(350 / 3, 3)}
    lower = {p["donor"]: p["lower"] for p in out}
    assert lower["d0"] == 0 and lower["d2"] == pytest.approx(0.04 * 350 / 3)


def test_nobody_is_placed_with_their_soles_on_a_closed_door(tmp_path, monkeypatch):
    donors = [{"donor": "d", "file": "0", "gap": 0.04, "boxes": [(500, 400, 540, 600)] * 60,
               "soles": [(520, 592)] * 60}]
    door = lambda clip, x, y: y > 347  # the label ends at 350, the soles at about 345
    out, notes = one_zone(tmp_path, monkeypatch, donors, lambda y: y / 3.0, door)
    assert out == [] and notes["2,1"]["placements"] == 0


def test_listed_people_are_cut_from_exactly_the_judged_frames(monkeypatch):
    tracks = [walker(), walker(500, n=200)]
    monkeypatch.setattr(composite.manifest, "load_tracks", lambda clip: tracks)
    found = composite.listed_windows({"00": {"donor": "clip#1", "start": 70, "frames": 45}})
    assert found[0]["start"] == 70 and found[0]["clip"] == "clip"
    assert found[0]["stretch"] == [tracks[1]["boxes"][70 + i] for i in range(45)]


def test_nobody_is_placed_in_a_parked_vehicle_unless_someone_was_labelled_there(monkeypatch):
    monkeypatch.setattr(composite, "can_stand", lambda clip, x, y: x < 900)
    monkeypatch.setattr(composite, "on_vehicle", lambda clip, x, y: x > 500)
    monkeypatch.setattr(composite, "real_feet", lambda clip: np.array([[600.0, 300.0]]))
    assert composite.free_ground("c", 400, 300, 100)  # open ground
    assert composite.free_ground("c", 605, 300, 100)  # behind the vehicle, as a real person was
    assert not composite.free_ground("c", 620, 300, 100)
    assert not composite.free_ground("c", 950, 300, 100)  # a wall


def test_labels_cut_off_by_the_top_of_the_picture_say_nothing_about_height(monkeypatch):
    track = lambda box: {"keyframes": [0], "boxes": {0: box}}
    whole, cut = track([100, 100, 140, 220]), track([100, 0, 120, 60])
    monkeypatch.setattr(composite, "clips_of", lambda c, role: ["a"] if role == "scored" else [])
    monkeypatch.setattr(composite.manifest, "load_tracks", lambda clip: [whole, cut, whole])
    monkeypatch.setattr(composite.cfg, "frame_height", lambda c: 1080)
    assert composite.Heights("G1").points[:, 2].tolist() == [120, 120]


def test_box_of_a_person_above_the_top_edge_ends_at_the_edge_like_real_labels():
    piece, feet = person()
    _, box = blend(SCENE, piece, feet, 400, 60, 1.0, 1.0, CLEAR)
    assert box[1] == 0 and box[3] == pytest.approx(60, abs=2)
