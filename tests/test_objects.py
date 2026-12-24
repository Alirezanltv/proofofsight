import json

import numpy as np
import pytest

from proofofsight import objects

CLIP = "2018-03-05.10-00-00.10-05-00.school.G419"


@pytest.fixture
def marks(tmp_path, monkeypatch):
    def write(items):
        path = tmp_path / "objects.json"
        path.write_text(json.dumps({"G419": items}))
        monkeypatch.setattr(objects, "FILE", path)
        objects.base_map.cache_clear()
        objects._vehicles.cache_clear()

    yield write
    objects.base_map.cache_clear()
    objects._vehicles.cache_clear()


WALL = {"name": "wall", "outline": [[100, 100], [199, 100], [199, 299], [100, 299]], "base": 300}


def test_object_hides_only_people_behind_it(marks):
    marks([WALL])
    assert objects.hidden_share(CLIP, (100, 100, 200, 250)) == pytest.approx(1)
    assert objects.hidden_share(CLIP, (100, 200, 200, 350)) == 0  # feet in front of the wall


def test_half_hidden(marks):
    marks([WALL])
    assert objects.hidden_share(CLIP, (150, 100, 250, 250)) == pytest.approx(0.5, abs=0.01)


def test_objects_can_belong_to_one_clip(marks):
    marks([WALL | {"clips": ["another clip"]}])
    assert objects.hidden_share(CLIP, (100, 100, 200, 250)) == 0


def test_nearest_object_wins_where_two_overlap(marks):
    marks([WALL | {"base": 900}, WALL])
    assert objects.base_map(CLIP)[150, 150] == 900
    assert not objects.hides(np.array([300]), 300).any()


DOOR = "2018-03-05.10-00-00.10-05-00.school.G420"


def test_nobody_is_placed_on_a_closed_door(monkeypatch, tmp_path):
    marks = {"G420": [{"name": "door", "outline": [[100, 0], [200, 0], [200, 300], [100, 300]],
                       "base": 0, "no_standing": True, "clips": [DOOR]}]}
    path = tmp_path / "objects.json"
    path.write_text(json.dumps(marks))
    monkeypatch.setattr(objects, "FILE", path)
    objects._outlines.cache_clear()
    objects.base_map.cache_clear()
    assert not objects.can_stand(DOOR, 150, 290) and objects.can_stand(DOOR, 150, 310)
    assert objects.can_stand(DOOR.replace("10-00-00", "11-00-00"), 150, 290)  # the camera had moved
    assert not objects.base_map("2018-03-11.11-00-00.11-05-00.school.G420").any()
    objects._outlines.cache_clear()
    objects.base_map.cache_clear()


def test_a_bar_counts_if_two_clips_show_it(marks, monkeypatch):
    clips = [CLIP, "b.G419", "c.G419"]
    seen = {CLIP: [10], "b.G419": [10, 20], "c.G419": [30]}  # columns with a bar, per clip

    def bars(image, region):
        found = np.zeros(region.shape, bool)
        found[:, image] = True
        return found & region

    monkeypatch.setattr(objects, "_bars", bars)
    monkeypatch.setattr(objects.cv2, "imread", lambda path: seen[path.split("/")[-1][:-4]])
    outline = [[0, 0], [99, 0], [99, 99], [0, 99]]
    marks([{"name": "railing", "outline": outline, "base": 900, "bars": clips, "clips": clips}])
    assert np.flatnonzero(objects.base_map(CLIP)[50]).tolist() == [10]
    marks([{"name": "railing", "outline": outline, "base": 900, "bars": True}])
    assert np.flatnonzero(objects.base_map(CLIP)[50]).tolist() == [10]
    assert np.flatnonzero(objects.base_map("b.G419")[50]).tolist() == [10, 20]


def test_nobody_is_pasted_over_a_person_who_never_leaves(monkeypatch, tmp_path):
    seated = {"name": "seated person", "outline": [[100, 100], [150, 100], [150, 200], [100, 200]],
              "base": 0, "occupied": True, "clips": [CLIP]}
    path = tmp_path / "objects.json"
    path.write_text(json.dumps({"G419": [seated]}))
    monkeypatch.setattr(objects, "FILE", path)
    objects._staying.cache_clear()
    objects.base_map.cache_clear()
    assert objects.occupied(CLIP, (120, 80, 180, 220)) and not objects.occupied(CLIP, (300, 80, 360, 220))
    assert not objects.occupied(CLIP.replace("10-00-00", "11-00-00"), (120, 80, 180, 220))
    assert not objects.base_map(CLIP).any()
    objects._staying.cache_clear()
    objects.base_map.cache_clear()


def test_a_slanted_object_has_a_base_for_every_column(marks):
    marks([WALL | {"base": [[100, 200], [200, 300]]}])
    bases = objects.base_map(CLIP)
    assert bases[150, 100] == 200 and bases[150, 150] == 250 and bases[150, 250] == 0


def test_a_vehicle_at_an_angle_stands_on_its_wheels_and_covers_the_ground_beneath_it(marks):
    # Rear wheel down to row 200 on the left, front wheel to row 300 on the right, a gap between.
    car = [[100, 100], [400, 100], [400, 300], [350, 300], [350, 220], [150, 180], [150, 200], [110, 200], [100, 170]]
    line = objects.ground_line({"outline": car, "base": 300, "solid": True})
    assert line[105] == 200 and line[375] == 300 and 200 < line[250] < 300
    assert objects.ground_line({"outline": car, "base": 300})[120] == 300  # only vehicles have wheels
    marks([{"name": "car", "outline": car, "base": 300, "solid": True}])
    assert objects.on_vehicle(CLIP, 250, 220)  # under the body, below the drawn outline
    assert not objects.on_vehicle(CLIP, 120, 215)  # beside the rear wheel, in front of the car
    assert objects.hidden_share(CLIP, (110, 100, 140, 215)) == 0


def test_a_pasted_person_is_hidden_by_the_same_foot_row_that_drew_them(marks):
    marks([{"name": "wall", "outline": [[100, 100], [200, 100], [200, 300], [100, 300]], "base": 300}])
    assert objects.hidden_share(CLIP, (100, 150, 200, 298)) == pytest.approx(1)
    assert objects.hidden_share(CLIP, (100, 150, 200, 298), 301) == 0
