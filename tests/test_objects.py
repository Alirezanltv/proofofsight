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

    yield write
    objects.base_map.cache_clear()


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


def test_nobody_is_placed_on_a_closed_door(monkeypatch, tmp_path):
    marks = {"G420": [{"name": "door", "outline": [[100, 0], [200, 0], [200, 300], [100, 300]],
                       "base": 0, "no_standing": True}]}
    path = tmp_path / "objects.json"
    path.write_text(json.dumps(marks))
    monkeypatch.setattr(objects, "FILE", path)
    objects._walls.cache_clear()
    objects.base_map.cache_clear()
    assert not objects.can_stand("G420", 150, 290) and objects.can_stand("G420", 150, 310)
    assert not objects.base_map("2018-03-11.11-00-00.11-05-00.school.G420").any()
    objects._walls.cache_clear()
    objects.base_map.cache_clear()
