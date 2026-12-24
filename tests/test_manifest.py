import io
import json
import tarfile

import pytest

from proofofsight import config as cfg
from proofofsight import manifest
from proofofsight.manifest import choose, in_viewpoint


def test_moved_cameras_keep_one_viewpoint():
    assert not in_viewpoint("2018-03-12.10-00-00.10-05-00.school.G638")
    assert in_viewpoint("2018-03-13.10-00-00.10-05-00.school.G638")
    assert in_viewpoint("2018-03-05.10-00-00.10-05-00.school.G299")


def test_views_that_overlap_are_on_one_side():
    for group in (("G299", "G330"), ("G336", "G341", "G436"), ("G419", "G420"),
                  ("G340", "G424"), ("G505", "G506")):
        assert len({cfg.SPLIT[c] for c in group}) == 1


def test_choice_separates_scored_and_donor_clips():
    clips = {f"c{i}": [((0, 0), 100.0)] * (10 + i) for i in range(6)}
    scored, donor, zones = choose(clips, 3)
    assert not set(scored) & set(donor)
    assert zones["0,0"]["tracks"] >= cfg.MIN_TRACKS


def test_zone_without_tall_enough_donors_is_not_usable():
    clips = {"a": [((0, 0), 200.0)] * 25, "b": [((1, 1), 50.0)] * 9, "c": [((1, 1), 50.0)] * 8}
    _, _, zones = choose(clips, 1)
    assert zones["0,0"]["donors_tall_enough"] == 0 and not zones["0,0"]["usable"]


def test_donor_ties_go_to_the_clip_with_more_people():
    clips = {"s": [((0, 0), 100.0)] * 50, "a_empty": [], "b": [((0, 0), 100.0)] * 12,
             "c": [((0, 0), 100.0)] * 15}
    _, donor, _ = choose(clips, 1)
    assert set(donor) == {"b", "c"}


def _archive(path, clips, box="10 20 30 80"):
    with tarfile.open(path, "w:gz") as archive:
        for clip in clips:
            for kind, text in (("geom", f"- {{'geom': {{'g0': '{box}', 'id0': 9, 'id1': 1, 'keyframe': True, 'ts0': 5}}}}"),
                               ("types", "- {'types': {'cset3': {'person': 1.0}, 'id1': 1}}")):
                info = tarfile.TarInfo(f"x/{clip}.{kind}.yml")
                info.size = len(text)
                archive.addfile(info, io.BytesIO(text.encode()))


def test_labels_are_fetched_for_the_published_clips_without_choosing_again(tmp_path, monkeypatch, capsys):
    """A fresh clone gets its label tracks; manifest.json and tracks that exist stay as they are."""
    one, two, other = (f"2018-03-11.10-0{i}-00.10-05-00.school.G299" for i in range(3))
    plan = tmp_path / "manifest.json"
    plan.write_text(json.dumps({"cameras": {"G299": {"clips": [{"clip": one}, {"clip": two}]}}}))
    before = plan.read_bytes()
    monkeypatch.setattr(cfg, "MANIFEST", plan)
    monkeypatch.setattr(manifest, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(manifest, "TRACKS", tmp_path / "tracks")
    monkeypatch.setattr(manifest, "fetch_labels", lambda: None)
    monkeypatch.setattr(manifest, "build", lambda: pytest.fail("chose the clips again"))
    manifest.LABELS.mkdir()
    manifest.TRACKS.mkdir()
    (manifest.TRACKS / f"{two}.json").write_text("mine")
    _archive(manifest.LABELS / "large.tar.gz", [one, two, other, *(f"spare{i}" for i in range(50))])
    _archive(manifest.LABELS / "small.tar.gz", [one], box="11 21 31 81")  # read last, as when they were chosen
    manifest.main()
    assert plan.read_bytes() == before
    assert sorted(p.stem for p in manifest.TRACKS.iterdir()) == [one, two]
    assert (manifest.TRACKS / f"{two}.json").read_text() == "mine"
    assert manifest.load_tracks(one)[0]["boxes"] == {5: (11, 21, 31, 81)}
    assert "labels of 1 clips" in capsys.readouterr().out
