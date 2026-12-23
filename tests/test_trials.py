import pytest

from proofofsight import trials


def test_hits_use_only_confident_detections():
    box = [0, 0, 10, 10]
    rows = [{"box": box, "detections": [[0, 0, 10, 10, 0.4]]},
            {"box": box, "detections": [[0, 0, 10, 10, 0.6]]}]
    assert [r["hit"] for r in trials.with_hits(rows)] == [False, True]


def test_held_out_rows_cannot_be_saved_as_development(tmp_path, monkeypatch):
    monkeypatch.setattr(trials, "RAW", tmp_path)
    row = {"clip": "2018-03-05.10-00-00.10-05-00.school.G299"}
    with pytest.raises(ValueError):
        trials.save([row], "development", "real")


def test_prefetch_passes_errors_on():
    def bad():
        yield 1
        raise OSError("broken video")

    items = trials._prefetch(bad(), 2)
    assert next(items) == 1
    with pytest.raises(OSError, match="broken"):
        next(items)
