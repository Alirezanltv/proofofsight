import json

import cv2
import numpy as np
import pytest

from proofofsight import report, share

SCENE = np.full((1080, 1920), 128, np.uint8)


def test_the_picture_is_made_from_the_published_numbers(tmp_path, monkeypatch):
    said = []
    import matplotlib.figure

    write = matplotlib.figure.Figure.text
    monkeypatch.setattr(matplotlib.figure.Figure, "text", lambda self, x, y, s, **k: (said.append(s), write(self, x, y, s, **k))[1])
    numbers = json.loads(report.path_of("held_out").read_text())
    share.draw(numbers, SCENE, tmp_path / "docs" / "x.png")
    assert cv2.imread(str(tmp_path / "docs" / "x.png")).shape == (1350, 1080, 3)
    text = " ".join(said)
    assert numbers["verdict"].lower() in text and "4 of 5" in text
    assert "90 zones of 9 cameras" in text and "21 points" in text and "MEVA" in text and "CC BY 4.0" in text


def test_no_usable_zone_is_cropped_away(tmp_path):
    numbers = {"zones": [{"camera": share.CAMERA, "zone": "2,0", "real_recall": 0.5, "synthetic_recall": 0.5}]}
    with pytest.raises(ValueError):
        share.draw(numbers, SCENE, tmp_path / "x.png")
