import numpy as np

from proofofsight import chances

MEASURED = {
    "real": {"logit": -0.4, "noise": 0.5, "between_sd": 1.2, "within_sd": 1.8},
    "synthetic": {"logit": 1.0, "noise": 0.8, "between_sd": 1.7, "within_sd": 1.8},
    "donor_sd": 0.8,
}


def study(monkeypatch, between, within, zones=30):
    donors = tuple(f"d{i % 10}" for i in range(30))
    plan = tuple((f"G{c}", str(z), 25, donors) for c in range(6) for z in range(zones))
    monkeypatch.setattr(chances, "layout", lambda: plan)
    return chances.draw(np.random.default_rng(0), MEASURED, between, within)


def test_simulated_zones_follow_the_layout_and_the_hidden_correlation(monkeypatch):
    recalls = lambda zs: np.array([[z.real.mean(), z.synthetic.mean()] for z in zs]).T
    alike = study(monkeypatch, (0.95, 0.5, 0.5), (0.95, 0.5, 0.5))
    unrelated = study(monkeypatch, (0, 0, 0), (0, 0, 0), 200)
    assert len(alike) == 180 and all(len(z.real) == 25 and len(z.synthetic) == 30 for z in alike)
    assert chances.stats.spearman(*recalls(alike)) > 0.8
    groups = np.array([z.camera for z in unrelated])
    assert abs(chances.stats.within_camera(*recalls(unrelated), groups)) < 0.15


def test_impossible_hidden_correlations_become_the_nearest_possible_ones():
    root = chances._root((1.0, 0.9, 0.1))
    found = root @ root.T
    assert np.allclose(np.diag(found), 1) and (np.abs(found) <= 1 + 1e-9).all()


def test_scores_keep_the_average_and_the_measured_noise():
    s = chances._scores(np.random.default_rng(1), np.full(20000, 0.3), 0.5)
    assert abs(s.mean() - 0.3) < 0.01 and abs(s.var() - 0.5 * 0.21) < 0.01
