"""Checks for the leakage-free transforms and the evaluation splits."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pfspot import robustness as rb  # noqa: E402


def test_rank_normal_uses_training_data_only():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"a": rng.normal(size=200)})
    test1 = pd.DataFrame({"a": rng.normal(size=50)})
    test2 = pd.concat([test1, pd.DataFrame({"a": [100.0] * 50})], ignore_index=True)
    tr1, te1 = rb.rank_normal_fit_transform(train, test1)
    tr2, te2 = rb.rank_normal_fit_transform(train, test2)
    assert np.allclose(tr1, tr2)
    assert np.allclose(te1.a, te2.a.iloc[:50])
    assert abs(tr1.a.mean()) < 1e-9 and abs(tr1.a.std(ddof=0) - 1) < 0.05


def test_test_value_equal_to_training_value_gets_its_score():
    train = pd.DataFrame({"a": np.arange(10.0)})
    tr, te = rb.rank_normal_fit_transform(train, pd.DataFrame({"a": [3.0]}))
    assert np.isclose(te.a.iloc[0], tr.a.iloc[3])


def test_chronological_split_is_ordered():
    dates = pd.Series(pd.date_range("2000-01-01", periods=100, freq="W")).sample(frac=1, random_state=0)
    (_, tr, te), = rb.chronological_split(dates.reset_index(drop=True), 0.2)
    d = dates.reset_index(drop=True)
    assert d.iloc[tr].max() < d.iloc[te].min()
    assert len(te) == 20


def test_uncertain_mask_flags_collisions_and_self_titled():
    sp = pd.DataFrame({"album": ["Swimming", "Swimming", "Blue"], "artist": ["A", "B", "C"]})
    df = pd.DataFrame({"title": ["Swimming", "Blue", "Weezer"], "artist": ["A", "C", "Weezer"]})
    m = rb.uncertain_title_mask(sp, df)
    assert m["title collision"].tolist() == [True, False, False]
    assert m["self-titled"].tolist() == [False, False, True]
