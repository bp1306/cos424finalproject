import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pfspot import neighbors  # noqa: E402


def test_cosine_neighbors_match_existing_query():
    from pfspot.embedding import nearest_words

    rng = np.random.default_rng(24)
    vectors = pd.DataFrame(rng.normal(size=(20, 5)), index=[f"word{i}" for i in range(20)])
    result = neighbors.cosine_neighbors(vectors, k=4)
    assert not (result["word"] == result["neighbor"]).any()
    for word, rows in result.groupby("word"):
        expected = nearest_words(vectors, word, k=4)
        assert rows["neighbor"].tolist() == list(expected.index)
        np.testing.assert_allclose(rows["similarity"], expected.to_numpy())


def test_compare_uses_same_valid_words_across_different_dimensions():
    first = pd.DataFrame(
        [[1, 0], [2, 1], [0, 2], [0, 0], [np.nan, 1], [1, 2]],
        index=["a", "b", "c", "zero", "nan", "first only"],
    )
    second = pd.DataFrame(
        [[0, 1, 0], [1, 1, 1], [1, 0, 1], [1, 2, 1]],
        index=["c", "b", "a", "second only"],
    )

    left, right = neighbors.compare_embeddings(first, second, k=10)
    for table in (left, right):
        assert set(table["word"]) == {"a", "b", "c"}
        assert set(table["neighbor"]) == {"a", "b", "c"}
        assert len(table) == 6
    assert neighbors.neighbor_overlap(left, right).eq(1).all()


def test_overlap_and_mutual_links():
    vectors = pd.DataFrame([[1, 0], [1, 1], [0, 2], [-1, 1]], index=list("abcd"))
    other = vectors.rename(index={"a": "b", "b": "a"})
    left, right = neighbors.compare_embeddings(vectors, other, k=2)
    overlap = neighbors.neighbor_overlap(left, right)
    assert overlap.to_dict() == {"a": 1.0, "b": 1.0, "c": 0.5, "d": 0.5}
    result = neighbors.mutual_neighbors(left)
    assert set(zip(result["word"], result["neighbor"])) == {
        ("a", "b"), ("b", "a"), ("b", "c"), ("c", "b"), ("c", "d"), ("d", "c")
    }
