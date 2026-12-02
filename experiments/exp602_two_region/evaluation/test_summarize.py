"""Check ties, omitted groups, model pairing and deterministic draws against sklearn."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from summarize import bootstrap


def test_grouped_average_precision() -> None:
    rng = np.random.default_rng(481)
    rows = pd.DataFrame(
        {
            "match_group": np.repeat([11, 65, 48, 96], 10),
            "label": np.tile([True] + [False] * 9, 4),
            "score": rng.integers(4, size=40),
        }
    ).sample(frac=1, random_state=9)
    rows["other"] = -rows.score
    columns = ["score", "other"]
    seed = 57
    points, draws = bootstrap(rows, columns, np.random.default_rng(seed), 112)
    reference_rng = np.random.default_rng(seed)
    groups = sorted(rows.match_group.unique())
    expected = []
    for _ in range(len(draws)):
        selected = reference_rng.choice(groups, size=len(groups))
        resampled = pd.concat([rows[rows.match_group == group] for group in selected])
        expected.append(
            [
                average_precision_score(resampled.label, resampled[col])
                for col in columns
            ]
        )
    np.testing.assert_allclose(draws, expected)
    np.testing.assert_allclose(
        points, [average_precision_score(rows.label, rows[col]) for col in columns]
    )
