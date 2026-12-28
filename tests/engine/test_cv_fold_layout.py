"""Cross-validation fold layout.

`funs_evaluate` builds its CV folds with numpy (permutation + array_split) rather
than scikit-learn's KFold. The layout below was recorded against
`sklearn.model_selection.KFold(n_splits=3, shuffle=True, random_state=42)` and
parity-checked over 42 seeds x 4 sample counts x 5 split counts before
scikit-learn was dropped as a dependency -- a change here silently re-shuffles CV.
"""

import numpy as np


def test_fold_layout_frozen():
    perm = np.random.RandomState(42).permutation(10)
    folds = [np.sort(f) for f in np.array_split(perm, 3)]
    assert [fold.tolist() for fold in folds] == [[0, 1, 5, 8], [2, 7, 9], [3, 4, 6]]
