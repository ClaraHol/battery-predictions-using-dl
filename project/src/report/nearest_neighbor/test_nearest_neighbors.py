"""Run with python3 project/src/report/test_nearest_neighbors.py."""
import unittest
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from nearest_neighbor_analysis import fold, ranks_and_gaps, splits
from neighbor_data import CONDITIONS, LIFE, REPRESENTATIONS, load_data
from neighbor_svr import weights


class TestNeighbors(unittest.TestCase):
    def test_voltage_pca_and_physical_inputs_are_used_as_saved(self):
        names = ("mlp_original", "mlp_v3", "nsf_original", "nsf_v3", "pca14")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "benchmark.npz"
            arrays = {name: np.arange(112).reshape(4, 28) + i for i, name in enumerate(names)}
            np.savez(path, **arrays, conditions=np.ones((4, 3)), y=np.arange(100, 104),
                     chemistry=["a", "a", "b", "b"], cell_id=["01", "02", "03", "04"])
            manifest = dict(n_cells=4, inputs={k: k for k in names},
                            feature_sets={k: {"columns": list(range(28))} for k in names})
            path.with_suffix(".json").write_text(json.dumps(manifest))
            meta, data, _ = load_data(SimpleNamespace(data=path, input_dir=None))
            self.assertEqual(list(meta.index), ["01", "02", "03", "04"])
            self.assertEqual(set(data), set(names))
            for name in REPRESENTATIONS:
                np.testing.assert_array_equal(data[name], arrays[name])

    def test_ties_and_rank_cap(self):
        _, lo, hi, _, ranked = ranks_and_gaps(np.array([2., 1., 1.]), 100,
                                               np.array([180., 110., 130.]), 1)
        np.testing.assert_array_equal(lo, [1, 1, 3])
        np.testing.assert_array_equal(hi, [2, 2, 3])
        self.assertEqual(ranked.shape, (1, 2))
        self.assertEqual(ranked[0, 1], 20)

    def test_no_positive_importance(self):
        self.assertTrue(np.isnan(weights(np.array([-1., 0.]))).all())
        np.testing.assert_allclose(weights(np.array([1., 3., -2.])), [.25, .75, 0])

    def test_held_out_lifetimes_and_candidates(self):
        rng = np.random.default_rng(42)
        meta = pd.DataFrame({"chemistry": np.repeat(["a", "b", "c"], 8),
                             LIFE: rng.uniform(100, 800, 24)})
        meta[CONDITIONS] = np.tile([[25, 1, 2], [30, 1, 2]], (12, 1))
        x = pd.DataFrame(rng.normal(size=(24, 4)))
        args = SimpleNamespace(seed=42, repeats=3, max_rank=20)
        for train, test, loco in list(splits(meta))[:2]:
            changed = meta.copy()
            changed.loc[test, LIFE] *= 3
            def run(d):
                return fold("model", "features", x, d, train, test, loco, args)
            rows, pairs, _, w = run(meta)
            _, other, _, w2 = run(changed)
            pd.testing.assert_frame_equal(w, w2)
            pd.testing.assert_frame_equal(pairs.drop(columns=["gap_log", "gap_efc"]),
                                          other.drop(columns=["gap_log", "gap_efc"]))
            self.assertFalse((pairs.cell_id == pairs.neighbor_id).any())
            for row in rows:
                i = row["cell_id"]
                ix = train
                if row["scope"] == "same_protocol":
                    ix = train[meta.loc[train, CONDITIONS[0]] == meta.loc[i, CONDITIONS[0]]]
                if loco:
                    self.assertTrue((meta.loc[ix, "chemistry"] != meta.loc[i, "chemistry"]).all())
                self.assertEqual(row["candidates"], len(ix))
                expected = abs(meta.loc[ix, LIFE] - meta.loc[i, LIFE]).mean()
                self.assertAlmostEqual(row["random_efc"], expected)


if __name__ == "__main__":
    unittest.main()
