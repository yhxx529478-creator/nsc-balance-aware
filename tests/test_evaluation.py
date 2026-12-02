"""Controlled checks for calibration, training isolation and official selection parity."""
import copy
import math
import unittest

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
import core as C
import development_helpers as R


class CompletionTests(unittest.TestCase):
    """Exercise numerical and evaluation behavior independently of trained labels."""

    def test_zero_strength(self):
        """Zero targets recover the original score, including all-zero penalties."""
        self.assertEqual(C.calibrate([0,0],0),0)
        panel = [dict(original=1.2345678901234),dict(original=0)]
        self.assertEqual(C.score_values(panel,[9,0],0),[C.EV.canonical(panel[0]["original"]),0])

    def test_uniform_analytic_solution(self):
        """A uniform penalty has a known finite coefficient."""
        coefficient = C.calibrate([2,2,2],0.1)
        self.assertAlmostEqual(coefficient,0.1/(2*0.9),places=10)

    def test_unattainable_strength(self):
        """Zero penalties impose a strict upper limit on achievable mean discount."""
        for values,target in (([0,1],0.5),([0,0],0.1),([1,1],1.0)):
            with self.assertRaises(ValueError):
                C.calibrate(values,target)

    def test_invalid_calibration(self):
        """Nonfinite or negative inputs fail before searching for a coefficient."""
        for values,target in (([],0),([math.nan],0),([-1],0),([1],math.inf),([1],-0.1)):
            with self.assertRaises(ValueError):
                C.calibrate(values,target)

    def test_heterogeneous_calibration(self):
        """Calibration matches means even when many architectures remain untouched."""
        values = [0,0,0.001,0.2,2]
        coefficient = C.calibrate(values,0.02)
        self.assertAlmostEqual(C.mean_discount(values,coefficient),0.02,places=11)

    def test_overflow_discount(self):
        """Large finite products yield bounded discounts and finite scores."""
        self.assertEqual(C.discount(1e300,1e300),1)
        score = C.score_values([dict(original=1e300)],[1e300],1e300)[0]
        self.assertTrue(math.isfinite(score))
        self.assertGreater(score,0)

    def test_sparse_count(self):
        """A strict training threshold reproduces the requested positive count."""
        threshold = C.sparse_threshold([1,2,3,4],[0,1,0,1])
        self.assertEqual(threshold,2.5)
        self.assertEqual(sum(v>threshold for v in [1,2,3,4]),2)

    def test_sparse_tied_boundary(self):
        """Tied global statistics cannot always match sparsity exactly."""
        threshold = C.sparse_threshold([1,1,1,1],[0,1,0,1])
        self.assertEqual(threshold,1)
        self.assertEqual(sum(v>threshold for v in [1,1,1,1]),0)

    def test_sparse_boundary_counts(self):
        """No positive excess gives no control penalty; all-positive uses zero."""
        self.assertEqual(C.sparse_threshold([1,2],[0,0]),2)
        self.assertEqual(C.sparse_threshold([1,2],[1,1]),0)

    def test_split_does_not_use_labels(self):
        """The same widths and seed retain the same split after label changes."""
        panel = [dict(width=i//10,quality=i) for i in range(40)]
        train,test = C.split_indices(panel,99,0.3)
        self.assertEqual(len(test),12)
        self.assertFalse(set(train)&set(test))
        changed = [dict(r,quality=-r["quality"]) for r in panel]
        self.assertEqual((train,test),C.split_indices(changed,99,0.3))
        self.assertNotEqual((train,test),C.split_indices(panel,100,0.3))

    def test_train_only_lambda_selection(self):
        """Held-out qualities cannot change the training-selected coefficient."""
        grid = {0:[0,1,9,8],1:[1,0,5,6]}
        self.assertEqual(C.choose_coefficient(grid,[0,1,100,-100],[0,1]),0)
        self.assertEqual(C.choose_coefficient(grid,[0,1,-100,100],[0,1]),0)
        self.assertEqual(C.choose_coefficient(grid,[1,0,-100,100],[0,1]),1)

    def test_canonical_ties(self):
        """The official comparison precision preserves near-identical score ties."""
        values = [C.EV.canonical(1),C.EV.canonical(1+1e-13)]
        result = C.EV.pair_summary(values,[1,2],[(1,0)])
        self.assertEqual(result["score_only_ties"],1)
        self.assertIsNone(result["tau_b"])

    def test_transition_ties_and_flips(self):
        """New ties stay distinct from full correction or damage."""
        result = C.transitions([0,1,2],[2,1,1],[2,1,0],[(1,0),(2,0),(2,1)])
        self.assertEqual(result["corrected"],2)
        self.assertEqual(result["wrong_to_tied"],1)
        self.assertEqual(result["damaged"],0)

    def test_budget_official_parity(self):
        """Both score ties and uniform selection reproduce the course evaluator."""
        for values in ([1,1,1,1],None):
            result, sets = C.selection_trials([0,1,2,3],values,3,[10,20,30,40],123,200)
            self.assertEqual(result,C.EV.select_trials([0,1,2,3],values,3,[10,20,30,40],123))
            self.assertEqual(len(sets),200)
            self.assertTrue(all(len(set(s))==3 for s in sets))
            self.assertGreater(len(set(sets)),1)
        with self.assertRaises(ValueError):
            C.selection_trials([0],None,3,[10],1,200)

    def test_all_fits_ignore_heldout_data(self):
        """Changing held-out labels and architecture statistics leaves all fits unchanged."""
        panel = [dict(original=100+i,positional=80+i,parameters=1000+i,flops=2000+i,
                      quality=-i,adjacent=.02*(i+1),global_cv2=.1*(i+1),
                      excess=.01*(i+1) if i%2 else 0) for i in range(8)]
        def grid_for(data):
            """Build deterministic candidate scores from synthetic capacity summaries."""
            return {m:{a:C.score_values(data,C.penalties(data,m),a) for a in [0,.1,.25,.5,1,2]}
                    for m in ("adjacent","global_cv2","excess")}
        original, fits, threshold = R.fit_methods(panel,[0,1,2,3],grid_for(panel))
        changed = copy.deepcopy(panel)
        for row in changed[4:]:
            row.update(quality=999,adjacent=8,global_cv2=9,excess=7)
        modified, other_fits, other_threshold = R.fit_methods(changed,[0,1,2,3],grid_for(changed))
        self.assertEqual(fits,other_fits)
        self.assertEqual(threshold,other_threshold)
        for name in original:
            self.assertEqual(original[name][:4],modified[name][:4])

    def test_final_access_guard(self):
        """The guard rejects a synthetic final-label path without accessing any file."""
        with self.assertRaises(PermissionError):
            C.deny_final_labels("open",("C:/synthetic-only/FINAL_LABELS.JSON",))
        C.deny_final_labels("open",("C:/synthetic-only/development_labels.json",))


if __name__ == "__main__":
    unittest.main(verbosity=2)

