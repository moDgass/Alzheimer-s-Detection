import unittest
import pandas as pd
from study import join, stats, pipeline, LABELS, STRUCTURE, COGNITION


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.a = pd.DataFrame(dict(RID=[1,2], Test_data=[0,1], Diagnosis=["AD","CN"]))
        self.b = pd.DataFrame(dict(RID=[2,1], Test_data=[1,0], Age=[52,67]))

    def test_alignment_and_leakage(self):
        self.assertEqual(join([self.a,self.b]).loc[1,"Age"],67)
        self.assertFalse(set(STRUCTURE+COGNITION)&{"RID","Test_data","Diagnosis","FDG_PET"})

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            join([self.a,self.b.assign(RID=[1,1])])

    def test_inconsistent_flags_or_ids(self):
        for b in (self.b.assign(Test_data=[0,1]), self.b.iloc[:1]):
            with self.assertRaises(ValueError):
                join([self.a,b])

    def test_imputation_and_metric_order(self):
        model=pipeline(1).fit(pd.DataFrame({"x":[1.,2.,3.,None]}),[0,1,1,0])
        self.assertEqual(model[0].statistics_[0],2.)
        self.assertEqual(stats(LABELS,LABELS)["macro_f1"],1.)

    def test_paired_changes_preserve_class_sizes_and_direction(self):
        from study import paired_change
        y = LABELS + ["AD"] * 5
        changed = y.copy()
        changed[0] = "AD"
        result = paired_change(y, changed, y)
        self.assertEqual(result["interval_95"], [.2, .2])
        self.assertEqual(result["gained"], 1)
        self.assertEqual(result["groups"]["AD"]["n"], 6)
        self.assertEqual(paired_change(y, y, changed)["lost"], 1)
        with self.assertRaises(ValueError):
            paired_change(y, y, y[:-1])

    def test_identical_predictions_have_zero_uncertainty_in_the_difference(self):
        from study import paired_change
        self.assertEqual(paired_change(LABELS, LABELS, LABELS)["interval_95"], [0, 0])
