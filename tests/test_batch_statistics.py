from __future__ import annotations
import unittest
import numpy as np
from smz.batch_statistics import samples,metrics,matrix,evaluate,interval
from smz.statistics import ImageCounts,bca_interval

class BatchStatisticsTest(unittest.TestCase):
    def setUp(self) -> None:
        rng=np.random.default_rng(832)
        n=27
        gt=np.zeros((n,5),int);gt[:,1:4]=rng.integers(1,7,(n,3))
        tp=rng.binomial(gt[:,None,:],rng.uniform(.1,.8,(n,4,5)))
        self.c=ImageCounts(tuple(map(str,range(n))),gt,tp,rng.integers(0,4,(n,4)))
        self.table=matrix(self.c)

    def test_draws_preserve_image_multiplicity(self) -> None:
        actual=samples(self.table,71,123)
        expected=self.table[np.random.default_rng(123).integers(27,size=(71,27))].sum(axis=1)
        np.testing.assert_array_equal(actual,expected)

    def test_shared_metrics_match_reference(self) -> None:
        ix=[3,3,7,9,3]
        values=metrics(self.table[ix].sum(axis=0,keepdims=True))
        for k,x in self.c.metrics(ix).items():
            np.testing.assert_allclose(values[k],x,equal_nan=True)

    def test_bca_both_adjusted_tails(self) -> None:
        result=evaluate(self.table,401,61)
        for key,direction,bound,column in [('H2_difference','greater','lower','lo99'),('FPPI_320','less','upper','hi_quality')]:
            conf=.99 if direction=='greater' else 1-.05/12
            ref=bca_interval(self.c,key,resamples=401,seed=61,confidence=conf,alternative=direction)
            self.assertAlmostEqual(ref[bound],result[key][column])

    def test_degenerate_or_missing_fails_closed(self) -> None:
        for x in (np.ones(50),np.array([0.,.4,np.nan])):
            self.assertEqual(interval(.5,x,np.arange(7.),(.01,)),[None])
        self.assertIsNone(evaluate(self.table,30,1)['R_C_640']['lo95'])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError): samples(self.table,1,1)
        with self.assertRaises(ValueError): metrics(np.ones((4,3)))
        with self.assertRaises(ValueError): interval(.2,np.arange(7.),np.arange(5.),(-.1,))
