from __future__ import annotations
from copy import deepcopy
import unittest
import numpy as np
from scipy.stats import bootstrap
from smz.geometry import GROUPS, LEVELS
from smz.statistics import ImageCounts, paired_draws, bca_interval
from smz.selection import choose_mode


def make_counts() -> ImageCounts:
    n=12
    gt=np.zeros((n,5),dtype=int)
    gt[:,1]=10
    gt[:,3]=10
    tp=np.zeros((n,4,5),dtype=int)
    for k in range(4):
        tp[:,k,1]=np.arange(n)%5+k
        tp[:,k,3]=np.arange(n)%3+k
    fp=np.arange(n*4).reshape(n,4)%3
    return ImageCounts(tuple(f'image-{i}' for i in range(n)),gt,tp,fp)


def rows() -> list[dict[str, object]]:
    return [dict(imgsz=z, RS_lower=.85, RC_lower=.85, FPPI_upper=.1,
                 pipeline_p95_ms=50., quality_precision_validated=True,
                 quality_bounds_family='bonferroni_12_one_sided_alpha_0.05') for z in LEVELS]


class StatisticsTests(unittest.TestCase):
    def test_multiplicity_and_same_draw_for_levels(self) -> None:
        c=make_counts(); idx=np.array([0,0,2])
        gt,tp,fp=c.totals(idx)
        np.testing.assert_array_equal(tp,2*c.tp[0]+c.tp[2])
        np.testing.assert_array_equal(fp,2*c.fp[0]+c.fp[2])
        self.assertEqual(c.metrics(idx)['R_S_640'],(1+1+3)/30)
        self.assertAlmostEqual(c.metrics(idx)['delta_S'],.2)

    def test_ratio_of_sums_not_mean_of_frame_recalls(self) -> None:
        gt=np.zeros((2,5),int); gt[:,1]=[1,9]
        tp=np.zeros((2,4,5),int); tp[0,:,1]=1
        c=ImageCounts(('a','b'),gt,tp,np.zeros((2,4),int))
        self.assertEqual(c.metrics(np.array([0,1]))['R_S_640'],.1)

    def test_negative_frames_in_FPPI(self) -> None:
        gt=np.zeros((2,5),int); tp=np.zeros((2,4,5),int); fp=np.ones((2,4),int)
        fp[0]=0
        self.assertEqual(ImageCounts(('a','b'),gt,tp,fp).metrics(np.arange(2))['FPPI_640'],.5)

    def test_contrast_formulas_known_values(self) -> None:
        m=make_counts().metrics(np.arange(12))
        self.assertAlmostEqual(m['H1'],.1)
        self.assertAlmostEqual(m['H2_difference'],-.05)
        self.assertAlmostEqual(m['H2_double'],-.2)
        self.assertAlmostEqual(m['H3_gain'],-.05)
        self.assertAlmostEqual(m['H3_minimum'],.08)

    def test_empty_C_does_not_invalidate_S(self) -> None:
        c=make_counts()
        self.assertEqual(bca_interval(c,'R_C_640',resamples=99)['status'],'insufficient_data')
        self.assertEqual(bca_interval(c,'R_S_640',resamples=499)['status'],'ok')

    def test_BCa_matches_independent_Scipy_scalar_ratio(self) -> None:
        c=make_counts(); seed=123; B=499
        ours=bca_interval(c,'R_S_640',resamples=B,seed=seed)
        direct=bootstrap((c.tp[:,1,1],c.gt[:,1]),lambda a,b: a.sum()/b.sum(),
                         vectorized=False,paired=True,method='BCa',n_resamples=B,
                         rng=np.random.default_rng(seed))
        self.assertAlmostEqual(ours['lower'],direct.confidence_interval.low,places=12)
        self.assertAlmostEqual(ours['upper'],direct.confidence_interval.high,places=12)

    def test_one_sided_BCa_is_lower_bound(self) -> None:
        r=bca_interval(make_counts(),'R_S_640',resamples=499,alternative='greater',confidence=.99)
        self.assertEqual(r['status'],'ok'); self.assertIsNone(r['upper'])
        self.assertLess(r['lower'],r['estimate'])

    def test_degenerate_does_not_pretend_zero_uncertainty(self) -> None:
        r=bca_interval(make_counts(),'H1',resamples=99)
        self.assertEqual(r['status'],'insufficient_data')

    def test_zero_denominator_resamples_reported_not_dropped(self) -> None:
        gt=np.zeros((3,5),int); gt[0,1]=1; gt[0,4]=1
        tp=np.zeros((3,4,5),int)
        c=ImageCounts(('a','b','c'),gt,tp,np.zeros((3,4),int))
        r=bca_interval(c,'R_C_640',resamples=99)
        self.assertEqual(r['status'],'insufficient_data')
        self.assertGreater(r['invalid_statistic_calls'],0)

    def test_draws_seed_and_repeats(self) -> None:
        a=paired_draws(4,20,4)
        np.testing.assert_array_equal(a,paired_draws(4,20,4))
        self.assertTrue(any(len(set(row))<4 for row in a))
        with self.assertRaises(ValueError): paired_draws(0,20,4)

    def test_invalid_counts_ids_and_indices(self) -> None:
        c=make_counts()
        with self.assertRaises(ValueError): ImageCounts(('a',)*12,c.gt,c.tp,c.fp)
        with self.assertRaises(ValueError): ImageCounts(c.image_ids,c.gt,c.tp+100,c.fp)
        with self.assertRaises(ValueError): c.totals(np.array([.5]))
        with self.assertRaises(ValueError): c.totals(np.array([12]))
        with self.assertRaises(ValueError): bca_interval(c,'typo')


class SelectionTests(unittest.TestCase):
    def test_boundary_pass_and_tie(self) -> None:
        r=choose_mode(rows())
        self.assertEqual(r['status'],'admissible_mode'); self.assertEqual(r['selected_imgsz'],320)

    def test_fastest_is_chosen_not_smallest(self) -> None:
        data=rows(); data[2]['pipeline_p95_ms']=20.
        self.assertEqual(choose_mode(data)['selected_imgsz'],960)

    def test_no_pass(self) -> None:
        data=rows()
        for r in data: r['RS_lower']=.84
        self.assertEqual(choose_mode(data)['status'],'no_admissible_configuration')

    def test_missing_C_with_no_pass(self) -> None:
        data=rows()
        for r in data: r['RC_lower']=None
        self.assertEqual(choose_mode(data)['status'],'insufficient_data')

    def test_valid_mode_survives_missing_other_mode(self) -> None:
        data=rows(); data[0]['RC_lower']=None
        self.assertEqual(choose_mode(data)['selected_imgsz'],640)

    def test_point_estimate_cannot_substitute_bound_or_precision(self) -> None:
        data=rows()
        for r in data: r['quality_bounds_family']='point_estimate'
        self.assertEqual(choose_mode(data)['status'],'insufficient_data')
        data=rows()
        for r in data: r['quality_precision_validated']=False
        self.assertEqual(choose_mode(data)['status'],'insufficient_data')

    def test_invalid_modes_and_nan(self) -> None:
        with self.assertRaises(ValueError): choose_mode(rows()[:3])
        data=rows(); data[1]['RS_lower']=float('nan')
        with self.assertRaises(ValueError): choose_mode(data)


if __name__=='__main__': unittest.main()
