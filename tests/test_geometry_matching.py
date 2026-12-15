from __future__ import annotations
import unittest
import numpy as np
from smz.geometry import (groups_for_box, scalabel_box_to_xyxy, prepare_image,
                          letterbox_map, iou_matrix, boxes_array)
from smz.matching import match_frame


class GeometryTests(unittest.TestCase):
    def test_actual_tensor_dimensions_and_pixel_content(self) -> None:
        bgr = np.zeros((720, 1280, 3), np.uint8)
        bgr[:] = [10, 100, 200]
        for level, h in ((320, 192), (640, 384), (960, 544), (1280, 736)):
            with self.subTest(level=level):
                t, m = prepare_image(bgr, level)
                self.assertEqual(t.shape, (1, 3, h, level))
                self.assertEqual(t.dtype, np.float32)
                self.assertTrue(t.flags.c_contiguous)
                np.testing.assert_allclose(t[0, :, m.top, m.left], [200/255, 100/255, 10/255])
                np.testing.assert_allclose(t[0, :, 0, 0], [114/255]*3)

    def test_nonnative_no_upscale_and_odd_padding(self) -> None:
        m = letterbox_map((101, 203), 320)
        self.assertEqual(m.ratio, 1.)
        self.assertEqual((m.left, m.right, m.top, m.bottom), (10, 11, 13, 14))
        t, _ = prepare_image(np.zeros((101, 203, 3), np.uint8), 320)
        self.assertEqual(t.shape, (1, 3, 128, 224))

    def test_coordinates_known_answer_and_roundtrip(self) -> None:
        boxes = [[100, 200, 120, 250], [0, 0, 1280, 720]]
        m = letterbox_map((720, 1280), 640)
        np.testing.assert_array_equal(m.forward(boxes)[0], [50, 112, 60, 137])
        for level in (320, 640, 960, 1280):
            m = letterbox_map((720, 1280), level)
            np.testing.assert_allclose(m.inverse(m.forward(boxes)), boxes, atol=1e-12)

    def test_clip_original_bounds(self) -> None:
        m = letterbox_map((720, 1280), 640)
        np.testing.assert_array_equal(m.inverse([[-5, 0, 650, 390]]), [[0, 0, 1280, 720]])

    def test_native_content_has_no_resize(self) -> None:
        bgr = np.random.default_rng(9).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        t, m = prepare_image(bgr, 1280)
        np.testing.assert_array_equal(t[0, :, m.top:m.top+720], bgr[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)/255)

    def test_size_boundaries(self) -> None:
        for side, wanted in ((15.99, {'S','T'}), (16, {'S'}), (31.99, {'S'}),
                             (32, {'M'}), (95.99, {'M'}), (96, {'L'})):
            self.assertEqual(set(groups_for_box([0,0,side,side])), wanted)

    def test_C_boundaries_visibility_and_S_requirement(self) -> None:
        for height in (44, 56):
            self.assertIn('C', groups_for_box([0,0,10,height], False, False))
        for height in (43.99, 56.01):
            self.assertNotIn('C', groups_for_box([0,0,10,height], False, False))
        for occ, tr in ((True,False),(False,True),(None,False),(False,None)):
            self.assertNotIn('C', groups_for_box([0,0,10,50],occ,tr))
        self.assertNotIn('C', groups_for_box([0,0,30,50],False,False))
        with self.assertRaises(ValueError):
            groups_for_box([0,0,10,50],0,False)

    def test_inclusive_conversion_known_sizes(self) -> None:
        b = scalabel_box_to_xyxy(dict(x1=10,y1=20,x2=25,y2=35))
        self.assertEqual(b, [10,20,26,36])
        self.assertEqual(set(groups_for_box(b)), {'S'})  # 16×16, не tiny
        self.assertEqual(scalabel_box_to_xyxy(dict(x1=0,y1=0,x2=0,y2=0)),[0,0,1,1])

    def test_invalid_boxes_and_empty(self) -> None:
        self.assertEqual(boxes_array([]).shape,(0,4))
        for b in ([[0,0,0,1]], [[0,0,float('nan'),1]], [[1,2,3]]):
            with self.assertRaises(ValueError): boxes_array(b)
        with self.assertRaises(ValueError): letterbox_map((0,720),640)
        with self.assertRaises(ValueError): prepare_image(np.zeros((2,2,3)),640)

    def test_iou_known_answer(self) -> None:
        np.testing.assert_allclose(iou_matrix([[0,0,2,2]],[[1,0,3,2]]),[[1/3]])
        self.assertEqual(iou_matrix([],[[0,0,1,1]]).shape,(0,1))


class MatchingTests(unittest.TestCase):
    def test_duplicate_predictions_are_FP(self) -> None:
        r = match_frame([[0,0,10,10]]*2,[.6,.9],[[0,0,10,10]])
        self.assertEqual(r.pairs,((1,0),))
        self.assertEqual(r.false_positives,(0,))

    def test_one_prediction_cannot_match_two_GT(self) -> None:
        r = match_frame([[0,0,10,10]],[.9],[[0,0,10,10]]*2)
        self.assertEqual(r.pairs,((0,0),))
        self.assertEqual(r.false_negatives,(1,))

    def test_pedestrian_priority_over_rider_and_duplicate(self) -> None:
        r = match_frame([[0,0,10,10]]*2,[.9,.8],[[0,0,10,10]],[[0,0,10,10]])
        self.assertEqual(r.pairs,((0,0),))
        self.assertEqual(r.false_positives,(1,))
        self.assertEqual(r.ignored_rider,())

    def test_rider_only_predictions_ignored(self) -> None:
        r = match_frame([[0,0,10,10]]*2,[.9,.8],[],[[0,0,10,10]])
        self.assertEqual(r.ignored_rider,(0,1))
        self.assertEqual(r.false_positives,())

    def test_empty_frames(self) -> None:
        self.assertEqual(match_frame([],[],[]).pairs,())
        self.assertEqual(match_frame([],[],[[0,0,1,1]]).false_negatives,(0,))
        self.assertEqual(match_frame([[0,0,1,1]],[.9],[]).false_positives,(0,))

    def test_confidence_and_iou_equality(self) -> None:
        r = match_frame([[0,0,10,10],[0,0,10,10]],[.25,.249],[[0,0,20,10]])
        self.assertEqual(r.pairs,((0,0),))
        self.assertEqual(r.below_confidence,(1,))

    def test_ties_stable(self) -> None:
        self.assertEqual(match_frame([[0,0,1,1]]*2,[.9,.9],[[0,0,1,1]]*2).pairs,((0,0),(1,1)))

    def test_best_available_not_best_already_used(self) -> None:
        r=match_frame([[0,0,10,10],[0,0,10,10]],[.9,.8],[[0,0,10,10],[1,0,11,10]])
        self.assertEqual(r.pairs,((0,0),(1,1)))

    def test_invalid_scores(self) -> None:
        for scores in ([float('nan')],[],[1.1]):
            with self.assertRaises(ValueError): match_frame([[0,0,1,1]],scores,[])


if __name__=='__main__': unittest.main()

class FrameEvaluationTests(unittest.TestCase):
    def test_group_assignment_follows_single_matching(self) -> None:
        from smz.evaluation import evaluate_frame
        from smz.geometry import GROUPS
        # Рамки разных групп перекрываются; единственная детекция не может дать два TP.
        gt=[dict(id='small',xyxy=[0,0,31,31]),dict(id='medium',xyxy=[0,0,32,32])]
        r=evaluate_frame([[0,0,31,31]],[.9],gt)
        self.assertEqual(r['tp'][GROUPS.index('S')],1)
        self.assertEqual(r['tp'][GROUPS.index('M')],0)
        self.assertEqual(r['matches'].false_negatives,(1,))

    def test_C_and_S_count_same_found_object(self) -> None:
        from smz.evaluation import evaluate_frame
        from smz.geometry import GROUPS
        r=evaluate_frame([[0,0,10,50]],[.9],[dict(id='c',xyxy=[0,0,10,50],occluded=False,truncated=False)])
        self.assertEqual(r['tp'][GROUPS.index('S')],1)
        self.assertEqual(r['tp'][GROUPS.index('C')],1)
