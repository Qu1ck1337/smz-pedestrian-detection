from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from smz.legacy_bdd import normalize_legacy_frame, read_legacy_split, exclude_degenerate_boxes
from smz.geometry import legacy_bdd_box_to_xyxy, groups_for_box
from smz.census import census_frames


def sample() -> dict:
    return {'name': 'a', 'frames': [{'objects': [{'id': 1, 'category': 'person',
            'box2d': {'x1': 0., 'y1': 0., 'x2': 10., 'y2': 44.},
            'attributes': {'occluded': False, 'truncated': False}}]}]}


class LegacyTests(unittest.TestCase):
    def test_explicit_degenerate_audit_keeps_empty_frame(self) -> None:
        f = normalize_legacy_frame(sample(), 'a.json')
        f['labels'][0]['box2d']['x2'] = 0
        original = deepcopy(f)
        out, audit = exclude_degenerate_boxes([f])
        self.assertEqual(f, original)
        self.assertEqual(out[0]['labels'], [])
        self.assertEqual(audit[0]['id'], 1)
        self.assertEqual(audit[0]['reason'], 'nonpositive_extent')

    def test_filter_refuses_clipping_or_malformed_geometry(self) -> None:
        for value in (1300, float('nan'), '10'):
            f = normalize_legacy_frame(sample(), 'a.json')
            f['labels'][0]['box2d']['x2'] = value
            with self.assertRaises(ValueError): exclude_degenerate_boxes([f])

    def test_normalize_preserves_source_objects(self) -> None:
        raw = sample(); original = deepcopy(raw)
        normalized = normalize_legacy_frame(raw, 'labels/train/a.json')
        self.assertEqual(normalized['name'], 'a.jpg')
        self.assertEqual(normalized['labels'], raw['frames'][0]['objects'])
        normalized['labels'][0]['id'] = 2
        self.assertEqual(raw, original)

    def test_unknown_visibility_is_not_false(self) -> None:
        raw = sample(); raw['frames'][0]['objects'][0]['attributes'] = {}
        f = normalize_legacy_frame(raw, 'labels/val/a.json')
        r = census_frames([f], coordinate_convention='bdd-legacy-continuous', target_category='person')
        self.assertEqual(r['GT']['S'], 1); self.assertEqual(r['GT']['C'], 0)

    def test_no_plus_one_at_group_boundaries(self) -> None:
        b = legacy_bdd_box_to_xyxy({'x1': 0, 'y1': 0, 'x2': 31.5, 'y2': 32})
        self.assertEqual(groups_for_box(b), ('S',))
        b = legacy_bdd_box_to_xyxy({'x1': 0, 'y1': 0, 'x2': 10, 'y2': 43.5})
        self.assertNotIn('C', groups_for_box(b, False, False))

    def test_invalid_boxes_fail(self) -> None:
        for b in ({'x1': 0, 'y1': 0, 'x2': 0, 'y2': 10},
                  {'x1': 0, 'y1': 0, 'x2': float('nan'), 'y2': 10},
                  {'x1': False, 'y1': 0, 'x2': 1, 'y2': 10}, {}):
            with self.assertRaises(ValueError): legacy_bdd_box_to_xyxy(b)

    def test_wrong_structure_fails(self) -> None:
        cases = [({}, 'a.json'), (sample(), '../a.json'), (sample(), 'b.json')]
        multi = sample(); multi['frames'] *= 2; cases.append((multi, 'a.json'))
        dup = sample(); dup['frames'][0]['objects'] *= 2; cases.append((dup, 'a.json'))
        attr = sample(); attr['frames'][0]['objects'][0]['attributes']['occluded'] = 'false'
        cases.append((attr, 'a.json'))
        for raw, path in cases:
            with self.assertRaises(ValueError): normalize_legacy_frame(raw, path)

    def test_negative_frame_retained(self) -> None:
        raw = sample(); raw['frames'][0]['objects'] = []
        f = normalize_legacy_frame(raw, 'labels/val/a.json')
        r = census_frames([f], coordinate_convention='bdd-legacy-continuous', target_category='person')
        self.assertEqual(r['images'], 1); self.assertEqual(r['negative_images'], 1)

    def test_zip_split_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'labels.zip'
            with ZipFile(path, 'w') as z:
                z.writestr('labels/train/a.json', json.dumps(sample()))
                raw = sample(); raw['name'] = 'b'
                z.writestr('labels/val/b.json', json.dumps(raw))
            self.assertEqual([f['name'] for f in read_legacy_split(path, 'val')], ['b.jpg'])
            with self.assertRaises(ValueError): read_legacy_split(path, 'test')

    def test_census_known_answers(self) -> None:
        r = census_frames([normalize_legacy_frame(sample(), 'a.json')],
                          coordinate_convention='bdd-legacy-continuous', target_category='person')
        self.assertEqual(r['GT']['C'], 1)
        self.assertEqual(r['images_with_group']['C'], 1)


if __name__ == '__main__':
    unittest.main()
