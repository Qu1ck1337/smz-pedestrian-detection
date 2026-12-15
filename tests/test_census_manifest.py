from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from smz.census import census_frames
from smz.manifest import collect_manifest, sha256_file, write_json_new


def label(i: int, *, occ: bool | None=False, tr: bool | None=False) -> dict:
    attrs={}
    if occ is not None: attrs['occluded']=occ
    if tr is not None: attrs['truncated']=tr
    return dict(id=i,category='pedestrian',box2d=dict(x1=0,y1=0,x2=9,y2=49),attributes=attrs)


def frames() -> list[dict]:
    return [dict(name='a.jpg',labels=[label(1),label(2)]),
            dict(name='b.jpg',labels=[label(3,occ=True,tr=True),label(4,occ=None)]),
            dict(name='c.jpg',labels=[])]


class CensusTests(unittest.TestCase):
    def test_counts_C_histogram_and_negative_frames(self) -> None:
        r=census_frames(frames(),coordinate_convention='scalabel-inclusive')
        self.assertEqual(r['GT']['S'],4); self.assertEqual(r['GT']['C'],2)
        self.assertEqual(r['images_with_group']['C'],1)
        self.assertEqual(r['C_objects_per_image_histogram_including_zero'],{0:2,2:1})
        self.assertEqual(r['negative_images'],1)
        self.assertEqual(r['C_exclusions']['S_height_band_excluded_unique'],2)
        self.assertEqual(r['C_exclusions']['occluded_true'],1)
        self.assertEqual(r['C_exclusions']['truncated_true'],1)
        self.assertEqual(r['C_exclusions']['occluded_unknown'],1)
        self.assertFalse(r['actual_C_sufficiency_established'])

    def test_does_not_mutate_source(self) -> None:
        f=frames(); original=deepcopy(f)
        census_frames(f,coordinate_convention='scalabel-inclusive')
        self.assertEqual(f,original)

    def test_unknown_attributes_not_false(self) -> None:
        f=[dict(name='a',labels=[label(1,occ=None,tr=None)])]
        r=census_frames(f,coordinate_convention='scalabel-inclusive')
        self.assertEqual(r['GT']['C'],0)

    def test_reject_duplicate_frames_ids_missing_labels(self) -> None:
        for f in ([frames()[0]]*2,[dict(name='a')],
                  [dict(name='a',labels=[label(1),label(1)])]):
            with self.assertRaises(ValueError): census_frames(f,coordinate_convention='scalabel-inclusive')

    def test_alias_not_silently_mixed(self) -> None:
        f=frames(); f[0]['labels'][0]['category']='person'
        with self.assertRaises(ValueError): census_frames(f,coordinate_convention='scalabel-inclusive')

    def test_explicit_convention_and_visibility_validation(self) -> None:
        with self.assertRaises(ValueError): census_frames(frames(),coordinate_convention='guess')
        f=frames(); f[0]['labels'][0]['attributes']['occluded']='false'
        with self.assertRaises(ValueError): census_frames(f,coordinate_convention='scalabel-inclusive')

    def test_reject_bad_geometry(self) -> None:
        f=frames(); f[0]['labels'][0]['box2d']['x2']=2000
        with self.assertRaises(ValueError): census_frames(f,coordinate_convention='scalabel-inclusive')


class ManifestTests(unittest.TestCase):
    def test_sha_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.json'; write_json_new(p,{'x':1})
            self.assertEqual(len(sha256_file(p)),64)
            with self.assertRaises(FileExistsError): write_json_new(p,{'x':2})
            with self.assertRaises(ValueError): write_json_new(Path(d)/'bad.json',{'x':float('nan')})
            self.assertFalse((Path(d)/'bad.json').exists())

    def test_role_validation(self) -> None:
        with self.assertRaises(ValueError): collect_manifest('imagined_GPU')


if __name__=='__main__': unittest.main()
