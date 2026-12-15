from __future__ import annotations
from pathlib import Path
import unittest
import yaml
from smz.geometry import LEVELS, letterbox_map

ROOT=Path(__file__).resolve().parents[1]


class ProtocolContractTests(unittest.TestCase):
    def test_frozen_protocol_geometry_and_thresholds(self) -> None:
        cfg=yaml.safe_load((ROOT/'config/experiment.yaml').read_text(encoding='utf-8'))
        self.assertEqual(tuple(cfg['resize']['imgsz_levels']),LEVELS)
        for level, wh in zip(LEVELS,cfg['resize']['expected_tensor_wh']):
            self.assertEqual(letterbox_map((720,1280),level).tensor_hw,tuple(reversed(wh)))
        self.assertEqual(cfg['selection']['false_negative_budget'],.15)
        self.assertEqual(cfg['selection']['small_recall_lower_bound_min'],.85)
        self.assertEqual(cfg['selection']['critical_recall_lower_bound_min'],.85)
        self.assertEqual(cfg['model']['confidence_threshold'],.25)
        self.assertEqual(cfg['data']['matching_iou'],.5)
        self.assertEqual(cfg['statistics']['bootstrap_unit'],'image')
