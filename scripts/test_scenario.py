"""Checks of arithmetic and input handling; not experimental or safety validation."""
from dataclasses import asdict
import math
from pathlib import Path
import tempfile
import unittest

from scenario import Scenario, calculate


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = Scenario.from_json(Path(__file__).resolve().parents[1] / "config" / "scenario.json")
        cls.result = calculate(cls.scenario)

    def test_period(self):
        self.assertAlmostEqual(self.result["period_ms"], 50.0)

    def test_distance(self):
        self.assertAlmostEqual(self.result["braking_distance_m"], 16.0751028806584)
        self.assertAlmostEqual(self.result["required_distance_first_cycle_m"], 22.2417695473251)

    def test_latency(self):
        self.assertAlmostEqual(self.result["kinematic_latency_limit_ms"], 68.59259259259)
        self.assertAlmostEqual(self.result["joint_latency_budget_ms"], 50.0)

    def test_projection(self):
        self.assertAlmostEqual(self.result["projected_height_original_px"], 49.1111111111)
        self.assertTrue(0 < self.result["equivalent_size_original_px"] < 32)

    def test_one_extra_cycle(self):
        self.assertTrue(self.result["first_cycle_distance_criterion_met"])
        self.assertFalse(self.result["next_cycle_distance_criterion_met"])

    def test_no_probability_claim(self):
        self.assertFalse(self.result["recall_requirement_derivable_from_kinematics_alone"])

    def test_invalid_positive_parameters(self):
        for key in ["speed_kmh", "frame_rate_hz", "deceleration_m_s2", "appearance_distance_m"]:
            with self.subTest(key=key):
                data = asdict(self.scenario); data[key] = 0
                with self.assertRaises(ValueError):
                    Scenario(**data)

    def test_reject_nonfinite_and_boolean(self):
        for value in [math.inf, math.nan, True, "50"]:
            with self.subTest(value=value):
                data = asdict(self.scenario); data["speed_kmh"] = value
                with self.assertRaises(ValueError):
                    Scenario(**data)

    def test_infeasible_short_distance(self):
        data = asdict(self.scenario); data["appearance_distance_m"] = 10
        result = calculate(Scenario(**data))
        self.assertFalse(result["positive_latency_budget_exists"])
        self.assertFalse(result["design_latency_meets_both_limits"])

    def test_reject_extra_or_missing_fields(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "bad.json";p.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                Scenario.from_json(p)


if __name__ == "__main__":
    unittest.main()
