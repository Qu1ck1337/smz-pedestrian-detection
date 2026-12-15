"""Educational kinematic calculation only. Does not load data or assess road safety."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Scenario:
    speed_kmh: float
    frame_rate_hz: float
    design_latency_s: float
    actuator_delay_s: float
    deceleration_m_s2: float
    distance_margin_m: float
    appearance_distance_m: float
    person_height_m: float
    person_width_m: float
    focal_x_px: float
    focal_y_px: float

    def __post_init__(self) -> None:
        nonnegative = {"design_latency_s", "actuator_delay_s", "distance_margin_m"}
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a finite number")
            if not math.isfinite(value) or value < 0 or (value == 0 and key not in nonnegative):
                raise ValueError(f"Invalid {key}: {value}")

    @classmethod
    def from_json(cls, path: Path) -> Scenario:
        data = json.loads(path.read_text(encoding="utf-8"))
        names = {f.name for f in fields(cls)}
        if not isinstance(data, dict) or set(data) != names:
            raise ValueError("Configuration must contain exactly the Scenario fields")
        return cls(**data)


def calculate(s: Scenario) -> dict[str, Any]:
    """Use constant velocity before braking and constant deceleration afterward.

    The capture-phase wait is one full period in the conservative example.
    No conclusion about Recall probability is derived from kinematics.
    """
    v = s.speed_kmh / 3.6
    period = 1.0 / s.frame_rate_hz
    braking_distance = v * v / (2.0 * s.deceleration_m_s2)
    required = v * (period + s.design_latency_s + s.actuator_delay_s) + braking_distance + s.distance_margin_m
    kinetic_limit = (s.appearance_distance_m - braking_distance - s.distance_margin_m) / v - period - s.actuator_delay_s
    budget = min(period, kinetic_limit)
    h = s.focal_y_px * s.person_height_m / s.appearance_distance_m
    w = s.focal_x_px * s.person_width_m / s.appearance_distance_m
    return {
        "calculation_kind": "explicit_educational_assumptions_not_BDD100K_measurements",
        "assumptions": asdict(s),
        "speed_m_s": v,
        "period_ms": period * 1000.0,
        "braking_distance_m": braking_distance,
        "braking_time_s": v / s.deceleration_m_s2,
        "required_distance_first_cycle_m": required,
        "required_distance_after_one_missed_cycle_m": required + v * period,
        "kinematic_latency_limit_ms": kinetic_limit * 1000.0,
        "joint_latency_budget_ms": budget * 1000.0,
        "positive_latency_budget_exists": budget >= 0,
        "design_latency_meets_both_limits": s.design_latency_s <= budget,
        "first_cycle_distance_criterion_met": required <= s.appearance_distance_m,
        "next_cycle_distance_criterion_met": required + v * period <= s.appearance_distance_m,
        "projected_height_original_px": h,
        "projected_width_original_px": w,
        "equivalent_size_original_px": math.sqrt(w * h),
        "height_at_imgsz_640_px": h * 0.5,
        "height_at_imgsz_320_px": h * 0.25,
        "recall_requirement_derivable_from_kinematics_alone": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "config" / "scenario.json"
    parser.add_argument("--config", type=Path, default=default)
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    args = parser.parse_args()
    try:
        report = calculate(Scenario.from_json(args.config))
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        print(text, end="")
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"Configuration or calculation error: {exc}\n")


if __name__ == "__main__":
    main()
