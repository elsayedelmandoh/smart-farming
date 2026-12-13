import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from laserweeder.controller import ServoSpec, out_of_reach, plan  # noqa: E402
from laserweeder.geometry import (Camera, LaserHead, aim_error_mm,  # noqa: E402
                                  min_resolution_for_error)


def test_frame_centre_maps_in_front_of_the_head():
    cam = Camera()
    x, y = cam.pixel_to_ground(cam.width_px / 2, cam.height_px / 2)
    assert abs(x) < 1e-9
    assert abs(y - cam.height_m * math.tan(math.radians(cam.tilt_deg))) < 1e-6


def test_nadir_mount_is_degenerate():
    cam = Camera(tilt_deg=0.0)
    pan, tilt, _, _ = LaserHead().aim(cam, cam.width_px / 2, cam.height_px / 2)
    assert tilt < 1e-6, "a nadir camera puts a target directly under the head"


def test_baseline_costs_aim_accuracy():
    cam = Camera()
    u, v = cam.width_px / 2, cam.height_px / 2
    coax = LaserHead(baseline_m=0.0).aim(cam, u, v)
    offset = LaserHead(baseline_m=0.05).aim(cam, u, v)
    assert abs(offset[0] - coax[0]) > 5.0, "a 50 mm offset must move the pan angle"


def test_mm_per_px_matches_footprint():
    cam = Camera()
    w, _ = cam.footprint_m()
    assert abs(w * 1000 / cam.width_px - cam.mm_per_px()) < 0.5


def test_resolution_for_one_millimetre():
    cam = Camera()
    w, h = min_resolution_for_error(cam, 1.0)
    assert 600 < w < 900 and h < w


def test_aim_error_is_in_millimetres():
    cam = Camera()
    e = aim_error_mm(cam, servo_resolution_deg=0.3, px_error=1.0, range_m=0.62)
    assert 1.0 < e["servo_resolution_mm"] < 5.0
    assert e["total_rss_mm"] > e["pixel_quantisation_mm"]


def test_plan_times_add_up():
    targets = [(1, 0.0, 75.0), (2, 3.0, 76.0), (3, -3.0, 74.0)]
    shots, stats = plan(targets, ServoSpec(), dwell_s=0.1)
    assert stats["n_targets"] == 3
    assert abs(shots[-1].t_end - stats["total_s"]) < 1e-9
    assert stats["targets_per_min"] > 0


def test_out_of_reach():
    assert out_of_reach([(1, 90.0, 70.0)]) == [1]
