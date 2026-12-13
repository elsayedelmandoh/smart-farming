"""Where the laser has to point, in angles, from a pixel.

World frame: X right, Y forward along the bed, Z up. The camera sits at
(0, 0, h) and its optical axis is tilted ``tilt_deg`` forward from straight
down. Tilting matters: a camera pointed straight down has its own nadir at the
centre of the frame, and a pan/tilt laser mounted beside it cannot aim at the
ground under its own feet, so a nadir mount wastes the middle of every frame.

The laser is modelled as coaxial with the camera axis (a dichroic mirror, the
usual arrangement on a marking head). ``baseline_m`` breaks that assumption so
the cost of a real, offset mount can be measured instead of hand-waved.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Camera:
    width_px: int = 640
    height_px: int = 480
    hfov_deg: float = 60.0
    height_m: float = 0.60      # lens to soil
    tilt_deg: float = 15.0      # optical axis, forward of straight down

    @property
    def focal_px(self) -> float:
        return (self.width_px / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    def _ray(self, u: float, v: float) -> tuple[float, float, float]:
        a = math.radians(self.tilt_deg)
        f = (0.0, math.sin(a), -math.cos(a))
        r = (1.0, 0.0, 0.0)
        d = (0.0, math.cos(a), math.sin(a))
        xn = (u - self.width_px / 2.0) / self.focal_px
        yn = (v - self.height_px / 2.0) / self.focal_px
        return tuple(f[i] + xn * r[i] + yn * d[i] for i in range(3))

    def pixel_to_ground(self, u: float, v: float) -> tuple[float, float]:
        """Pixel -> (x, y) on the soil, in metres, relative to the camera nadir."""
        rx, ry, rz = self._ray(u, v)
        if rz >= -1e-9:
            raise ValueError("ray does not hit the ground: pixel is above the horizon")
        t = self.height_m / -rz
        return t * rx, t * ry

    def mm_per_px(self) -> float:
        """Ground sampling distance at the frame centre, in mm."""
        x0, y0 = self.pixel_to_ground(self.width_px / 2, self.height_px / 2)
        x1, y1 = self.pixel_to_ground(self.width_px / 2 + 1, self.height_px / 2)
        return math.hypot(x1 - x0, y1 - y0) * 1000.0

    def footprint_m(self) -> tuple[float, float]:
        pts = [self.pixel_to_ground(u, v) for u in (0, self.width_px) for v in (0, self.height_px)]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return max(xs) - min(xs), max(ys) - min(ys)

    def coverage_m2(self) -> float:
        w, h = self.footprint_m()
        return w * h


@dataclass(frozen=True)
class LaserHead:
    divergence_mrad: float = 1.0
    spot_at_exit_mm: float = 1.0
    baseline_m: float = 0.0   # horizontal offset from the camera axis

    def aim(self, cam: Camera, u: float, v: float) -> tuple[float, float, float, float]:
        """Return (pan_deg, tilt_deg_down, range_m, spot_radius_mm)."""
        x, y = cam.pixel_to_ground(u, v)
        dx, dy = x - self.baseline_m, y
        rng = math.sqrt(dx ** 2 + dy ** 2 + cam.height_m ** 2)
        pan = math.degrees(math.atan2(dx, dy))
        tilt = math.degrees(math.atan2(math.hypot(dx, dy), cam.height_m))
        spot = self.spot_at_exit_mm / 2.0 + rng * math.tan(math.radians(self.divergence_mrad) / 2000.0)
        return pan, tilt, rng, spot

    def spot_mm(self, cam: Camera, u: float, v: float) -> float:
        return self.aim(cam, u, v)[3]


def aim_error_mm(cam: Camera, servo_resolution_deg: float, px_error: float,
                 range_m: float, calibration_residual_deg: float = 0.05) -> dict:
    """Break the aim error into its causes instead of quoting one made-up number."""
    px_mm = cam.mm_per_px()
    servo_mm = 1000.0 * range_m * math.tan(math.radians(servo_resolution_deg) / 2.0)
    cal_mm = 1000.0 * range_m * math.tan(math.radians(calibration_residual_deg))
    detect_mm = px_error * px_mm
    return {
        "pixel_quantisation_mm": detect_mm,
        "servo_resolution_mm": servo_mm,
        "calibration_residual_mm": cal_mm,
        "total_rss_mm": math.sqrt(detect_mm ** 2 + servo_mm ** 2 + cal_mm ** 2),
        "ground_sampling_mm_per_px": px_mm,
    }


def min_resolution_for_error(cam: Camera, target_mm: float) -> tuple[int, int]:
    """Smallest frame where one pixel is worth ``target_mm`` on the ground."""
    focal = cam.height_m * 1000.0 / target_mm
    w = 2 * focal * math.tan(math.radians(cam.hfov_deg) / 2.0)
    return int(round(w)), int(round(w * cam.height_px / cam.width_px))


def bearing_from_pixel(cam: Camera, u: float, v: float) -> tuple[float, float]:
    """The two numbers the servo actually needs, nothing else."""
    pan, tilt, _, _ = LaserHead().aim(cam, u, v)
    return pan, tilt
