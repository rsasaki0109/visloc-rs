#!/usr/bin/env python3
"""Degrade a planar wheel odometry (TUM) to test how much a localizer leans on it.

Re-integrates the odometry's body-frame increments with:

- a distance scale error (`--scale`, 1.05: 5% too far);
- a curvature bias (`--yaw-per-m`, deg per metre: unequal wheel radii);
- yaw noise (`--yaw-noise`, deg per sqrt(metre));
- `--slips` slip episodes of 1 s that lose 60% of the translation, and as many
  bumps that turn the heading by `--bump-deg` either way.

The episodes fall at random times (`--seed`) at least 5 s from either end.

    scripts/degrade_wheel_odometry.py wheel_odom.tum worse.tum \\
        --scale 1.10 --yaw-per-m 5 --yaw-noise 2 --slips 3 --bump-deg 5
"""
import argparse
import math
import random


def degrade(rows, scale=1.0, yaw_per_m=0.0, yaw_noise=0.0, slips=0, bump_deg=0.0, seed=7):
    """rows: [(t, x, y, heading)] -> the same, re-integrated with the errors."""
    rng = random.Random(seed)
    t0, t1 = rows[0][0], rows[-1][0]
    slip_at = [rng.uniform(t0 + 5, t1 - 5) for _ in range(slips)]
    bump_at = sorted(rng.uniform(t0 + 5, t1 - 5) for _ in range(slips))
    x_w, y_w, h_w = rows[0][1], rows[0][2], rows[0][3]
    out = [(rows[0][0], x_w, y_w, h_w)]
    bump = 0
    for (_ta, xa, ya, ha), (tb, xb, yb, hb) in zip(rows, rows[1:]):
        c, s = math.cos(ha), math.sin(ha)
        dx, dy = xb - xa, yb - ya
        fx, fy = c * dx + s * dy, -s * dx + c * dy
        dh = (hb - ha + math.pi) % (2 * math.pi) - math.pi
        d = math.hypot(fx, fy)
        k = scale * (0.4 if any(t <= tb < t + 1.0 for t in slip_at) else 1.0)
        fx, fy = fx * k, fy * k
        dh += math.radians(yaw_per_m) * d
        dh += math.radians(yaw_noise) * math.sqrt(d) * rng.gauss(0, 1)
        while bump < len(bump_at) and bump_at[bump] <= tb:
            dh += math.radians(bump_deg) * rng.choice((-1, 1))
            bump += 1
        c, s = math.cos(h_w), math.sin(h_w)
        x_w += c * fx - s * fy
        y_w += s * fx + c * fy
        h_w += dh
        out.append((tb, x_w, y_w, h_w))
    return out


def add_arguments(ap):
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--yaw-per-m", type=float, default=0.0)
    ap.add_argument("--yaw-noise", type=float, default=0.0)
    ap.add_argument("--slips", type=int, default=0)
    ap.add_argument("--bump-deg", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7)


def errors(a):
    return dict(scale=a.scale, yaw_per_m=a.yaw_per_m, yaw_noise=a.yaw_noise,
                slips=a.slips, bump_deg=a.bump_deg, seed=a.seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("output")
    add_arguments(ap)
    a = ap.parse_args()
    rows = []
    for line in open(a.input):
        if line.startswith("#") or not line.strip():
            continue
        t, x, y, _z, _qx, _qy, qz, qw = map(float, line.split())
        rows.append((t, x, y, 2 * math.atan2(qz, qw)))
    out = degrade(rows, **errors(a))
    with open(a.output, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, x, y, h in out:
            f.write(f"{t:.9f} {x:.6f} {y:.6f} 0 0 0 {math.sin(h / 2):.9f} {math.cos(h / 2):.9f}\n")


if __name__ == "__main__":
    main()
