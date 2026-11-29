#!/usr/bin/env python3
"""Average several LaMAria estimates of one recording into one.

    python scripts/lamaria_average_estimates.py out.txt run_a.txt run_b.txt [run_c.txt ...]

The estimates (nanosecond timestamps, x y z qx qy qz qw, as the submission's slam/<sequence>.txt) come from runs of
the chain on other images of the same recording (lamaria_ba_chain.py kf_phase). Each is brought onto the first by
the rigid transform of their common poses (rotation and translation, no scale), then the positions are averaged and
the rotations are averaged as unit quaternions (sign-aligned, normalized mean), at the first estimate's timestamps;
the others are interpolated there. Only the recording's own estimates are used.
"""
import argparse

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def rigid(src, dst):
    """dst ~ R src + t."""
    ms, md = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((dst - md).T @ (src - ms))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    return r, md - r @ ms


def resample(est, t):
    """est's positions and rotations at times t (inside its span)."""
    p = np.stack([np.interp(t, est[:, 0], est[:, 1 + i]) for i in range(3)], 1)
    rot = Slerp(est[:, 0], Rotation.from_quat(est[:, 4:8]))(t)
    return p, rot


def average(estimates):
    ref = estimates[0]
    t0 = max(e[0, 0] for e in estimates)
    t1 = min(e[-1, 0] for e in estimates)
    keep = (ref[:, 0] >= t0) & (ref[:, 0] <= t1)
    t = ref[keep, 0]
    p_ref = ref[keep, 1:4]
    ps, qs = [p_ref], [ref[keep, 4:8]]
    for e in estimates[1:]:
        p, rot = resample(e, t)
        r, tr = rigid(p, p_ref)
        ps.append(p @ r.T + tr)
        q = (Rotation.from_matrix(r) * rot).as_quat()
        q *= np.sign((q * qs[0]).sum(1))[:, None]
        qs.append(q)
    q = np.mean(qs, axis=0)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.c_[t, np.mean(ps, axis=0), q]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out")
    p.add_argument("estimates", nargs="+")
    a = p.parse_args()
    out = average([np.loadtxt(f) for f in a.estimates])
    np.savetxt(a.out, out, fmt=["%d"] + ["%.6f"] * 3 + ["%.9f"] * 4)
    print(f"{len(out)} poses from {len(a.estimates)} estimates")


if __name__ == "__main__":
    main()
