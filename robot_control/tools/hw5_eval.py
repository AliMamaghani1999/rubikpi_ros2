#!/usr/bin/env python3
"""HW5: coverage of a run, from its logged trajectory.

Usage: python3 hw5_eval.py lawnmower|bounce [stamp]     (latest run if no stamp)
       python3 hw5_eval.py compare LAWNMOWER_STAMP BOUNCE_STAMP
Reads ~/HW5/logs/pose_<mode>_<stamp>.csv (robot pose estimate every 0.5 s).
The robot sweeps a strip COVER_WIDTH wide: each pair of consecutive poses covers a capsule of that width.
Coverage is the swept fraction of the coverable area, the allowed area for the robot center (walls moved in
by robot radius + margin) widened by half the sweep width, because that is all the robot can reach.
Writes ~/HW5/results/coverage_<mode>_<stamp>.png (trajectory and swept area) and, with compare,
~/HW5/results/coverage_compare.png (coverage against time for both modes).
"""
import csv, glob, math, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FT = 0.3048
HW5 = os.path.expanduser('~/HW5')
ARENA = 8 * FT
ROBOT_RADIUS, MARGIN, COVER_WIDTH = 0.15, 0.10, 0.20     # same as coverage_control.py
RES = 0.01
LO, HI = ROBOT_RADIUS + MARGIN, ARENA - ROBOT_RADIUS - MARGIN


def latest(mode):
    return sorted(p.split(f'pose_{mode}_')[1][:-4] for p in glob.glob(os.path.join(HW5, 'logs', f'pose_{mode}_*.csv')))[-1]


def load(mode, stamp):
    rows = list(csv.DictReader(open(os.path.join(HW5, 'logs', f'pose_{mode}_{stamp}.csv'))))
    return np.array([[float(r['t']), float(r['x']), float(r['y'])] for r in rows])


def grid():
    xs = np.arange(0, ARENA + RES / 2, RES) + RES / 2
    X, Y = np.meshgrid(xs, xs)
    r = COVER_WIDTH / 2
    # coverable: within r of the allowed rectangle for the robot center
    dx = np.maximum(np.maximum(LO - X, X - HI), 0)
    dy = np.maximum(np.maximum(LO - Y, Y - HI), 0)
    coverable = np.hypot(dx, dy) <= r
    return X, Y, coverable


def sweep(pose, X, Y):
    """time at which each cell was first swept (inf if never)"""
    first = np.full(X.shape, np.inf)
    r = COVER_WIDTH / 2
    for (t0, x0, y0), (_, x1, y1) in zip(pose, pose[1:]):
        # only the cells near this segment
        i0 = max(int((min(y0, y1) - r) / RES) - 1, 0); i1 = int((max(y0, y1) + r) / RES) + 2
        j0 = max(int((min(x0, x1) - r) / RES) - 1, 0); j1 = int((max(x0, x1) + r) / RES) + 2
        Xs, Ys = X[i0:i1, j0:j1], Y[i0:i1, j0:j1]
        vx, vy = x1 - x0, y1 - y0
        t = np.clip(((Xs - x0) * vx + (Ys - y0) * vy) / max(vx * vx + vy * vy, 1e-12), 0, 1)
        d = np.hypot(Xs - (x0 + t * vx), Ys - (y0 + t * vy))
        sub = first[i0:i1, j0:j1]
        sub[(d <= r) & (sub == np.inf)] = t0
    return first


def coverage_curve(first, coverable, times):
    total = coverable.sum()
    return np.array([((first <= t) & coverable).sum() / total for t in times])


def style(ax):
    ax.add_patch(Rectangle((0, 0), 8, 8, fill=False, lw=1.2, color='#222'))
    ax.add_patch(Rectangle((LO / FT, LO / FT), (HI - LO) / FT, (HI - LO) / FT, fill=False, ls=':', lw=0.8, color='#777'))
    for line in open(os.path.join(HW5, 'map.txt')):
        if line.strip() and not line.startswith('#'):
            k, x, y, _ = line.split(',')
            ax.plot(float(x) / FT, float(y) / FT, 's', ms=3.5, color='#222')
            ax.annotate(k, (float(x) / FT, float(y) / FT), xytext=(3, 3), textcoords='offset points', fontsize=5.5, color='#444')
    ax.set_xlim(-0.3, 8.3); ax.set_ylim(-0.3, 8.3); ax.set_aspect('equal')
    ax.set_xticks(range(9)); ax.set_yticks(range(9)); ax.tick_params(labelsize=6)
    ax.set_xlabel('x (ft)', fontsize=7); ax.set_ylabel('y (ft)', fontsize=7)
    ax.grid(lw=0.3, color='#ececec')
    for sp in ax.spines.values():
        sp.set_visible(False)


def one(mode, stamp):
    pose = load(mode, stamp)
    X, Y, coverable = grid()
    first = sweep(pose, X, Y)
    T = pose[-1, 0]
    cov = coverage_curve(first, coverable, [T])[0]
    dist = np.sum(np.hypot(np.diff(pose[:, 1]), np.diff(pose[:, 2])))
    t90 = next((t for t in np.arange(0, T + 1, 1.0) if coverage_curve(first, coverable, [t])[0] >= 0.9), None)
    print(f'{mode} run {stamp}: {T:.0f} s, driven {dist:.1f} m ({dist / FT:.0f} ft), coverage {cov * 100:.1f}% '
          f'of {coverable.sum() * RES * RES:.2f} m2 coverable'
          + (f', 90% reached at {t90:.0f} s' if t90 is not None else ', never reached 90%'))
    gaps = coverable & ~np.isfinite(first)
    print(f'uncovered: {gaps.sum() * RES * RES * 1e4:.0f} cm2')

    fig, ax = plt.subplots(figsize=(4.2, 4.5), dpi=250)
    shown = np.where(coverable & np.isfinite(first), 1.0, np.nan)
    ax.imshow(shown, origin='lower', extent=(0, ARENA / FT, 0, ARENA / FT), cmap='Blues', vmin=0, vmax=3, interpolation='nearest')
    holes = np.where(gaps, 1.0, np.nan)
    ax.imshow(holes, origin='lower', extent=(0, ARENA / FT, 0, ARENA / FT), cmap='Reds', vmin=0, vmax=1.4, interpolation='nearest')
    ax.plot(pose[:, 1] / FT, pose[:, 2] / FT, '-', lw=0.6, color='#1f4e9c')
    ax.plot(pose[0, 1] / FT, pose[0, 2] / FT, 'o', ms=5, mfc='none', mec='#222')
    style(ax)
    ax.set_title(f'{mode.capitalize()}: {cov * 100:.1f}% covered in {T:.0f} s', fontsize=8, loc='left')
    ax.plot([], [], '-', color='#1f4e9c', lw=0.8, label='Estimated path (every 0.5 s)')
    ax.add_patch(Rectangle((0, 0), 0, 0, color='#c6dbef', label=f'Swept ({COVER_WIDTH * 100:.0f} cm wide)'))
    ax.add_patch(Rectangle((0, 0), 0, 0, color='#d62f26', label='Coverable, not swept'))
    ax.plot([], [], ':', color='#777', label='Virtual boundary (robot center)')
    ax.legend(fontsize=5.5, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    fig.tight_layout()
    out = os.path.join(HW5, 'results', f'coverage_{mode}_{stamp}.png')
    fig.savefig(out)
    print(f'plot: {out}')
    return pose, first, coverable


def compare(s_lawn, s_bounce):
    fig, ax = plt.subplots(figsize=(4.2, 2.6), dpi=250)
    for mode, stamp, color in (('lawnmower', s_lawn, '#2a6fdb'), ('bounce', s_bounce, '#d9822b')):
        pose = load(mode, stamp)
        X, Y, coverable = grid()
        first = sweep(pose, X, Y)
        times = np.arange(0, pose[-1, 0] + 1, 2.0)
        curve = coverage_curve(first, coverable, times)
        ax.plot(times, curve * 100, color=color, lw=1.4, label=f'{mode.capitalize()} ({curve[-1] * 100:.0f}% at {times[-1]:.0f} s)')
    ax.set_xlabel('Time (s)', fontsize=7); ax.set_ylabel('Area covered (%)', fontsize=7)
    ax.set_ylim(0, 102); ax.tick_params(labelsize=6); ax.grid(lw=0.3, color='#e5e5e5')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc='lower right')
    ax.set_title('Coverage against time', fontsize=8, loc='left')
    fig.tight_layout()
    out = os.path.join(HW5, 'results', 'coverage_compare.png')
    fig.savefig(out)
    print(f'plot: {out}')


if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        compare(sys.argv[2], sys.argv[3])
    else:
        mode = sys.argv[1]
        one(mode, sys.argv[2] if len(sys.argv) > 2 else latest(mode))
