#!/usr/bin/env python3
"""Animations for the lecture pages and decks, authored once here (the Chem 3240 pipeline).

Each registered function builds one animation in the course style and saves it as a GIF into the figs/ folder of
its module. Pages and decks then include the same GIF like any image. Animations that need controls (sliders,
buttons) are widgets in widgets/*.mjs instead; a GIF is for motion that only has to be watched.

Run from the repo root:
    python scripts/make_animations.py            # bake everything
    python scripts/make_animations.py gas_box    # a subset

Keep GIFs to 60-100 frames at fps 15-20, and size text for the slide: 13 pt in a 4-5 in figure.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

TEAL, CARDINAL, GRAY, PURPLE, ORANGE = "#107895", "#C8102E", "#6c757d", "#6a3d9a", "#e07b00"
GIF_DPI = 150
REGISTRY = {}


def register(fn):
    REGISTRY[fn.__name__] = fn
    return fn


# ============================================================ module 1: probability and statistics

@register
def gas_box():
    """Lecture 1.1: an ideal gas released from the left half fills the box. Atoms are colored by the half they are
    in, and the count on the left is shown. Free flight with elastic walls (no collisions), enough to show the
    spreading and the fluctuations around the even split."""
    rng = np.random.default_rng(3)
    N, frames, dt = 120, 90, 0.012
    x = np.column_stack([rng.uniform(0.02, 0.48, N), rng.uniform(0.02, 0.98, N)])
    v = rng.normal(0, 1, (N, 2))

    fig = plt.figure(figsize=(4.4, 4.9))
    ax = fig.add_axes([0.04, 0.03, 0.92, 0.82])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for side in ax.spines.values():
        side.set_visible(True); side.set_color(GRAY); side.set_linewidth(1.6)
    ax.axvline(0.5, color=GRAY, lw=1.3, ls=(0, (5, 4)))
    dots = ax.scatter(x[:, 0], x[:, 1], s=34, lw=0)
    label = fig.text(0.5, 0.92, "", ha="center", va="center", fontsize=15)

    def update(k):
        nonlocal x
        if k:
            x = x + v * dt
            for d in range(2):                              # elastic walls
                low, high = x[:, d] < 0, x[:, d] > 1
                x[low, d] *= -1; x[high, d] = 2 - x[high, d]
                v[low | high, d] *= -1
        left = x[:, 0] < 0.5
        dots.set_offsets(x)
        dots.set_color(np.where(left, TEAL, ORANGE))
        label.set_text(f"left: {left.sum():3d}     right: {N - left.sum():3d}")
        label.set_color("k")

    ani = FuncAnimation(fig, update, frames=frames, interval=50)
    ani.save("1_stats/figs/gas_box.gif", writer=PillowWriter(fps=18), dpi=GIF_DPI)
    print("wrote 1_stats/figs/gas_box.gif")
    plt.close(fig)


@register
def walk_cloud():
    """Lecture 1.3: 400 random walkers released from one point in two dimensions. Every walker takes independent
    steps; one path is traced (orange). The dashed circle (red) is the predicted root mean square distance,
    sqrt(2 n) step lengths after n steps: the cloud grows as the square root of the number of steps."""
    rng = np.random.default_rng(5)
    M, frames, per = 400, 90, 4                           # walkers, frames, steps per frame
    steps = rng.normal(0, 1, (frames * per, M, 2))        # each coordinate of a step has variance 1
    pos = np.concatenate([np.zeros((1, M, 2)), np.cumsum(steps, axis=0)])[::per]
    lim = 2.4 * np.sqrt(2 * frames * per)

    fig = plt.figure(figsize=(4.4, 4.9))
    ax = fig.add_axes([0.04, 0.03, 0.92, 0.82])
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for side in ax.spines.values():
        side.set_visible(True); side.set_color(GRAY); side.set_linewidth(1.6)
    dots = ax.scatter(pos[0, :, 0], pos[0, :, 1], s=14, lw=0, color=TEAL, alpha=0.7)
    path, = ax.plot([], [], color=ORANGE, lw=1.6)
    theta = np.linspace(0, 2 * np.pi, 200)
    circle, = ax.plot([], [], color=CARDINAL, lw=2, ls=(0, (5, 4)))
    label = fig.text(0.5, 0.92, "", ha="center", va="center", fontsize=15)

    def update(k):
        n = k * per
        dots.set_offsets(pos[k])
        path.set_data(pos[:k + 1, 0, 0], pos[:k + 1, 0, 1])
        r = np.sqrt(2 * n)
        circle.set_data(r * np.cos(theta), r * np.sin(theta))
        label.set_text(f"steps: {n:3d}     rms distance: {np.sqrt((pos[k] ** 2).sum(axis=1).mean()):4.1f}")

    ani = FuncAnimation(fig, update, frames=frames + 1, interval=50)
    ani.save("1_stats/figs/walk_cloud.gif", writer=PillowWriter(fps=18), dpi=GIF_DPI)
    print("wrote 1_stats/figs/walk_cloud.gif")
    plt.close(fig)


if __name__ == "__main__":
    for name in sys.argv[1:] or REGISTRY:
        REGISTRY[name]()
