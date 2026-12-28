"""Draw the three sampling plans compared on the sampling explanation page.

Writes ``sampling_plans.svg`` next to this file: thirty-six samples in two
variables from random sampling, a 6x6 full factorial grid, and itis-sumo's
Latin-hypercube sampler, each with its projections onto both axes. The seed is
fixed, so the figure reproduces exactly.

    uv run python docs/assets/examples/sampling_plans.py
"""

from pathlib import Path

import numpy as np

from itis_sumo.api import DomainSpec, generate_lhs_samples

N_SAMPLES = 36
LEVELS = 6
SEED = 7

PANEL = 200.0
TOP = 40.0
LEFTS = (60.0, 320.0, 580.0)
WIDTH = 810.0
HEIGHT = 276.0

STYLE = """
  <style>
    .bg { fill: #ffffff; }
    .frame { fill: #ffffff; stroke: #8a8f98; stroke-width: 1; }
    .pt { fill: #1f3b57; }
    .rug { stroke: #1f3b57; stroke-width: 1.4; }
    .title { font: 15px sans-serif; fill: #3c4043; }
    .axis { font: 12px sans-serif; fill: #6b7076; }
  </style>
"""


def _plans() -> dict[str, np.ndarray]:
    """One (n_samples, 2) array of unit-square coordinates per plan."""
    rng = np.random.default_rng(SEED)
    random = rng.random((N_SAMPLES, 2))

    levels = (np.arange(LEVELS) + 0.5) / LEVELS
    grid = np.stack(np.meshgrid(levels, levels, indexing="ij"), axis=-1).reshape(-1, 2)

    hypercube = generate_lhs_samples(
        {"a": DomainSpec(minimum=0.0, maximum=1.0), "b": DomainSpec(minimum=0.0, maximum=1.0)},
        N_SAMPLES,
        seed=SEED,
    ).to_numpy()

    return {"Random": random, "Full factorial": grid, "Latin hypercube": hypercube}


def _panel(title: str, points: np.ndarray, left: float) -> list[str]:
    """SVG fragment: the framed scatter plus its two axis projections."""
    bottom = TOP + PANEL
    mid_x = left + PANEL / 2
    mid_y = TOP + PANEL / 2
    label_y = left - 22.0
    parts = [
        (
            f'<text class="title" x="{mid_x:.2f}" y="{TOP - 14:.2f}" text-anchor="middle">'
            f"{title}</text>"
        ),
        (
            f'<rect class="frame" x="{left:.2f}" y="{TOP:.2f}" width="{PANEL:.2f}" '
            f'height="{PANEL:.2f}"/>'
        ),
    ]
    for x, y in points:
        parts.append(
            f'<circle class="pt" cx="{left + x * PANEL:.2f}" '
            f'cy="{TOP + (1.0 - y) * PANEL:.2f}" r="3.4"/>'
        )
    for _, y in points:
        row = TOP + (1.0 - y) * PANEL
        parts.append(
            f'<line class="rug" x1="{left - 11.0:.2f}" y1="{row:.2f}" '
            f'x2="{left - 3.0:.2f}" y2="{row:.2f}"/>'
        )
    for x, _ in points:
        column = left + x * PANEL
        parts.append(
            f'<line class="rug" x1="{column:.2f}" y1="{bottom + 3.0:.2f}" '
            f'x2="{column:.2f}" y2="{bottom + 11.0:.2f}"/>'
        )
    parts.append(
        f'<text class="axis" x="{mid_x:.2f}" y="{bottom + 26.0:.2f}" text-anchor="middle">'
        "variable a</text>"
    )
    parts.append(
        f'<text class="axis" x="{label_y:.2f}" y="{mid_y:.2f}" text-anchor="middle" '
        f'transform="rotate(-90 {label_y:.2f} {mid_y:.2f})">variable b</text>'
    )
    return parts


def main() -> None:
    parts: list[str] = []
    for (title, points), left in zip(_plans().items(), LEFTS, strict=True):
        parts += _panel(title, points, left)
    svg = "\n".join(
        [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.0f}" '
                f'height="{HEIGHT:.0f}" viewBox="0 0 {WIDTH:.0f} {HEIGHT:.0f}">'
            ),
            STYLE,
            f'  <rect class="bg" width="{WIDTH:.0f}" height="{HEIGHT:.0f}"/>',
            *[f"  {part}" for part in parts],
            "</svg>",
        ]
    )
    target = Path(__file__).with_name("sampling_plans.svg")
    target.write_text(f"{svg}\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
