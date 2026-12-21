"""Deterministic matplotlib figures for the V&V results bundle.

Every figure is drawn ONLY from series recorded by the instrumented gates in
the pytest suite (``GateRecorder.gate(..., data=...)``) — nothing is evaluated
here, and the analytical reference curves a plot needs between recorded eval
points are presentation data recorded by the tests themselves. Matplotlib is
imported lazily so a plain-env export without the `docs` group still produces
the data half of the bundle (the plugin records figures.generated=false).

Determinism: Agg backend, fixed sizes/dpi, PNG ``Software`` metadata stripped;
byte-stable output for byte-stable recorded values.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

_BG_BAND = (0.247, 0.318, 0.71, 0.15)  # GP 95% band fill (matches docs figures)
_FIT = "#3f51b5"
_REF = "k"


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(fig)


def _curve_band(ax, data: dict[str, Any], ref_label: str, fit_label: str):
    x = np.asarray(data["x"], dtype=float)
    ref = np.asarray(data["reference"], dtype=float)
    pred = np.asarray(data["predicted"], dtype=float)
    ax.plot(x, ref, "o", ms=4, color=_REF, label=ref_label, zorder=3)
    if "std" in data:
        std = np.asarray(data["std"], dtype=float)
        ax.fill_between(x, pred - 1.96 * std, pred + 1.96 * std, color=_FIT, alpha=0.2)
    ax.plot(x, pred, "s-", ms=4, color=_FIT, label=fit_label, zorder=2)
    if "curve_x" in data:
        cx = np.asarray(data["curve_x"], dtype=float)
        cy = np.asarray(data["curve_y"], dtype=float)
        ax.plot(cx, cy, "--", color=_REF, lw=1, label="analytical f", zorder=1)
    ax.legend(loc="best", fontsize=8)


def _fig_curve(case: str, data: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    _curve_band(ax, data, "reference", "GP prediction")
    ax.set_title(f"{case}: {data.get('title', '')}")
    ax.set_xlabel(data.get("xlabel", "x"))
    ax.set_ylabel("response")
    _save(fig, path)


def _fig_points_with_errorbars(case, data, path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = np.asarray(data["x"], dtype=float)
    ref = np.asarray(data["reference"], dtype=float)
    pred = np.asarray(data["predicted"], dtype=float)
    std = np.asarray(data["std"], dtype=float)
    ax.errorbar(
        x,
        pred,
        yerr=1.96 * std,
        fmt="s",
        ms=5,
        capsize=3,
        color=_FIT,
        label="GP prediction ±95%",
    )
    ax.plot(x, ref, "o", ms=5, color=_REF, label="reference")
    ax.set_title(f"{case}: {data.get('title', '')}")
    ax.set_xlabel(data.get("xlabel", "x"))
    ax.set_ylabel("response")
    ax.legend(fontsize=8)
    _save(fig, path)


def _fig_rmse_vs_n(case, data, path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    n = np.asarray(data["n"], dtype=float)
    rmse = np.asarray(data["rmse"], dtype=float)
    ax.plot(n, rmse, "o-", color=_FIT)
    ax.set_yscale("log")
    ax.set_xlabel("training size N")
    ax.set_ylabel("RMSE")
    ax.set_title(f"{case}: {data.get('title', '')}")
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, path)


def _fig_std_vs_x(case, data, path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    x = np.asarray(data["x"], dtype=float)
    std = np.asarray(data["std"], dtype=float)
    lo, hi = data["train_domain"]
    ax.axvspan(lo, hi, color=(0.6, 0.6, 0.6, 0.2), label="training domain")
    ax.plot(x, std, "o-", color=_FIT)
    ax.set_yscale("log")
    ax.set_xlabel("x")
    ax.set_ylabel("predicted std")
    ax.set_title(f"{case}: {data.get('title', '')}")
    ax.legend(fontsize=8)
    _save(fig, path)


def _fig_sweeps(case, data, path) -> None:
    """One panel per swept axis (C1/C2/C3)."""
    import matplotlib.pyplot as plt

    sweeps = data["sweeps"]
    fig, axes = plt.subplots(
        1, len(sweeps), figsize=(5.6 * len(sweeps), 3.8), squeeze=False
    )
    for ax, sweep in zip(axes[0], sweeps):
        xs = np.asarray(sweep["x"], dtype=float)
        pred = np.asarray(sweep["predicted"], dtype=float)
        ax.plot(xs, pred, "s-", ms=4, color=_FIT, label="GP sweep")
        if "curve_x" in sweep:
            ax.plot(
                np.asarray(sweep["curve_x"], dtype=float),
                np.asarray(sweep["curve_y"], dtype=float),
                "--",
                color=_REF,
                lw=1,
                label="analytical f",
            )
        else:
            ax.plot(
                xs,
                np.asarray(sweep["reference"], dtype=float),
                "o",
                ms=4,
                color=_REF,
                label="reference",
            )
        if "slope_ref" in sweep and "slope_obs" in sweep:
            ax.set_title(
                f"{sweep['axis']}: slope {sweep['slope_obs']:.3f} "
                f"(ref {sweep['slope_ref']:g})",
                fontsize=9,
            )
        else:
            ax.set_title(f"{sweep['axis']} sweep vs analytical f", fontsize=9)
        ax.set_xlabel(sweep["axis"])
        ax.legend(fontsize=8)
    fig.suptitle(f"{case}: {data.get('title', '')}", fontsize=10)
    _save(fig, path)


def _fig_grid_heat(case, data, path) -> None:
    import matplotlib.pyplot as plt

    z = np.asarray(data["z"], dtype=float)
    expected = np.asarray(data["expected"], dtype=float)
    x = np.asarray(data["x"], dtype=float)
    y = np.asarray(data["y"], dtype=float)
    # evaluate_sumo_on_grid returns x/y flat in the response grid's ravel order;
    # fold both halves into z's layout so the panels stay comparable.
    if expected.shape != z.shape:
        expected = expected.ravel().reshape(z.shape)
    extent = (x.min(), x.max(), y.min(), y.max())
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, values, ttl in (
        (axes[0], z, "GP prediction"),
        (axes[1], expected, "analytical f"),
    ):
        img = ax.imshow(values, origin="lower", extent=extent, aspect="auto")
        fig.colorbar(img, ax=ax)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle(f"{case}: {data.get('title', '')}", fontsize=10)
    _save(fig, path)


def _fig_coverage(case, data, path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    obs = np.asarray(data["observed_samples"], dtype=float)
    pred = np.asarray(data["predicted"], dtype=float)
    std = np.asarray(data["std"], dtype=float)
    lo, hi = pred.min(), pred.max()
    ax.plot([lo, hi], [lo, hi], "--", color=_REF, lw=1, label="y = x")
    xs = np.linspace(lo, hi, 100)
    ax.fill_between(
        xs,
        xs - 1.96 * np.median(std),
        xs + 1.96 * np.median(std),
        color=_FIT,
        alpha=0.18,
        label="±1.96·std (median)",
    )
    ax.plot(pred, obs, "o", ms=3, color=_FIT, alpha=0.6, label="held-out points")
    ax.set_xlabel("predicted")
    ax.set_ylabel("observed")
    ax.set_title(
        f"{case}: coverage {data.get('coverage', float('nan')):.2f} (target ≥ 0.70)",
        fontsize=9,
    )
    ax.legend(fontsize=8)
    _save(fig, path)


def _fig_bars(case, data, path) -> None:
    """Generic labelled bars with an optional threshold line (E4, SOB-B26NC)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    labels = list(data["labels"])
    values = np.asarray(data["values"], dtype=float)
    ax.bar(range(len(labels)), values, color=_FIT, width=0.55)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    if "threshold" in data:
        ax.axhline(
            float(data["threshold"]),
            color="r",
            ls="--",
            lw=1,
            label=f"threshold {data['threshold']:g}",
        )
        ax.legend(fontsize=8)
    ax.set_title(f"{case}: {data.get('title', '')}", fontsize=9)
    _save(fig, path)


def _fig_hist(case, data, path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    edges = np.asarray(data["hist_edges"], dtype=float)
    counts = np.asarray(data["hist_counts"], dtype=float)
    widths = np.diff(edges)
    density = counts / (counts.sum() * widths)
    ax.stairs(density, edges, color=_FIT, alpha=0.55, label="propagated samples")
    ax.plot(
        np.asarray(data["analytic_x"], dtype=float),
        np.asarray(data["analytic_pdf"], dtype=float),
        color=_REF,
        lw=1.5,
        label=data.get("analytic_label", "analytical pdf"),
    )
    ax.set_xlabel("propagated output")
    ax.set_ylabel("density")
    ax.set_title(f"{case}: {data.get('title', '')}", fontsize=9)
    ax.legend(fontsize=8)
    _save(fig, path)


def _fig_ishigami(case, data, path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    ax = axes[0]
    first = np.asarray(data["first"], dtype=float)
    total = np.asarray(data["total"], dtype=float)
    xs = np.arange(len(first))
    ax.bar(xs - 0.18, first, width=0.36, color=_FIT, label="S1 (main)")
    ax.bar(xs + 0.18, total, width=0.36, color=(0.86, 0.4, 0.3), label="S_T")
    ci = np.asarray(data["ci_half"], dtype=float)
    ax.errorbar(xs - 0.18, first, yerr=ci[:, 0], fmt="none", ecolor="k", capsize=2)
    ax.errorbar(xs + 0.18, total, yerr=ci[:, 1], fmt="none", ecolor="k", capsize=2)
    ref = np.asarray(data["first_ref"], dtype=float)
    ref_t = np.asarray(data["total_ref"], dtype=float)
    ax.plot(xs - 0.18, ref, "|", ms=12, color="g", label="S1 ref")
    ax.plot(xs + 0.18, ref_t, "|", ms=12, color="g", label="S_T ref")
    ax.set_xticks(xs, ["x1", "x2", "x3"])
    ax.set_ylabel("index")
    ax.set_title("first/total indices (bootstrap 95% CI, ref |)", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    second = np.asarray(data["second"], dtype=float)
    ref2 = np.asarray(data["second_ref"], dtype=float)
    pairs = data["pair_labels"]
    xs = np.arange(len(second))
    ax.bar(xs, second, width=0.4, color=_FIT, label="S_ij observed")
    ax.plot(xs, ref2, "|", ms=14, color="g", label="S_ij ref")
    ax.set_xticks(xs, pairs)
    ax.set_ylabel("index")
    ax.set_title("second-order indices", fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle(
        "ISH: Ishigami Sobol' gate — M1={:.3f} (ref 0.756), M2={:.3f} "
        "(ref 0.244), M1+M2+R=1".format(data["m1"], data["m2"]),
        fontsize=10,
    )
    _save(fig, path)


def _fig_estimator_tier(case, data, path) -> None:
    """One panel per estimator-tier benchmark: pair estimates vs truth, ±3·CI."""
    import matplotlib.pyplot as plt

    panels = data["panels"]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.6 * len(panels), 3.7), squeeze=False
    )
    for ax, panel in zip(axes[0], panels):
        obs = np.asarray(panel["observed"], dtype=float)
        ci = np.asarray(panel["ci_half"], dtype=float)
        xs = np.arange(len(obs))
        ax.errorbar(
            xs,
            obs,
            yerr=3 * ci,
            fmt="o",
            ms=4,
            capsize=2,
            color=_FIT,
            label="observed ±3·CI",
        )
        if panel.get("reference") is not None:
            ax.plot(
                xs,
                np.asarray(panel["reference"], dtype=float),
                "|",
                ms=12,
                color="g",
                label="analytical",
            )
        ax.axhline(0.0, color="gray", lw=0.8)
        ax.set_xticks(xs, list(panel["labels"]))
        ax.tick_params(axis="x", labelsize=6)
        ax.set_title(panel["title"], fontsize=9)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("second-order index")
    fig.suptitle("SOB: Sobol' estimator tier (V48tr benchmarks)", fontsize=10)
    _save(fig, path)


_BUILDERS: dict[str, tuple[str, Callable[[str, dict, Path], None]]] = {
    "B1": ("B1_interpolation.png", _fig_curve),
    "B2": ("B2_linear_fit.png", _fig_curve),
    "B3": ("B3_quadratic_fit.png", _fig_curve),
    "B4": ("B4_sinusoidal_fit.png", _fig_curve),
    "B5": ("B5_logarithmic_fit.png", _fig_curve),
    "B6": ("B6_rosenbrock_points.png", _fig_points_with_errorbars),
    "B7": ("B7_rmse_convergence.png", _fig_rmse_vs_n),
    "B8": ("B8_variance_locality.png", _fig_std_vs_x),
    "C1": ("C1_sweep_slopes.png", _fig_sweeps),
    "C2": ("C2_sweep_sinusoid.png", _fig_sweeps),
    "C3": ("C3_sweep_cut_values.png", _fig_sweeps),
    "D1": ("D1_grid_linear.png", _fig_grid_heat),
    "D2": ("D2_grid_quadratic.png", _fig_grid_heat),
    "D5": ("D5_grid_orientation.png", _fig_grid_heat),
    "E2": ("E2_cv_rmse_convergence.png", _fig_rmse_vs_n),
    "E3": ("E3_prediction_coverage.png", _fig_coverage),
    "E4": ("E4_cv_pathway_agreement.png", _fig_bars),
    "F1": ("F1_uq_normal.png", _fig_hist),
    "F2": ("F2_uq_uniform.png", _fig_hist),
    "F3": ("F3_uq_chi_square.png", _fig_hist),
    "F5": ("F5_uq_multi_input.png", _fig_hist),
    "F6": ("F6_undersampled_uncertainty.png", _fig_points_with_errorbars),
    "F7": ("F7_uq_mixed.png", _fig_hist),
    "ISH": ("ISH_ishigami_sobol.png", _fig_ishigami),
    "SOB": ("SOB_estimator_tier.png", _fig_estimator_tier),
}


def render_figures(collector, figures_dir: Path) -> list[dict[str, Any]]:
    """Render every registered case's figure from recorded series.

    A case's plot data is attributed to its first recorded gate case; the
    composite ``SOB`` figure merges data across the ``SOB-*`` estimator cases.
    A failing builder degrades to one manifest entry with ``generated: false``
    — figures must never break a gating run.
    """
    import matplotlib

    matplotlib.use("Agg")

    figures_dir.mkdir(parents=True, exist_ok=True)

    case_data: dict[str, dict[str, Any]] = {}
    for nodeid, data in collector.data.items():
        cases = [g["case"] for g in collector.gates.get(nodeid, [])]
        if not data or not cases:
            continue
        case_data.setdefault(cases[0], {}).update(data)

    items: list[dict[str, Any]] = []
    for case, (filename, builder) in sorted(_BUILDERS.items()):
        if case == "SOB":
            data: dict[str, Any] = {"panels": []}
            for sub_case, sub in sorted(case_data.items()):
                if sub_case.startswith("SOB-") and "observed" in sub:
                    data["panels"].append(
                        {
                            "title": sub.get("title", sub_case),
                            "observed": sub["observed"],
                            "ci_half": sub["ci_half"],
                            "reference": sub.get("reference"),
                            "labels": sub["labels"],
                        }
                    )
            if len(data["panels"]) < 2:
                continue
        else:
            data = case_data.get(case, {})
            if not data:
                continue
        path = figures_dir / filename
        try:
            builder(case, data, path)
            items.append(
                {
                    "file": f"figures/{filename}",
                    "case": case,
                    "generated": True,
                }
            )
        except Exception as exc:  # noqa: BLE001 - a failing figure degrades to a manifest entry, never a failed run
            items.append(
                {
                    "file": f"figures/{filename}",
                    "case": case,
                    "generated": False,
                    "error": repr(exc),
                }
            )
    return items
