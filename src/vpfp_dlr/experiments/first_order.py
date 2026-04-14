from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from ..config import SimulationConfig, load_json
from ..numerics import l1_phase, make_maxwellian, to_numpy
from ..plotting import REFERENCE_STYLE, apply_publication_style, save_figure
from ..problems import INITIALIZER_REGISTRY
from ..solvers.first_order import run_low_rank_simulation


apply_publication_style()


def _slope(xs, ys) -> float:
    x_log = np.log10(np.asarray(xs))
    y_log = np.log10(np.asarray(ys))
    coeff, _ = np.polyfit(x_log, y_log, 1)
    return float(coeff)


def _run_dt_series(base_config: SimulationConfig, eps_value: float, dt_factors: Iterable[float], initializer_name: str, *, verbose: bool = False):
    initializer = INITIALIZER_REGISTRY[initializer_name]
    finals = []
    dt_values = []
    dx = dv = None
    for factor in dt_factors:
        cfg = base_config.with_updates(dt=base_config.dt * float(factor), eps0_base=float(eps_value))
        result = run_low_rank_simulation(cfg, initializer, verbose=verbose)
        finals.append(result["f_final"])
        dt_values.append(cfg.dt)
        dx, dv = result["dx"], result["dv"]
    errors = [float(l1_phase(finals[i], finals[i + 1], dx, dv)) for i in range(len(finals) - 1)]
    return np.asarray(dt_values[:-1]), np.asarray(errors)


def run_convergence(config_path: str | Path, *, verbose: bool = False):
    cfg = load_json(config_path)
    base = SimulationConfig.from_mapping(cfg["base_simulation"])
    dt_factors = cfg["dt_factors"]
    eps_values = cfg["eps_values"]
    initializer_name = cfg["initializer"]
    output = Path(cfg["output"])

    dt_1, err_1 = _run_dt_series(base, float(eps_values[0]), dt_factors, initializer_name, verbose=verbose)
    dt_2, err_2 = _run_dt_series(base, float(eps_values[1]), dt_factors, initializer_name, verbose=verbose)

    if not np.allclose(dt_1, dt_2):
        raise ValueError("Time-step sequences do not match between epsilon cases")
    dt_values = dt_1
    reference = (err_1[0] / dt_values[0] / 2.0) * dt_values

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(dt_values, err_1, "o-", label=rf"$\varepsilon={eps_values[0]:g}$")
    ax.loglog(dt_values, err_2, "s-", label=rf"$\varepsilon=10^{{-6}}$")
    ax.loglog(dt_values, reference, label=r"Reference $O(\Delta t)$", **REFERENCE_STYLE)
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(r"$\mathcal{E}_{\Delta t}(T)$")
    ax.grid(True, which="both", ls=":")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output)

    return {
        "dt": dt_values,
        "errors": {float(eps_values[0]): err_1, float(eps_values[1]): err_2},
        "slopes": {float(eps_values[0]): _slope(dt_values, err_1), float(eps_values[1]): _slope(dt_values, err_2)},
        "output": str(output),
    }


def run_ap(config_path: str | Path, *, verbose: bool = False):
    cfg = load_json(config_path)
    base = SimulationConfig.from_mapping(cfg["base_simulation"])
    eps_values = [float(eps) for eps in cfg["eps_values"]]
    initializer_name = cfg["initializer"]
    initializer = INITIALIZER_REGISTRY[initializer_name]
    output = Path(cfg["output"])

    fig, ax = plt.subplots(figsize=(8, 6))
    series = {}
    for eps in eps_values:
        run_cfg = base.with_updates(eps0_base=eps)
        result = run_low_rank_simulation(run_cfg, initializer, verbose=verbose)
        f_hist = result["f_history"]
        e_hist = result["E_history"]
        t_hist = result["t_history"]
        v_grid = result["v_grid"]
        dx, dv = result["dx"], result["dv"]

        errs = []
        for f_snapshot, e_snapshot in zip(f_hist, e_hist):
            rho = np.asarray(np.sum(np.asarray(f_snapshot), axis=1) * float(dv))
            maxwell = make_maxwellian(rho, e_snapshot, v_grid)
            errs.append(float(l1_phase(f_snapshot, maxwell, dx, dv)))
        series[eps] = np.asarray(errs)
        exp = int(f"{eps:.0e}".split("e")[-1])
        ax.semilogy(to_numpy(t_hist), errs, marker="o", linestyle="-", label=rf"$\varepsilon=10^{{{exp}}}$")

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\mathcal{E}_{AP}(t)$")
    ax.grid(True, which="both", ls=":")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output)
    return {"series": series, "output": str(output)}


def run_all(config_dir: str | Path | None = None, *, verbose: bool = False):
    base_dir = Path(config_dir) if config_dir is not None else Path("configs/paper")
    conv = run_convergence(base_dir / "first_order_convergence.json", verbose=verbose)
    ap = run_ap(base_dir / "first_order_ap.json", verbose=verbose)
    return {"convergence": conv, "ap": ap}
