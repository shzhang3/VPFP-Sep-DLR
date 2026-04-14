from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from ..config import SimulationConfig, load_json
from ..numerics import l1_phase, make_maxwellian, to_numpy
from ..plotting import REFERENCE_STYLE, apply_publication_style, save_figure
from ..problems import INITIALIZER_REGISTRY
from ..solvers.second_order import run_low_rank_simulation


apply_publication_style()


def _slope(xs, ys) -> float:
    x_log = np.log10(np.asarray(xs))
    y_log = np.log10(np.asarray(ys))
    coeff, _ = np.polyfit(x_log, y_log, 1)
    return float(coeff)


def _run_dt_series(base_config: SimulationConfig, case: dict, dt_factors: Iterable[float], initializer_name: str, *, s_step_variant: str = "implicit_two_stage", final_field_source: str = "recompute_from_state", verbose: bool = False):
    initializer = INITIALIZER_REGISTRY[initializer_name]
    finals = []
    dt_values = []
    dx = dv = None
    for factor in dt_factors:
        cfg = base_config.with_updates(
            dt=base_config.dt * float(factor),
            eps0_base=float(case["eps"]),
            rank=int(case["rank"]),
        )
        result = run_low_rank_simulation(cfg, initializer, s_step_variant=s_step_variant, final_field_source=final_field_source, verbose=verbose)
        finals.append(result["f_final"])
        dt_values.append(cfg.dt)
        dx, dv = result["dx"], result["dv"]
    errors = [float(l1_phase(finals[i], finals[i + 1], dx, dv)) for i in range(len(finals) - 1)]
    return np.asarray(dt_values[:-1]), np.asarray(errors)


def run_convergence(config_path: str | Path, *, verbose: bool = False):
    cfg = load_json(config_path)
    base = SimulationConfig.from_mapping(cfg["base_simulation"])
    initializer_name = cfg["initializer"]
    dt_factors = cfg["dt_factors"]
    cases = cfg["cases"]
    output = Path(cfg["output"])
    s_step_variant = cfg.get("s_step_variant", "implicit_two_stage")
    final_field_source = cfg.get("final_field_source", "recompute_from_state")

    dt_a, err_a = _run_dt_series(base, cases[0], dt_factors, initializer_name, s_step_variant=s_step_variant, final_field_source=final_field_source, verbose=verbose)
    dt_b, err_b = _run_dt_series(base, cases[1], dt_factors, initializer_name, s_step_variant=s_step_variant, final_field_source=final_field_source, verbose=verbose)
    if not np.allclose(dt_a, dt_b):
        raise ValueError("Time-step sequences do not match between second-order cases")
    dt_values = dt_a
    reference = (err_a[0] / (dt_values[0] ** 2) * 10.0) * (dt_values**2)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(dt_values, err_a, "o-", label=rf"$\varepsilon={cases[0]['eps']:g}$")
    ax.loglog(dt_values, err_b, "s-", label=rf"$\varepsilon=10^{{-6}}$")
    ax.loglog(dt_values, reference, label=r"Reference $O(\Delta t^2)$", **REFERENCE_STYLE)
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(r"$\mathcal{E}_{\Delta t}(T)$")
    ax.grid(True, which="both", ls=":")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output)

    return {
        "dt": dt_values,
        "errors": {float(cases[0]["eps"]): err_a, float(cases[1]["eps"]): err_b},
        "slopes": {float(cases[0]["eps"]): _slope(dt_values, err_a), float(cases[1]["eps"]): _slope(dt_values, err_b)},
        "output": str(output),
    }


def run_ap(config_path: str | Path, *, verbose: bool = False):
    cfg = load_json(config_path)
    base = SimulationConfig.from_mapping(cfg["base_simulation"])
    eps_values = [float(eps) for eps in cfg["eps_values"]]
    initializer_name = cfg["initializer"]
    initializer = INITIALIZER_REGISTRY[initializer_name]
    output = Path(cfg["output"])
    s_step_variant = cfg.get("s_step_variant", "implicit_two_stage")
    final_field_source = cfg.get("final_field_source", "recompute_from_state")

    fig, ax = plt.subplots(figsize=(8, 6))
    series = {}
    for eps in eps_values:
        run_cfg = base.with_updates(eps0_base=eps)
        result = run_low_rank_simulation(run_cfg, initializer, s_step_variant=s_step_variant, final_field_source=final_field_source, verbose=verbose)
        errs = []
        for f_snapshot, e_snapshot in zip(result["f_history"], result["E_history"]):
            rho = np.asarray(np.sum(np.asarray(f_snapshot), axis=1) * float(result["dv"]))
            maxwell = make_maxwellian(rho, e_snapshot, result["v_grid"])
            errs.append(float(l1_phase(f_snapshot, maxwell, result["dx"], result["dv"])))
        series[eps] = np.asarray(errs)
        exp = int(f"{eps:.0e}".split("e")[-1])
        ax.semilogy(to_numpy(result["t_history"]), errs, marker="o", linestyle="-", label=rf"$\varepsilon=10^{{{exp}}}$")

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\mathcal{E}_{AP}(t)$")
    ax.grid(True, which="both", ls=":")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output)
    return {"series": series, "output": str(output)}


def run_all(config_dir: str | Path | None = None, *, verbose: bool = False):
    base_dir = Path(config_dir) if config_dir is not None else Path("configs/paper")
    conv = run_convergence(base_dir / "second_order_convergence.json", verbose=verbose)
    ap = run_ap(base_dir / "second_order_ap.json", verbose=verbose)
    return {"convergence": conv, "ap": ap}
