from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..config import SimulationConfig, load_json
from ..numerics import l1_phase, make_maxwellian, to_numpy
from ..plotting import FULL_STYLE, LOW_RANK_STYLE, apply_publication_style, save_figure
from ..problems import INITIALIZER_REGISTRY
from ..solvers.first_order import run_full_tensor_simulation, run_low_rank_simulation


apply_publication_style()


def _find_time_index(t_hist, timestamp: float) -> int:
    return int(np.argmin(np.abs(to_numpy(t_hist) - timestamp)))


def _phase_heatmap(field, x_grid, v_grid, output_path: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(
        to_numpy(field).T,
        origin="lower",
        aspect="auto",
        extent=[float(x_grid[0]), float(x_grid[-1]), float(v_grid[0]), float(v_grid[-1])],
    )
    ax.set_xlabel("x")
    ax.set_ylabel("v")
    fig.colorbar(im, ax=ax)
    save_figure(fig, output_path)


def _plot_total_ap_error(full_res, low_res, output_path: Path):
    full_errs = []
    low_errs = []
    for f_snapshot, e_snapshot in zip(full_res["f_history"], full_res["E_history"]):
        rho = np.sum(to_numpy(f_snapshot), axis=1) * float(full_res["dv"])
        maxwell = make_maxwellian(rho, e_snapshot, full_res["v_grid"])
        full_errs.append(float(l1_phase(f_snapshot, maxwell, full_res["dx"], full_res["dv"])))
    for f_snapshot, e_snapshot in zip(low_res["f_history"], low_res["E_history"]):
        rho = np.sum(to_numpy(f_snapshot), axis=1) * float(low_res["dv"])
        maxwell = make_maxwellian(rho, e_snapshot, low_res["v_grid"])
        low_errs.append(float(l1_phase(f_snapshot, maxwell, low_res["dx"], low_res["dv"])))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(to_numpy(full_res["t_history"]), full_errs, label="Full", **FULL_STYLE)
    ax.semilogy(to_numpy(low_res["t_history"]), low_errs, label="Low-rank", **LOW_RANK_STYLE)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\mathcal{E}_{AP}(t)$")
    ax.grid(True, which="both", ls=":")
    ax.legend(frameon=False)
    save_figure(fig, output_path)


def run_experiment(config_path: str | Path, *, verbose: bool = False):
    cfg = load_json(config_path)
    base_cfg = SimulationConfig.from_mapping(cfg["base_simulation"])
    initializer = INITIALIZER_REGISTRY[cfg["initializer"]]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for regime in cfg["regimes"]:
        sim_cfg = base_cfg.with_updates(eps0_base=float(regime["eps"]), t_max=float(regime["t_max"]))
        full_res = run_full_tensor_simulation(sim_cfg, initializer, verbose=verbose)
        low_res = run_low_rank_simulation(sim_cfg, initializer, verbose=verbose)
        results[regime["tag"]] = {"full": full_res, "low_rank": low_res}

        timestamp = float(regime["snapshot_time"])
        idx_full = _find_time_index(full_res["t_history"], timestamp)
        idx_low = _find_time_index(low_res["t_history"], timestamp)
        actual_time = float(full_res["t_history"][idx_full])
        stub = f"t{actual_time:.2f}"

        rho_full = np.sum(to_numpy(full_res["f_history"][idx_full]), axis=1) * float(full_res["dv"])
        rho_low = np.sum(to_numpy(low_res["f_history"][idx_low]), axis=1) * float(low_res["dv"])
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(to_numpy(full_res["x_grid"]), rho_full, label="Full", **FULL_STYLE)
        ax.plot(to_numpy(low_res["x_grid"]), rho_low, label="Low-rank", **LOW_RANK_STYLE)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$\rho(x,t)$")
        ax.grid(True, ls=":")
        ax.legend(frameon=False)
        save_figure(fig, output_dir / f"density_{stub}.png")

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(to_numpy(full_res["x_grid"]), to_numpy(full_res["E_history"][idx_full]), label="Full", **FULL_STYLE)
        ax.plot(to_numpy(low_res["x_grid"]), to_numpy(low_res["E_history"][idx_low]), label="Low-rank", **LOW_RANK_STYLE)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$E(x,t)$")
        ax.grid(True, ls=":")
        ax.legend(frameon=False)
        save_figure(fig, output_dir / f"efield_{stub}.png")

        _phase_heatmap(full_res["f_history"][idx_full], full_res["x_grid"], full_res["v_grid"], output_dir / f"phase_full_{stub}.png")
        _phase_heatmap(low_res["f_history"][idx_low], low_res["x_grid"], low_res["v_grid"], output_dir / f"phase_lowrank_{stub}.png")
        _phase_heatmap(np.abs(to_numpy(low_res["f_history"][idx_low] - full_res["f_history"][idx_full])), full_res["x_grid"], full_res["v_grid"], output_dir / f"phase_absdiff_{stub}.png")

        _plot_total_ap_error(full_res, low_res, output_dir / f"l1_total_error_vs_time_{regime['tag']}.png")

    return {"results": results, "output_dir": str(output_dir)}
