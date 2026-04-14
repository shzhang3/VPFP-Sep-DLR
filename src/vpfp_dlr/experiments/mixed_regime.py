from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..config import SimulationConfig, load_json
from ..numerics import pointwise_ap_error, to_numpy
from ..plotting import FULL_STYLE, LOW_RANK_STYLE, apply_publication_style, save_figure
from ..problems import INITIALIZER_REGISTRY, mixed_epsilon_profile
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


def run_experiment(config_path: str | Path, *, verbose: bool = False):
    cfg = load_json(config_path)
    sim_cfg = SimulationConfig.from_mapping(cfg["simulation"])
    initializer = INITIALIZER_REGISTRY[cfg["initializer"]]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    full_res = run_full_tensor_simulation(sim_cfg, initializer, verbose=verbose)
    low_res = run_low_rank_simulation(sim_cfg, initializer, verbose=verbose)

    for timestamp in cfg["snapshot_times"]:
        idx_full = _find_time_index(full_res["t_history"], float(timestamp))
        idx_low = _find_time_index(low_res["t_history"], float(timestamp))
        actual_time_full = float(full_res["t_history"][idx_full])
        actual_time_low = float(low_res["t_history"][idx_low])
        if abs(actual_time_full - float(timestamp)) > 0.51 * sim_cfg.dt:
            raise ValueError(f"Requested mixed-regime snapshot t={timestamp:.2f} is not present in full history; nearest saved time is {actual_time_full:.2f}")
        if abs(actual_time_low - float(timestamp)) > 0.51 * sim_cfg.dt:
            raise ValueError(f"Requested mixed-regime snapshot t={timestamp:.2f} is not present in low-rank history; nearest saved time is {actual_time_low:.2f}")
        file_stub = f"t{float(timestamp):.2f}"

        rho_full = np.sum(to_numpy(full_res["f_history"][idx_full]), axis=1) * float(full_res["dv"])
        rho_low = np.sum(to_numpy(low_res["f_history"][idx_low]), axis=1) * float(low_res["dv"])
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(to_numpy(full_res["x_grid"]), rho_full, label="Full", **FULL_STYLE)
        ax.plot(to_numpy(low_res["x_grid"]), rho_low, label="Low-rank", **LOW_RANK_STYLE)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$\rho(x,t)$")
        ax.grid(True, ls=":")
        ax.legend(frameon=False)
        save_figure(fig, output_dir / f"density_{file_stub}.png")

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(to_numpy(full_res["x_grid"]), to_numpy(full_res["E_history"][idx_full]), label="Full", **FULL_STYLE)
        ax.plot(to_numpy(low_res["x_grid"]), to_numpy(low_res["E_history"][idx_low]), label="Low-rank", **LOW_RANK_STYLE)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$E(x,t)$")
        ax.grid(True, ls=":")
        ax.legend(frameon=False)
        save_figure(fig, output_dir / f"efield_{file_stub}.png")

        err_full = pointwise_ap_error(full_res["f_history"][idx_full], full_res["E_history"][idx_full], full_res["v_grid"], full_res["dv"])
        err_low = pointwise_ap_error(low_res["f_history"][idx_low], low_res["E_history"][idx_low], low_res["v_grid"], low_res["dv"])
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(to_numpy(full_res["x_grid"]), to_numpy(err_full), label="Full", **FULL_STYLE)
        ax.plot(to_numpy(low_res["x_grid"]), to_numpy(err_low), label="Low-rank", **LOW_RANK_STYLE)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$\mathcal{E}_{AP}(x,t)$")
        ax.set_yscale("log")
        ax.grid(True, which="both", ls=":")
        ax.legend(frameon=False)
        save_figure(fig, output_dir / f"l1v_error_{file_stub}.png")

    _phase_heatmap(full_res["f_final"], full_res["x_grid"], full_res["v_grid"], output_dir / "phase_full_final.png")
    _phase_heatmap(low_res["f_final"], low_res["x_grid"], low_res["v_grid"], output_dir / "phase_lowrank_final.png")
    _phase_heatmap(np.abs(to_numpy(low_res["f_final"] - full_res["f_final"])), full_res["x_grid"], full_res["v_grid"], output_dir / "phase_absdiff_final.png")

    x_grid = np.linspace(sim_cfg.x_min, sim_cfg.x_max, sim_cfg.nx)
    eps_profile = mixed_epsilon_profile(x_grid, sim_cfg.eps0_base)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_grid, to_numpy(eps_profile), label=rf"$\varepsilon_0={sim_cfg.eps0_base:.0e}$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\varepsilon(x)$")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":")
    ax.legend(frameon=False)
    save_figure(fig, output_dir / "epsilon_profile.png")

    return {"full": full_res, "low_rank": low_res, "output_dir": str(output_dir)}
