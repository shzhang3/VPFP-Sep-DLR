from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

FULL_STYLE = dict(color="C0", linestyle="-", linewidth=2)
LOW_RANK_STYLE = dict(
    color="C1",
    linestyle="none",
    marker="o",
    markersize=4,
    markerfacecolor="none",
    markeredgewidth=1.2,
)
REFERENCE_STYLE = dict(color="k", linestyle=":", linewidth=1.5)


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
        }
    )


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_figure(fig, path: str | Path, *, dpi: int = 180) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
