from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class SimulationConfig:
    nx: int
    nv: int
    x_min: float
    x_max: float
    v_min: float
    v_max: float
    dt: float
    t_max: float
    eps0_base: float
    rank: int | None = None
    history_save_interval: int | None = None
    field_solver: str = "upwind"
    label: str | None = None

    @property
    def num_steps(self) -> int:
        return int(round(self.t_max / self.dt))

    def history_interval(self) -> int:
        if self.history_save_interval is not None:
            return max(1, int(self.history_save_interval))
        return max(1, self.num_steps // 20)

    def with_updates(self, **kwargs: Any) -> "SimulationConfig":
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "SimulationConfig":
        lowered = {str(k).lower(): v for k, v in mapping.items()}
        return cls(
            nx=int(lowered["nx"]),
            nv=int(lowered["nv"]),
            x_min=float(lowered["x_min"]),
            x_max=float(lowered["x_max"]),
            v_min=float(lowered["v_min"]),
            v_max=float(lowered["v_max"]),
            dt=float(lowered["dt"]),
            t_max=float(lowered["t_max"]),
            eps0_base=float(lowered["eps0_base"]),
            rank=None if lowered.get("rank") is None else int(lowered["rank"]),
            history_save_interval=(
                None if lowered.get("history_save_interval") is None else int(lowered["history_save_interval"])
            ),
            field_solver=str(lowered.get("field_solver", "upwind")),
            label=lowered.get("label"),
        )


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(data: Mapping[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(dict(data), handle, indent=2, sort_keys=True)
