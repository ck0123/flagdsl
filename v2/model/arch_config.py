"""Arch config loader. Single source of truth for units, paths, flag topology."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_CONFIG_PATH = Path(__file__).parent.parent / "arch_config.json"
_cache: dict = {}


@dataclass
class UnitDef:
    name: str
    role: str           # "load"/"compute"/"store"
    scope: str          # "C"/"V"
    paths: list         # ["GM->L1", "GM->UB"]


@dataclass(frozen=True)
class ActorSpec:
    actor_name: str     # unique simulator actor name, e.g. "VEC0.MTE2"
    unit_name: str      # pipe/unit name inside the core, e.g. "MTE2"
    scope: str          # "C"/"V"
    core_type: str      # "CUBE"/"VEC"
    core_idx: int       # CubeCore is 0; VectorCore is 0..vector_cores_per_aicore-1


@dataclass
class ArchConfig:
    key: str
    name: str
    cube_cores_per_aicore: int
    vector_cores_per_aicore: int
    units: list          # list[UnitDef]
    cube_core_units: list
    vec_core_units: list
    pipe_to_unit: dict
    c_to_v_pipes: list
    v_to_c_pipes: list
    intra_flag_pairs: list   # list of [set_unit, wait_unit]
    placeholders: dict

    def unit(self, name: str) -> UnitDef:
        for u in self.units:
            if u.name == name:
                return u
        raise KeyError(f"unit '{name}' not in arch {self.key}")

    def resolve_unit(self, from_buf: str, to_buf: str) -> str:
        """Which unit handles from_buf -> to_buf? Returns unit name or raises."""
        key = f"{from_buf}->{to_buf}"
        for u in self.units:
            if key in u.paths:
                return u.name
        raise KeyError(f"no unit handles {key} in arch {self.key}")

    def is_intra_pair(self, set_unit: str, wait_unit: str) -> bool:
        return [set_unit, wait_unit] in self.intra_flag_pairs

    def resolve_pipe_unit(self, pipe: str) -> str:
        """Map tilelang pipe names (lowercase) to canonical unit names."""
        return self.pipe_to_unit.get(pipe.lower(), pipe.upper())

    def actor_specs(self) -> list[ActorSpec]:
        """Concrete actors for each AICore: 1 CubeCore + N VectorCore."""
        specs: list[ActorSpec] = []
        for unit_name in self.cube_core_units:
            specs.append(ActorSpec(
                actor_name=f"CUBE.{unit_name}",
                unit_name=unit_name,
                scope="C",
                core_type="CUBE",
                core_idx=0,
            ))
        for vec_idx in range(self.vector_cores_per_aicore):
            for unit_name in self.vec_core_units:
                specs.append(ActorSpec(
                    actor_name=f"VEC{vec_idx}.{unit_name}",
                    unit_name=unit_name,
                    scope="V",
                    core_type="VEC",
                    core_idx=vec_idx,
                ))
        return specs


def _load_raw() -> dict:
    if not _cache:
        _cache.update(json.loads(_CONFIG_PATH.read_text()))
    return _cache


def load_arch(arch_key: Optional[str] = None) -> ArchConfig:
    raw = _load_raw()
    key: str = arch_key if arch_key is not None else str(raw["default_arch"])
    if key not in raw["arches"]:
        raise ValueError(f"unknown arch '{key}', valid: {list(raw['arches'])}")
    arch_key = key
    a = raw["arches"][arch_key]
    a = raw["arches"][arch_key]
    units = [UnitDef(**u) for u in a["units"]]
    cube_core_units = a.get("cube_core_units")
    if cube_core_units is None:
        cube_core_units = [u.name for u in units if u.scope == "C"]
    vec_core_units = a.get("vec_core_units")
    if vec_core_units is None:
        vec_core_units = [u.name for u in units if u.scope == "V"]
    core_config = a["core_config"]
    return ArchConfig(
        key=arch_key,
        name=a["name"],
        cube_cores_per_aicore=core_config["cube_cores_per_aicore"],
        vector_cores_per_aicore=core_config["vector_cores_per_aicore"],
        units=units,
        cube_core_units=cube_core_units,
        vec_core_units=vec_core_units,
        pipe_to_unit=a.get("pipe_to_unit", {
            "mte2": "MTE2", "mte1": "MTE1", "m": "CUBE",
            "v": "VEC", "mte3": "MTE3", "fix": "FixPipe",
            "s": "Scalar",
        }),
        c_to_v_pipes=a.get("c_to_v_pipes", []),
        v_to_c_pipes=a.get("v_to_c_pipes", []),
        intra_flag_pairs=a.get("intra_flag_pairs", []),
        placeholders=raw.get("placeholders", {}),
    )


def list_arches() -> list:
    return list(_load_raw()["arches"].keys())
