#!/usr/bin/env python3
"""Convert official chumpy-pickled MANO_RIGHT.pkl into pure-NumPy MANO_RIGHT.pkl (zero chumpy install needed!).

Works cleanly on Python 3.10–3.12 + NumPy 1.26+ without installing legacy `chumpy`.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np


def _install_chumpy_stub() -> None:
    """Register a minimal in-memory stub so pickle can deserialize legacy chumpy.Ch objects into NumPy arrays."""
    if "chumpy" in sys.modules:
        return

    class _ChStub:
        def __setstate__(self, state: Any) -> None:
            if isinstance(state, dict):
                self.__dict__.update(state)

        def to_numpy(self) -> np.ndarray:
            for attr in ("x", "r", "_x"):
                if attr in self.__dict__:
                    return np.asarray(self.__dict__[attr])
            raise ValueError(f"Cannot extract array from chumpy stub keys={list(self.__dict__.keys())}")

    mod_root = types.ModuleType("chumpy")
    mod_ch = types.ModuleType("chumpy.ch")
    mod_re = types.ModuleType("chumpy.reordering")
    mod_ch.Ch = _ChStub  # type: ignore[attr-defined]
    mod_re.Select = _ChStub  # type: ignore[attr-defined]
    mod_root.ch = mod_ch  # type: ignore[attr-defined]
    sys.modules["chumpy"] = mod_root
    sys.modules["chumpy.ch"] = mod_ch
    sys.modules["chumpy.reordering"] = mod_re


def _sanitize_obj(obj: Any) -> Any:
    if hasattr(obj, "to_numpy"):
        return obj.to_numpy()
    if type(obj).__module__.startswith("chumpy") and hasattr(obj, "r"):
        return np.asarray(obj.r)
    if hasattr(obj, "toarray") and hasattr(obj, "tocsc"):  # scipy sparse matrix (J_regressor)
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = [_sanitize_obj(v) for v in obj]
        return tuple(t) if isinstance(obj, tuple) else t
    return obj


def clean_mano_pkl(src_pkl: Path, dst_pkl: Path) -> None:
    if not src_pkl.is_file():
        raise FileNotFoundError(f"Source MANO pickle not found: {src_pkl}")
    _install_chumpy_stub()
    with src_pkl.open("rb") as f:
        raw = pickle.load(f, encoding="latin1")
    cleaned = _sanitize_obj(raw)
    required = ("v_template", "shapedirs", "posedirs", "J_regressor", "weights", "f", "kintree_table")
    missing = [k for k in required if k not in cleaned]
    if missing:
        raise ValueError(f"Invalid MANO pickle {src_pkl}: missing keys {missing}")
    dst_pkl.parent.mkdir(parents=True, exist_ok=True)
    with dst_pkl.open("wb") as f:
        pickle.dump(cleaned, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[clean-mano] Sanitized pure-NumPy MANO -> {dst_pkl} (verts={np.asarray(cleaned['v_template']).shape})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="Official MANO_RIGHT.pkl")
    ap.add_argument("--dst", type=Path, required=True, help="Output pure-NumPy MANO_RIGHT.pkl")
    args = ap.parse_args()
    clean_mano_pkl(args.src.expanduser().resolve(), args.dst.expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
