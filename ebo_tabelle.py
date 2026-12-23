"""Zugriff auf die vorgerechneten Messreihen in `ebo_tabelle.json` (Erzeuger: `tools/ebo_erzeugen.py`)."""

import functools
import json
import math
from pathlib import Path

DATEI = Path(__file__).resolve().parent / "ebo_tabelle.json"


@functools.lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def unendlich(x):
    """In der Datei steht für „instabil“ None."""
    return math.inf if x is None else x


def schluessel_e2(strecke: str, tau: float, sig0: float) -> str:
    return f"{strecke}|{float(tau)}|{float(sig0)}"


def e2(strecke: str, tau: float, sig0: float, E: int) -> dict:
    return laden()["e2"][schluessel_e2(strecke, tau, sig0)]["E"][str(int(E))]


def e2_cfg(strecke: str, tau: float, sig0: float) -> dict:
    return laden()["e2"][schluessel_e2(strecke, tau, sig0)]["cfg"]


def e3(strecke: str, sig0: float, regel: str) -> dict:
    return laden()["e3"][f"{strecke}|{float(sig0)}|{regel}"]


def e4(u_max: float, art: str) -> dict:
    return laden()["e4"][f"{float(u_max)}|{art}"]


def grenze(strecke: str) -> dict:
    return laden()["grenze"][strecke]


def lang(strecke: str) -> dict:
    return laden()["lang"][strecke]


def basis(strecke: str) -> dict:
    return laden()["basis"][strecke]
