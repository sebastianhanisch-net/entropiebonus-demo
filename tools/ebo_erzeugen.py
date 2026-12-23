"""Erzeugt `ebo_tabelle.json` (die vorgerechneten Messreihen). Gut zwei Stunden mit einem Rechenkern.

    python tools/ebo_erzeugen.py                      # alle Teile
    python tools/ebo_erzeugen.py --teil e4 basis      # nur diese Teile (die übrigen bleiben stehen)
    python tools/ebo_erzeugen.py --check --teil e4    # neu rechnen und mit der gespeicherten Datei vergleichen

Teile: vergleichswert, e2, e3, e4, grenze, lang, basis. `lang` braucht `grenze`; `grenze` und `lang` brauchen `vergleichswert`."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ebo_constants as C  # noqa: E402
import ebo_messung as M  # noqa: E402
import ebo_welt as w  # noqa: E402

TEILE = ("vergleichswert", "basis", "e4", "e2", "e3", "grenze", "lang")
DATEI = ROOT / "ebo_tabelle.json"


def melde(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def vergleichswert(alt: dict) -> dict:
    aus = {}
    for name, u_max in M.GL_FAELLE:
        j = w.vergleichswert_grenze(M.strecke(name, u_max))
        aus[name] = dict(u_max=u_max, j=j)
        melde(f"Vergleichswert {name} u_max={u_max}: {j:.4f}")
    return aus


def e2(alt: dict) -> dict:
    aus = {}
    for name in C.STRECKEN:
        for tau in C.TAUS:
            for sig0 in C.SIG0:
                schluessel = f"{name}|{tau}|{sig0}"
                cfg = M.e2_abstimmen(name, tau, sig0)
                zellen = {str(E): M.e2_messen(name, tau, sig0, cfg, E) for E in C.E_WERTE}
                aus[schluessel] = dict(cfg=cfg, E=zellen)
                melde(f"e2 {schluessel}: {cfg['schritt']} {cfg['alpha']} beta={cfg['sigma_lernen']} | "
                      + " | ".join(f"E={E}: {z['ende']:.4f} gegen {z['stern_T']:.4f}, J/J* {z['jj']['median']}" for E, z in zellen.items()))
    return aus


def e3(alt: dict) -> dict:
    aus = {}
    for name in C.STRECKEN:
        for sig0 in C.SIG0:
            for regel in C.REGELN:
                schluessel = f"{name}|{sig0}|{regel}"
                aus[schluessel] = M.e3_zelle(name, sig0, regel)
                letzte = str(M.E3_BUDGETS[-1])
                melde(f"e3 {schluessel}: " + "  ".join(f"{va}={d['punkte'][letzte]['median']}" for va, d in aus[schluessel].items()))
    return aus


def e4(alt: dict) -> dict:
    aus = {}
    for u_max in M.E4_UMAX:
        for art in ("klemme", "tanh"):
            aus[f"{u_max}|{art}"] = M.e4_kurve(u_max, art)
            d = aus[f"{u_max}|{art}"]
            melde(f"e4 u_max={u_max} {art}: beste ohne Würfeln k={d['k_det']:.3g} J={d['J_det']:.4f}; "
                  + " | ".join(f"tau={t}: " + " ".join(f"{z['wert']:.3f}" for z in zz) for t, zz in d["zeilen"].items()))
    return aus


def grenze(alt: dict) -> dict:
    aus = {}
    for name, u_max in M.GL_FAELLE:
        j = alt["vergleichswert"][name]["j"]
        zelle = M.gl_zelle(name, u_max, j)
        ref = M.gl_referenzen(name, u_max, j)
        aus[name] = dict(u_max=u_max, zelle=zelle, referenz=ref)
        melde(f"grenze {name}: LQR {ref['lqr']:.3f} Start {ref['start']:.3f} | "
              + " | ".join(f"{va}: " + " ".join(f"{z['median']}/{z['q90']}" for z in d.values()) for va, d in zelle.items()))
    return aus


def lang(alt: dict) -> dict:
    aus = {}
    for name, u_max in M.GL_FAELLE:
        if name != "wagen":
            continue
        j = alt["vergleichswert"][name]["j"]
        cfgs = {va: d[str(M.GL_BUDGETS[-1])]["cfg"] for va, d in alt["grenze"][name]["zelle"].items()}
        aus[name] = M.gl_lang(name, u_max, j, cfgs)
        melde(f"lang {name}: " + " | ".join(f"{va}: " + " ".join(f"{z['median']}/{z['q90']}/sig {z['sigma']:.3f}" for z in zz) for va, zz in aus[name].items()))
    return aus


def basis(alt: dict) -> dict:
    aus = M.basis_faktoren()
    for name, d in aus.items():
        melde(f"basis {name}: eigene c={d['eigene']['c']:.3f} (Vorhersage {d['eigene']['vorhersage']:.3f}), fremde c={d['fremde']['c']:.3f}")
    return aus


RECHNER = dict(vergleichswert=vergleichswert, e2=e2, e3=e3, e4=e4, grenze=grenze, lang=lang, basis=basis)


def lade() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {}


def speichere(daten: dict) -> None:
    DATEI.write_text(json.dumps(daten, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def abweichung(a, b, pfad="") -> list:
    """Alle Stellen, an denen sich die neue Rechnung von der gespeicherten unterscheidet (Zahlen mit 2 % Spielraum für die Rundung der Plattform)."""
    if isinstance(a, dict):
        return [f for k in set(a) | set(b) for f in (abweichung(a.get(k), b.get(k), f"{pfad}/{k}") if k in a and k in b else [f"{pfad}/{k} fehlt"])]
    if isinstance(a, list):
        return [f for i, (x, y) in enumerate(zip(a, b)) for f in abweichung(x, y, f"{pfad}/{i}")] + ([f"{pfad} Länge"] if len(a) != len(b) else [])
    if isinstance(a, float) or isinstance(b, float):
        ok = a is not None and b is not None and math.isclose(a, b, rel_tol=0.02, abs_tol=1e-4)
        return [] if ok else [f"{pfad}: {a} gegen {b}"]
    return [] if a == b else [f"{pfad}: {a} gegen {b}"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--teil", nargs="*", default=list(TEILE), choices=TEILE)
    p.add_argument("--check", action="store_true", help="neu rechnen und vergleichen, nichts schreiben")
    args = p.parse_args()
    daten = lade()
    fehler = []
    for teil in [t for t in TEILE if t in args.teil]:
        t0 = time.time()
        neu = json.loads(json.dumps(RECHNER[teil](daten)))
        if args.check:
            gefunden = abweichung(daten.get(teil, {}), neu, teil)
            fehler += gefunden
            melde(f"{teil}: {len(gefunden)} Abweichungen")
        else:
            daten[teil] = neu
            speichere(daten)
        melde(f"{teil} fertig in {time.time() - t0:.0f} s")
    for f in fehler[:40]:
        print("ABWEICHUNG", f)
    melde(f"GESAMT: {len(fehler)} Abweichungen")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
