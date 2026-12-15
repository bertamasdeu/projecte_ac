"""Còpia de seguretat dels datasets.

IDEA: els datasets originals (carpeta data/) són sagrats. Abans de fer res,
fem una còpia a data_work/ i tot el codi treballa SEMPRE sobre la còpia.
Si algun dia alguna cosa es fa malbé (esborrem un fitxer, en sobreescrivim un...),
només cal esborrar data_work/ i tornar a executar: es torna a copiar de l'original.

Què fa copy_dataset(origen, destí):
  1. Comprova que l'origen existeix.
  2. Si el destí ja existeix, NO copia res (així no triga cada cop). Amb force=True
     esborra la còpia vella i la refà.
  3. Copia tota la carpeta (shutil.copytree), ignorant brossa de macOS
     (__MACOSX i .DS_Store), que és el que ja volíeu esborrar al pas 0.
  4. VERIFICA la còpia: compta fitxers i mida total de l'origen i de la còpia
     i comprova que coincideixen. Si no, para amb un error.
"""
import shutil
from pathlib import Path

IGNORAR = ("__MACOSX", ".DS_Store")


def _estadistiques(carpeta):
    """Retorna (nombre de fitxers, mida total en bytes) ignorant la brossa de macOS."""
    n, mida = 0, 0
    for p in Path(carpeta).rglob("*"):
        if any(part in IGNORAR for part in p.parts):
            continue
        if p.is_file():
            n += 1
            mida += p.stat().st_size
    return n, mida


def copy_dataset(origen, desti, force=False):
    origen, desti = Path(origen), Path(desti)

    if not origen.exists():
        raise FileNotFoundError(f"No existeix l'original: {origen}")

    if desti.exists():
        if not force:
            print(f"[copia] {desti} ja existeix, la faig servir (force=True per refer-la)")
            return desti
        shutil.rmtree(desti)  # només esborra la CÒPIA, mai l'original

    print(f"[copia] copiant {origen} -> {desti} ...")
    shutil.copytree(origen, desti, ignore=shutil.ignore_patterns(*IGNORAR))

    # Verificació: la còpia ha de ser idèntica en nombre de fitxers i mida
    e_orig, e_copia = _estadistiques(origen), _estadistiques(desti)
    if e_orig != e_copia:
        raise RuntimeError(f"La còpia no coincideix amb l'original: {e_orig} vs {e_copia}")
    print(f"[copia] OK: {e_copia[0]} fitxers, {e_copia[1] / 1e6:.1f} MB")
    return desti
