"""Readers for GAMESS-US punch (``.dat``) files.

The punch file written by GAMESS-US contains, among other blocks,

* ``$DATA`` -- molecule title, symmetry/charge line, Cartesian geometry and
  basis shells (free-format layout produced by GAMESS);
* ``$VEC``  -- molecular orbital coefficients in 5-AO blocks.

These helpers parse those two blocks into NumPy arrays / PySCF-compatible
objects and are intended for validating pygeminal results against GAMESS
wave functions (e.g. GVB-PP or CI wave functions exported via the punch file).
"""

from __future__ import annotations

import re

import numpy as np

__all__ = [
    "read_gamess_vec",
    "read_gamess_dat",
    "load_gamess_system",
]

_FLOAT_RE = re.compile(r"[-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?")
_HEAD_RE = re.compile(r"\s*(\d+)\s+(\d+)")
_SHELL_L = {"S": 0, "P": 1, "D": 2, "F": 3, "G": 4, "H": 5, "I": 6}


def read_gamess_vec(path):
    """Read MO coefficients from the ``$VEC`` block of a GAMESS punch file.

    Each record has the layout::

        imo  iblk  c1 c2 c3 c4 c5

    where ``imo`` is the MO index (1-based), ``iblk`` the index of the 5-AO
    block (1-based), followed by up to five coefficients.

    Args:
        path: path to the GAMESS punch file (``.dat``).

    Returns:
        MO coefficient array of shape ``(nao, nmo)``.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        txt = fh.read()

    i0 = txt.find("$VEC")
    if i0 < 0:
        raise ValueError("$VEC block not found in %s" % path)
    i1 = txt.find("$END", i0 + 4)
    seg = txt[i0 + 4 : i1 if i1 > 0 else len(txt)]

    recs = []
    for line in seg.splitlines():
        if len(line) < 7:
            continue
        m = _HEAD_RE.match(line)
        if m is None:
            continue
        imo, iblk = int(m.group(1)), int(m.group(2))
        vals = [
            float(v.replace("D", "E").replace("d", "e"))
            for v in _FLOAT_RE.findall(line[m.end() :])
        ]
        if not vals:
            continue
        recs.append((imo, iblk, vals))

    if not recs:
        raise ValueError("no coefficient records found in $VEC of %s" % path)

    nmo = max(r[0] for r in recs)
    nao = max((r[1] - 1) * 5 + len(r[2]) for r in recs)
    C = np.zeros((nao, nmo))
    for imo, iblk, vals in recs:
        base = (iblk - 1) * 5
        for j, v in enumerate(vals):
            if base + j < nao:
                C[base + j, imo - 1] = v
    return C


def read_gamess_dat(path):
    """Read geometry, basis and MOs from a GAMESS punch file.

    Args:
        path: path to the GAMESS punch file (``.dat``).

    Returns:
        A dict with keys:

        - ``'geom'``: list of ``(element, (x, y, z))`` or None;
        - ``'basis'``: ``{element: [[l, [exp, coef], ...], ...]}`` in PySCF
          format; coefficients are taken directly from ``$DATA`` (PySCF
          normalizes contracted shells when ``gto.M`` is constructed);
        - ``'mo'``: ``(nao, nmo)`` MO coefficient array from ``$VEC`` (or
          None if no ``$VEC`` block is present).

    The ``$DATA`` parser supports the usual free-format layout::

        $DATA
        title
        symmetry  charge
        H 1.0 x y z
           S 3
             1  exp coef
             ...
        ...
        $END
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        txt = fh.read()

    out = {"geom": None, "basis": None, "mo": None}
    try:
        out["mo"] = read_gamess_vec(path)
    except ValueError:
        pass

    i0 = txt.find("$DATA")
    if i0 < 0:
        return out
    i1 = txt.find("$END", i0 + 5)
    seg = txt[i0 + 5 : i1 if i1 > 0 else len(txt)]
    lines = seg.splitlines()

    p = 0
    while p < len(lines) and not lines[p].strip():
        p += 1
    p += 2  # title line + symmetry/charge line

    geom, atom_shells = [], []
    while p < len(lines):
        ln = lines[p]
        if not ln.strip():
            p += 1
            continue
        parts = ln.split()
        if len(parts) < 5:
            break
        try:
            float(parts[1].replace("D", "E"))
            xyz = tuple(float(t.replace("D", "E")) for t in parts[2:5])
        except ValueError:
            break
        geom.append((parts[0].capitalize(), xyz))
        p += 1

        shells = []
        while p < len(lines):
            head = lines[p].split()
            if not (
                len(head) >= 2
                and head[0].upper() in _SHELL_L
                and head[1].isdigit()
            ):
                break
            kind = head[0].upper()
            nprim = int(head[1])
            p += 1
            rows = []
            for _ in range(nprim):
                q = lines[p].replace("D", "E").replace("d", "e").split()
                rows.append([float(t) for t in q[1:]])
                p += 1
            if kind == "SP":
                shells.append([0] + [[r[0], r[1]] for r in rows])
                shells.append([1] + [[r[0], r[2]] for r in rows])
            else:
                shells.append([_SHELL_L[kind]] + [[r[0], r[1]] for r in rows])
        atom_shells.append(shells)

    if geom:
        out["geom"] = geom
        basis = {}
        for (sym, _), shells in zip(geom, atom_shells):
            if sym not in basis:
                basis[sym] = shells
        out["basis"] = basis
    return out


def load_gamess_system(path, basis=None, charge=0, unit="Angstrom", verbose=0):
    """Build a PySCF ``Mole`` and MO matrix from a GAMESS punch file.

    Args:
        path: path to the GAMESS punch file (``.dat``).
        basis: basis-set name or PySCF-formatted basis dict; if None, use the
            basis stored in the ``$DATA`` block.
        charge: molecular charge passed to ``gto.M``.
        unit: geometry unit of the ``$DATA`` coordinates (default Angstrom).
        verbose: PySCF verbosity.

    Returns:
        ``(mol, mo)``: the PySCF Mole and the MO coefficient array read from
        ``$VEC``.
    """
    from pyscf import gto

    dat = read_gamess_dat(path)
    if dat["geom"] is None:
        raise ValueError("$DATA geometry not found in %s" % path)
    if basis is None:
        basis = dat["basis"]
    mol = gto.M(
        atom=dat["geom"],
        basis=basis,
        charge=charge,
        unit=unit,
        verbose=verbose,
    )
    return mol, dat["mo"]
