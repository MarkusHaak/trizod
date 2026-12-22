"""Cartoon renderer for protein backbones from PDB coordinates, drawn with matplotlib.

No molecular viewer is needed: the backbone (N, CA, C, O) of an NMR ensemble is read
from a PDB file, the models are superposed on their ordered core, and the first model
is drawn as a shaded cartoon (flat ribbons for helices, arrows for strands, round tubes
for coil), with the other models' coil drawn as thin lines, so a flexible region fans
out as it does in the deposited ensemble.

The cartoon is a mesh of small quadrilaterals, shaded with a fixed light, culled and
sorted back to front (painter's algorithm), and added to an axes as one
``PolyCollection``. Pass ``rasterized=True`` to keep vector output small.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb

AA3TO1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


@dataclass
class Ensemble:
    """Backbone of an NMR ensemble: ``xyz[m, i, a]`` for model m, residue i and atom a
    (N, CA, C, O), the 1-letter sequence, the PDB residue numbers and the secondary
    structure of each residue ("H" helix, "E" strand, "C" coil) from the HELIX and
    SHEET records."""

    xyz: np.ndarray
    seq: str
    resnum: list[int]
    ss: str


def read_pdb(path: Path, chain: str = "A") -> Ensemble:
    """Read the backbone of every model of ``chain`` and the HELIX / SHEET records."""
    models: list[dict[int, dict]] = []
    cur: dict[int, dict] = {}
    helices: list[tuple[int, int]] = []
    strands: list[tuple[int, int]] = []
    for line in Path(path).read_text().splitlines():
        rec = line[:6]
        if rec == "HELIX " and line[19] == chain:
            helices.append((int(line[21:25]), int(line[33:37])))
        elif rec == "SHEET " and line[21] == chain:
            strands.append((int(line[22:26]), int(line[33:37])))
        elif rec == "MODEL ":
            cur = {}
        elif rec == "ENDMDL":
            models.append(cur)
            cur = {}
        elif rec == "ATOM  " and line[21] == chain and line[16] in " A":
            name = line[12:16].strip()
            if name not in ("N", "CA", "C", "O"):
                continue
            resi = int(line[22:26])
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            cur.setdefault(resi, {"resn": line[17:20]})[name] = xyz
    if cur:
        models.append(cur)
    resnum = sorted(
        r for r, d in models[0].items() if all(a in d for a in ("N", "CA", "C", "O"))
    )
    seq = "".join(AA3TO1.get(models[0][r]["resn"], "X") for r in resnum)
    xyz = np.array(
        [[[m[r][a] for a in ("N", "CA", "C", "O")] for r in resnum] for m in models]
    )
    ss = []
    for r in resnum:
        if any(a <= r <= b for a, b in helices):
            ss.append("H")
        elif any(a <= r <= b for a, b in strands):
            ss.append("E")
        else:
            ss.append("C")
    return Ensemble(xyz=xyz, seq=seq, resnum=resnum, ss="".join(ss))


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation R and centroids so that (P - cp) @ R + cq best fits Q."""
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    return U @ D @ Vt, cp, cq


def superpose(ens: Ensemble, core: np.ndarray) -> np.ndarray:
    """All models superposed on model 1 by the CA atoms of the residues in ``core``
    (a boolean mask over residues). Returns xyz of the same shape."""
    out = ens.xyz.copy()
    ref = ens.xyz[0, core, 1]
    for m in range(1, len(out)):
        R, cp, cq = kabsch(out[m, core, 1], ref)
        out[m] = (out[m] - cp) @ R + cq
    return out


def view_matrix(
    points: np.ndarray, angles_deg=(0.0, 0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (3x3, applied as ``(x - centre) @ M``) that puts the principal axes of
    ``points`` on screen x, y and depth, then turns by ``angles_deg`` about x, y and z."""
    c = points.mean(0)
    _, _, Vt = np.linalg.svd(points - c)
    M = Vt.T.copy()
    if np.linalg.det(M) < 0:
        M[:, 2] *= -1
    ax, ay, az = np.radians(angles_deg)
    Rx = np.array(
        [[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]]
    )
    Ry = np.array(
        [[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]]
    )
    Rz = np.array(
        [[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]]
    )
    return M @ Rx @ Ry @ Rz, c


def _catmull_rom(P: np.ndarray, sub: int) -> tuple[np.ndarray, np.ndarray]:
    """Points through P (n x d), ``sub`` per interval; returns points and their residue
    coordinate u (0 ... n-1)."""
    n = len(P)
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    pts, us = [], []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for s in range(sub):
            t = s / sub
            t2, t3 = t * t, t * t * t
            pts.append(
                0.5
                * (
                    2 * p1
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
            )
            us.append(i + t)
    pts.append(P[-1])
    us.append(n - 1.0)
    return np.array(pts), np.array(us)


def _guides(xyz: np.ndarray, ss: str) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed CA trace and per-residue ribbon width directions (C=O, sign-aligned)."""
    ca = xyz[:, 1].copy()
    d = xyz[:, 3] - xyz[:, 2]  # C -> O
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    for i in range(1, len(d)):
        if np.dot(d[i], d[i - 1]) < 0:
            d[i] = -d[i]
    # strands: smooth the CA zig-zag so arrows run straight
    sm = ca.copy()
    for i in range(1, len(ca) - 1):
        if ss[i] == "E":
            sm[i] = 0.25 * ca[i - 1] + 0.5 * ca[i] + 0.25 * ca[i + 1]
    return sm, d


@dataclass
class CartoonStyle:
    helix_w: float = 1.55  # half-width (A)
    strand_w: float = 1.35
    arrow_w: float = 2.25
    flat_t: float = 0.32  # half-thickness of helices and strands
    coil_r: float = 0.38
    sub: int = 8  # spline points per residue
    sides: int = 12  # points around the cross-section
    light: tuple = (-0.45, 0.65, 0.62)
    ambient: float = 0.42
    diffuse: float = 0.58
    specular: float = 0.28
    shininess: float = 28.0
    rim: float = 0.45  # darkening towards the silhouette
    fog: float = 0.22  # fade of the far side towards the background


def cartoon_mesh(
    xyz: np.ndarray, ss: str, colors: list, style: CartoonStyle | None = None
):
    """Quadrilaterals (screen x, y), their depth and shaded RGB colours for one model.

    ``xyz`` must already be in view coordinates (x right, y up, z towards the viewer);
    ``colors`` gives one colour per residue.
    """
    st = style or CartoonStyle()
    n = len(ss)
    sm, d = _guides(xyz, ss)
    P, u = _catmull_rom(sm, st.sub)
    D, _ = _catmull_rom(d, st.sub)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    W = D - (D * T).sum(1, keepdims=True) * T
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
    B = np.cross(T, W)

    # strand ends (last residue of each strand run) get an arrowhead
    last_strand = {
        i for i in range(n) if ss[i] == "E" and (i == n - 1 or ss[i + 1] != "E")
    }
    a = np.empty(len(u))
    b = np.empty(len(u))
    for j, uj in enumerate(u):
        i = int(np.floor(uj + 0.5))
        i = min(max(i, 0), n - 1)
        t = ss[i]
        if t == "H":
            a[j], b[j] = st.helix_w, st.flat_t
        elif t == "E":
            if i in last_strand and uj >= i - 0.5:
                f = (uj - (i - 0.5)) / 1.0  # 0 at the arrow base, 1 at its tip
                a[j] = st.arrow_w * (1 - f) + st.coil_r * f
            else:
                a[j] = st.strand_w
            b[j] = st.flat_t
        else:
            a[j], b[j] = st.coil_r, st.coil_r
    # soften helix and strand starts and ends (not the arrowheads)
    k = st.sub // 2
    for j in range(1, len(u)):
        i0 = min(max(int(np.floor(u[j - 1] + 0.5)), 0), n - 1)
        i1 = min(max(int(np.floor(u[j] + 0.5)), 0), n - 1)
        if ss[i0] != ss[i1] and not (ss[i0] == "E" and i0 in last_strand):
            lo, hi = max(0, j - k), min(len(u), j + k)
            ramp_a = np.linspace(a[lo], a[hi - 1], hi - lo)
            ramp_b = np.linspace(b[lo], b[hi - 1], hi - lo)
            a[lo:hi], b[lo:hi] = ramp_a, ramp_b

    th = np.linspace(0, 2 * np.pi, st.sides, endpoint=False)
    ct, sn = np.cos(th), np.sin(th)
    ring = (
        P[:, None, :]
        + a[:, None, None] * ct[None, :, None] * W[:, None, :]
        + b[:, None, None] * sn[None, :, None] * B[:, None, :]
    )
    nrm = (ct[None, :, None] / a[:, None, None]) * W[:, None, :] + (
        sn[None, :, None] / b[:, None, None]
    ) * B[:, None, :]
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)

    rgb = np.array([to_rgb(c) for c in colors])
    res_of = np.clip(np.floor(u + 0.5).astype(int), 0, n - 1)
    L = np.array(st.light, float)
    L /= np.linalg.norm(L)
    V = np.array([0.0, 0.0, 1.0])
    H = (L + V) / np.linalg.norm(L + V)

    quads, depth, cols = [], [], []
    zmin, zmax = P[:, 2].min(), P[:, 2].max()
    for j in range(len(u) - 1):
        base = rgb[res_of[j]]
        for s in range(st.sides):
            s2 = (s + 1) % st.sides
            q = np.array([ring[j, s], ring[j, s2], ring[j + 1, s2], ring[j + 1, s]])
            nq = nrm[j, s] + nrm[j, s2] + nrm[j + 1, s2] + nrm[j + 1, s]
            nq /= np.linalg.norm(nq)
            if nq[2] < -0.05:
                continue  # back face
            diff = max(0.0, float(nq @ L))
            spec = st.specular * max(0.0, float(nq @ H)) ** st.shininess
            rim = 1 - st.rim * (1 - max(0.0, nq[2])) ** 2
            c = base * (st.ambient + st.diffuse * diff) * rim + spec
            zf = (q[:, 2].mean() - zmin) / max(zmax - zmin, 1e-6)
            c = c * (1 - st.fog * (1 - zf)) + st.fog * (1 - zf)
            quads.append(q[:, :2])
            depth.append(q[:, 2].mean())
            cols.append(np.clip(c, 0, 1))
    order = np.argsort(depth)
    return [quads[i] for i in order], [cols[i] for i in order]


def draw_cartoon(ax, quads, cols, transform=None, zorder=3, rasterized=True, **kw):
    """Add the mesh from :func:`cartoon_mesh` to ``ax`` as one PolyCollection."""
    pc = PolyCollection(
        quads,
        facecolors=cols,
        edgecolors=cols,
        linewidths=0.15,
        zorder=zorder,
        rasterized=rasterized,
        **kw,
    )
    if transform is not None:
        pc.set_transform(transform)
    ax.add_collection(pc)
    return pc


def ensemble_lines(xyz_models: np.ndarray, sel: np.ndarray, colors: list, sub: int = 6):
    """Smoothed CA traces of every model over the residues in ``sel`` (boolean), as
    segments (screen x, y) and one colour per segment, for a LineCollection."""
    segs, cols = [], []
    rgb = [to_rgb(c) for c in colors]
    for m in range(len(xyz_models)):
        P, u = _catmull_rom(xyz_models[m, :, 1], sub)
        res_of = np.clip(np.floor(u + 0.5).astype(int), 0, len(sel) - 1)
        for j in range(len(P) - 1):
            i = res_of[j]
            if sel[i] and sel[res_of[j + 1]]:
                segs.append(P[j : j + 2, :2])
                cols.append(rgb[i])
    return segs, cols


def draw_lines(ax, segs, cols, lw=0.5, alpha=0.5, zorder=2, transform=None):
    lc = LineCollection(
        segs, colors=cols, linewidths=lw, alpha=alpha, zorder=zorder, capstyle="round"
    )
    if transform is not None:
        lc.set_transform(transform)
    ax.add_collection(lc)
    return lc
