"""Barnes-Hut octree gravity, O(N log N) (Barnes & Hut 1986, Nature 324, 446).

The tree is built recursively; the *walk* is fully vectorised. Instead of
walking the tree once per particle in Python, we keep a flat list of
(particle, node) interaction candidates and process the whole list level by
level with NumPy:

  * node far enough away (size / distance < theta) and particle not inside it
        -> monopole interaction with the node's centre of mass
  * otherwise, internal node -> replace the pair by (particle, child) pairs
  * otherwise, leaf          -> direct particle-particle interactions

The loop runs once per tree level, so Python overhead is O(depth), not O(N).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _jit


@dataclass
class Octree:
    com: np.ndarray          # (M, 3) centre of mass per node
    mass: np.ndarray         # (M,)
    center: np.ndarray       # (M, 3) geometric centre of the node's cube
    half: np.ndarray         # (M,)   half side length
    child_start: np.ndarray  # (M,) index into children
    child_count: np.ndarray  # (M,) 0 for leaves
    children: np.ndarray     # flat child-node indices
    leaf_start: np.ndarray   # (M,) index into order (leaves only)
    leaf_count: np.ndarray   # (M,)
    order: np.ndarray        # particle indices grouped by leaf

    @property
    def n_nodes(self) -> int:
        return len(self.mass)


def build_octree(pos: np.ndarray, masses: np.ndarray, leaf_size: int = 8,
                 max_depth: int = 48) -> Octree:
    lo, hi = pos.min(0), pos.max(0)
    center0 = (lo + hi) / 2
    half0 = 0.5 * float(np.max(hi - lo)) * (1 + 1e-9) + 1e-300

    if _jit.active():
        return Octree(*_jit.build_tree(np.ascontiguousarray(pos, dtype=float),
                                       np.asarray(masses, dtype=float), center0, half0,
                                       int(leaf_size), int(max_depth)))

    com, mass, center, half = [], [], [], []
    child_start, child_count, children = [], [], []
    leaf_start, leaf_count, order = [], [], []

    def node(idx, c, h, depth):
        nid = len(mass)
        m = masses[idx]
        M = m.sum()
        com.append((m[:, None] * pos[idx]).sum(0) / M)
        mass.append(M)
        center.append(c)
        half.append(h)
        child_start.append(0)
        child_count.append(0)
        leaf_start.append(0)
        leaf_count.append(0)
        if len(idx) <= leaf_size or depth >= max_depth:
            leaf_start[nid] = len(order)
            leaf_count[nid] = len(idx)
            order.extend(idx.tolist())
            return nid
        p = pos[idx]
        code = (p[:, 0] > c[0]).astype(np.int64) + 2 * (p[:, 1] > c[1]) + 4 * (p[:, 2] > c[2])
        kids = []
        for o in range(8):
            sel = idx[code == o]
            if len(sel) == 0:
                continue
            sign = np.array([(o & 1) * 2 - 1, ((o >> 1) & 1) * 2 - 1, ((o >> 2) & 1) * 2 - 1])
            kids.append(node(sel, c + sign * h / 2, h / 2, depth + 1))
        child_start[nid] = len(children)
        child_count[nid] = len(kids)
        children.extend(kids)
        return nid

    node(np.arange(len(pos)), center0, half0, 0)
    arr = np.asarray
    return Octree(arr(com), arr(mass), arr(center), arr(half), arr(child_start, dtype=np.int64),
                  arr(child_count, dtype=np.int64), arr(children, dtype=np.int64),
                  arr(leaf_start, dtype=np.int64), arr(leaf_count, dtype=np.int64),
                  arr(order, dtype=np.int64))


def _expand(owner, starts, counts, flat):
    """For each (owner, [starts, starts+counts)) emit (owner, flat[k]) pairs."""
    total = int(counts.sum())
    if total == 0:
        return owner[:0], flat[:0]
    rep_owner = np.repeat(owner, counts)
    offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    return rep_owner, flat[np.repeat(starts, counts) + offsets]


def _scatter_add(acc, idx, vec):
    n = len(acc)
    for k in range(3):
        acc[:, k] += np.bincount(idx, weights=vec[:, k], minlength=n)


def accelerations_bh(pos: np.ndarray, masses: np.ndarray, G: float = 1.0,
                     softening: float = 0.0, theta: float = 0.5,
                     leaf_size: int = 8, return_stats: bool = False):
    """Barnes-Hut accelerations. ``theta`` = 0 reproduces direct summation."""
    tree = build_octree(pos, masses, leaf_size)
    n = len(pos)
    if _jit.active():
        acc, n_cell, n_direct = _jit.bh_walk(
            np.ascontiguousarray(pos, dtype=float), np.asarray(masses, dtype=float),
            float(G), float(softening) ** 2, float(theta), tree.com, tree.mass, tree.center,
            tree.half, tree.child_start, tree.child_count, tree.children, tree.leaf_start,
            tree.leaf_count, tree.order)
        if return_stats:
            return acc, {"cell_interactions": int(n_cell), "direct_interactions": int(n_direct),
                         "nodes": tree.n_nodes}
        return acc
    eps2 = softening ** 2
    acc = np.zeros_like(pos)
    n_cell = n_direct = 0

    P = np.arange(n)
    Nd = np.zeros(n, dtype=np.int64)
    while P.size:
        d = tree.com[Nd] - pos[P]
        r2 = np.einsum("ij,ij->i", d, d)
        inside = np.all(np.abs(pos[P] - tree.center[Nd]) <= tree.half[Nd, None], axis=1)
        size = 2 * tree.half[Nd]
        far = ~inside & (size * size < theta * theta * r2)

        if far.any():
            w = G * tree.mass[Nd[far]] * (r2[far] + eps2) ** -1.5
            _scatter_add(acc, P[far], w[:, None] * d[far])
            n_cell += int(far.sum())

        near = ~far
        leaf = near & (tree.child_count[Nd] == 0)
        if leaf.any():
            pp, qq = _expand(P[leaf], tree.leaf_start[Nd[leaf]], tree.leaf_count[Nd[leaf]],
                             tree.order)
            keep = pp != qq
            pp, qq = pp[keep], qq[keep]
            dd = pos[qq] - pos[pp]
            rr2 = np.einsum("ij,ij->i", dd, dd) + eps2
            _scatter_add(acc, pp, (G * masses[qq] * rr2 ** -1.5)[:, None] * dd)
            n_direct += len(pp)

        internal = near & (tree.child_count[Nd] > 0)
        P, Nd = _expand(P[internal], tree.child_start[Nd[internal]],
                        tree.child_count[Nd[internal]], tree.children)

    if return_stats:
        return acc, {"cell_interactions": n_cell, "direct_interactions": n_direct,
                     "nodes": tree.n_nodes}
    return acc
