"""Helpers shared by the command-line runner scripts (run_*.py)."""
from collections import defaultdict

import numpy as np
from pymatgen.core.periodic_table import Element

# The TAD package version, printed by --version of the runners (2.5: one archive per run, 0 K searches)
__version__ = "2.5.0"

NEIGHBOUR_GAP_MIN = 0.5     # A: a jump in the sorted distances larger than this separates shells
FALLBACK_1NN_CUTOFF = 3.5   # A: used when no first gap is found
FALLBACK_2NN_CUTOFF = 5.0   # A: used when no second gap is found
LANDING_FRACTION = 0.4      # vacancy_jump: an image lands on an atom of its species within 0.4 x the shortest spacing
LATTICE_FRACTION = 0.75     # vacancy_jump: a lattice translation lands at least 75 % of the atoms
FIRST_SHELL = 1.1           # vacancy_jump: first shell of a site, within 1.1 x its nearest-neighbour distance
TIE = 1e-3                  # vacancy_jump: atoms this close in distance (A) tie; tolerance of integer directions
TRANSLATIONS = 100          # vacancy_jump: candidate translations tried at most (each costs N^2 distances, twice)


def get_mass_vector(structure):
    """Return the mass of every atom, repeated for x, y, z."""
    return np.repeat(np.array([Element(site.specie.symbol).atomic_mass for site in structure], dtype=float), 3)


def find_nearest_neighbors(structure, center_indices, cutoff_1nn=None, cutoff_2nn=None, auto_detect=True):
    """Find 1st and 2nd nearest neighbours of the given atoms (no periodic images).

    Distances are plain Cartesian distances, so atoms near the cell boundary
    may miss neighbours across the boundary.  Unless given, the cutoffs are
    detected from the first two gaps (> NEIGHBOUR_GAP_MIN) in the sorted distance
    list of the FIRST centre atom and reused for every centre; without such gaps
    the fallbacks 3.5 / 5.0 A are used.

    Args:
        structure: pymatgen Structure
        center_indices: atom indices whose neighbours are wanted
        cutoff_1nn, cutoff_2nn: cutoff radii in Angstrom (None = auto-detect)
        auto_detect: detect cutoffs from the structure when they are None

    Returns:
        dict with 'first_neighbors', 'second_neighbors' (sorted index lists,
        centre atoms excluded) and per-centre 'details'.
    """
    positions = structure.cart_coords
    all_neighbors = defaultdict(list)
    for center_idx in center_indices:
        distances = sorted((np.linalg.norm(positions[i] - positions[center_idx]), i)
                           for i in range(len(positions)) if i != center_idx)

        if auto_detect and (cutoff_1nn is None or cutoff_2nn is None):
            d = [dist for dist, _ in distances]
            gaps = [(d[i] + d[i + 1]) / 2 for i in range(len(d) - 1) if d[i + 1] - d[i] > NEIGHBOUR_GAP_MIN]
            if cutoff_1nn is None and len(gaps) >= 1:
                cutoff_1nn = gaps[0]
                print(f"Auto-detected 1st NN cutoff: {cutoff_1nn:.2f} Å")
            if cutoff_2nn is None and len(gaps) >= 2:
                cutoff_2nn = gaps[1]
                print(f"Auto-detected 2nd NN cutoff: {cutoff_2nn:.2f} Å")

        if cutoff_1nn is None:
            cutoff_1nn = FALLBACK_1NN_CUTOFF
        if cutoff_2nn is None:
            cutoff_2nn = FALLBACK_2NN_CUTOFF

        all_neighbors[center_idx] = {
            '1nn': [idx for dist, idx in distances if dist <= cutoff_1nn],
            '2nn': [idx for dist, idx in distances if cutoff_1nn < dist <= cutoff_2nn],
            'cutoffs': (cutoff_1nn, cutoff_2nn)
        }

    centres = set(center_indices)
    all_1nn = {i for c in center_indices for i in all_neighbors[c]['1nn']}
    all_2nn = {i for c in center_indices for i in all_neighbors[c]['2nn']} - all_1nn - centres
    return {
        'first_neighbors': sorted(all_1nn - centres),
        'second_neighbors': sorted(all_2nn),
        'details': all_neighbors
    }


def vacancy_jump(lattice, cart, species, hop=None, flags=None):
    """The jumps into the vacancy of a supercell with one vacancy, from its geometry (positions in Å).

    The lattice translations are the vectors from the first atom of the most numerous species (the second if
    the first, say a hopping atom off its site, has none) to the atoms of its species that carry at least
    LATTICE_FRACTION of the atoms onto atoms of their species within tol = LANDING_FRACTION x the shortest
    same-species spacing (each refined twice by the median offset; TRANSLATIONS tried at most). An atom's
    ideal site is the median of its position and of the images landing on it; the images landing on no atom
    gather at the vacant sites, and there must be exactly one, v (an atom more than tol off its site, as in a
    split vacancy, leaves its site vacant too). The hopping atoms are the atoms of v's species (the one the
    translations carry onto v most often, not a solute) with ideal sites in its first shell (FIRST_SHELL) that
    the selective-dynamics flags leave free, nearest first (ties of TIE Å by index); hop, if given, must be one
    of them.

    Returns their jumps in that order, as dicts: 'hop', 'direction' (v - h, h the hopping atom's ideal
    site, as integers when it is an integer lattice direction, else the unit vector), 'moving' (the atoms
    the flags free when they freeze any, else those with ideal sites in the first shell of v or of h),
    'vacancy' (the image of v next to h) and 'site' (h).
    """
    L, X, Z = np.array(lattice, float), np.array(cart, float), np.array(species)
    n, inv = len(X), np.linalg.inv(L)

    def wrap(d):
        return d - np.round(d @ inv) @ L

    def at(p):  # a position wrapped into the cell, for the messages
        p = (np.round(p @ inv, 6) % 1) @ L
        return f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"

    other = Z[:, None] != Z[None]
    D = np.linalg.norm(wrap(X[:, None] - X[None]), axis=2)
    D[other | np.eye(n, dtype=bool)] = np.inf
    names, counts = np.unique(Z, return_counts=True)
    tol = LANDING_FRACTION * min(np.median(D[Z == s].min(1)) for s in names)
    ref = np.flatnonzero(Z == names[np.argmax(counts)])
    advice = "give --moving-indices and --orient-atom-direction, and --jump-symmetry OP:cx,cy,cz or --legacy symmetric-cloud"
    for k in ref[:2]:  # two suffice (any atom on its site has some); all of them take minutes on an alloy
        found = []
        for j in ref[ref != k][:TRANSLATIONS]:
            t = wrap(X[j] - X[k])
            for _ in range(2):  # land the atoms, then move t by their median offset
                E = np.linalg.norm(wrap(X[:, None] + t - X[None]), axis=2)
                E[other] = np.inf
                m = E.argmin(1)
                ok = E[np.arange(n), m] < tol
                if ok.sum() < LATTICE_FRACTION * n:
                    break
                t = t + np.median(wrap(X[m[ok]] - X[ok] - t), axis=0)
            else:
                found.append((t, m, ok))
        if found:
            break
    else:
        raise ValueError("no lattice translation keeps the species on their sublattices (not a crystal, or a random "
                         f"alloy): {advice}")
    points = [[x] for x in X]
    for t, m, ok in found:
        for i in np.flatnonzero(ok):
            points[m[i]].append(X[m[i]] + wrap(X[i] + t - X[m[i]]))
    ideal = np.array([np.median(p, axis=0) for p in points])
    lost = [(X[i] + t, Z[i]) for t, m, ok in found for i in np.flatnonzero(~ok)]  # images landing on no atom
    P = np.array([p for p, _ in lost]).reshape(-1, 3)
    near = np.linalg.norm(wrap(P[:, None] - P[None]), axis=2) < tol
    todo, sites = np.ones(len(P), bool), []
    for c in np.argsort(-near.sum(1), kind='stable'):  # groups of coinciding images, largest first
        if todo[c]:
            group = near[c] & todo
            todo &= ~group
            site = P[c] + np.median(wrap(P[group] - P[c]), axis=0)
            if group.sum() >= 0.5 * len(found) and np.linalg.norm(wrap(X - site), axis=1).min() > tol:
                kinds = [lost[i][1] for i in np.flatnonzero(group)]
                sites.append((site, max(names, key=kinds.count)))
    if len(sites) != 1:
        where = ", ".join(at(s) for s, _ in sites)
        raise ValueError(f"{len(sites)} vacant lattice sites{' at ' + where + ' Å' if sites else ''}: the jump is "
                         f"derived only for one vacancy with its neighbours within {tol:.2f} Å of their sites (an atom "
                         f"between two sites, a split vacancy or a start at the saddle, leaves both vacant); {advice}")
    v, kind = sites[0]
    same = np.flatnonzero(Z == kind)
    r = np.linalg.norm(wrap(ideal[same] - v), axis=1)
    shell = same[r <= FIRST_SHELL * r.min()]
    free = np.ones(n, bool) if flags is None else np.any(flags, axis=1)
    rest = [i for i in shell if free[i] and hop in (None, i)]
    if not rest:
        raise ValueError(f"the hopping atom must be one of the {kind} atoms next to the vacancy at {at(v)} Å, "
                         f"{shell.tolist()}"
                         + (", that the POSCAR's selective dynamics leaves free" if not free.all() else "")
                         + (f"; atom {hop} (--orient-atom-direction) is not" if hop is not None else ""))
    actual = np.linalg.norm(wrap(X - v), axis=1)
    jumps = []
    while rest:
        i = min(j for j in rest if actual[j] <= actual[rest].min() + TIE)
        rest.remove(i)
        h = ideal[i]
        b = wrap(v - h)
        d = np.linalg.norm(b)
        q = b / np.abs(b[np.abs(b) > TIE * d]).min()  # in units of its smallest non-zero component
        direction = (",".join(str(int(x)) for x in np.round(q)) if np.abs(q - np.round(q)).max() < TIE
                     and np.abs(q).max() < 10 else ",".join(f"{x:.10f}" for x in b / d))
        to_ends = np.minimum(np.linalg.norm(wrap(ideal - h - b), axis=1), np.linalg.norm(wrap(ideal - h), axis=1))
        jumps.append({'hop': int(i), 'direction': direction, 'vacancy': h + b, 'site': h,
                      'moving': np.flatnonzero(to_ends < FIRST_SHELL * d if free.all() else free).tolist()})
    return jumps


def execution_mode(kim_model, potential_file, species):
    """The --execution-mode an energy model implies: 'ase' for a calculator (kim:MODEL, eam:FILE,
    FILE.py:CLASS or a FILE.json of settings, ase_calculator.load_calculator), 'gaop' for a LAMMPS input (a
    file with a pair_style line) whose species the GAOP executor knows, 'eam' for any other potential file
    (an EAM setfl or fs table) or a KIM model, else 'mpi' (VASP, with INCAR, KPOINTS and POTCAR next to
    the POSCAR)."""
    if not potential_file:
        return 'eam' if kim_model else 'mpi'
    if potential_file.partition(':')[0] in ('kim', 'eam') or '.py:' in potential_file or potential_file.endswith('.json'):
        return 'ase'
    with open(potential_file) as f:
        if not any(line.split()[:1] == ['pair_style'] for line in f):
            return 'eam'
    from gaop_executor import GAOP
    unknown = sorted(set(species) - set(GAOP.TYPE_MAP))
    if unknown:
        raise ValueError(f"{potential_file} is a LAMMPS input, run by the GAOP executor, which maps only "
                         f"{sorted(GAOP.TYPE_MAP)} onto LAMMPS atom types, not {unknown}")
    return 'gaop'
