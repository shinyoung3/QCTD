from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import itertools
import math
import time
from typing import DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Voltage = Tuple[float, ...]
QuboKey = Tuple[int, int]
SymMatrix = Tuple[Tuple[int, ...], ...]

DEFAULT_TRANSLATIONS: Dict[int, Tuple[Voltage, ...]] = {
    2: (
        (0.0, 0.0),
        (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0),
        (-1.0, 0.0), (0.0, -1.0), (-1.0, -1.0), (-1.0, 1.0),
    ),
    3: tuple(
        tuple(float(c) for c in v)
        for v in itertools.product((0, 1, -1), repeat=3)
    ),
}

_DIMENSION_KEYWORDS = {"2d": 2, "3d": 3}

_WYCKOFF_CLASS_CACHE: Dict[Tuple, List["WyckoffClass"]] = {}

@dataclass(frozen=True)
class WyckoffClass:
    class_id: int
    n_orbit: int
    n_total: int
    members: Tuple[Tuple[str, ...], ...]

    @property
    def representative(self) -> Tuple[str, ...]:
        return self.members[0]

@dataclass(frozen=True)
class EdgeVar:

    q: int
    kind: str
    i: int
    j: int
    voltage: Voltage

    @property
    def legacy_tuple(self) -> Tuple[str, int, int, Voltage]:
        return (self.kind, self.i, self.j, self.voltage)

@dataclass(frozen=True)
class SymOp:
    matrix: SymMatrix
    shift: Voltage

@dataclass(frozen=True)
class OrbitVar:

    q: int
    edges: Tuple[EdgeVar, ...]
    degree_contrib: Tuple[float, ...]
    rank: int

    @property
    def representative(self) -> EdgeVar:
        return self.edges[0]

@dataclass(frozen=True)
class SlackVar:
    q: int
    name: str
    power: int

@dataclass(frozen=True)
class AndVar:
    q: int
    x: int
    y: int

class FullHamiltonian:

    DEFAULT_WEIGHTS = {
        "degree": 10.0,
        "connectivity": 6.0,
        "dimension": 4.0,
        "auxiliary": 15.0,
    }

    def __init__(
        self,
        N: int,
        N_c: Sequence[int] | int,
        translations: Optional[Iterable[Sequence[float]]] = None,
        space_group: Optional[int | str] = None,
        wyckoff: Optional[Sequence[str]] = None,
        wyckoff_class: Optional[int] = None,
        dimension: Optional[str] = None,
        weights: Optional[Mapping[str, float]] = None,
        seed: Optional[int] = None,
        use_connectivity: bool = True,
        dimension_pair_certificates: bool = False,
    ):
        self.N = int(N)
        if self.N <= 0:
            raise ValueError("N must be positive.")

        if isinstance(N_c, (list, tuple, np.ndarray)):
            self.N_c = [int(c) for c in N_c]
        else:
            self.N_c = [int(N_c)] * self.N
        if len(self.N_c) != self.N:
            raise ValueError(f"N_c must contain {self.N} entries.")

        requested_dim: Optional[int] = None
        if dimension is not None:
            key = str(dimension).strip().lower()
            if key not in _DIMENSION_KEYWORDS:
                raise ValueError("dimension must be '2d' or '3d'.")
            requested_dim = _DIMENSION_KEYWORDS[key]

        if translations is None:
            self.translations = [
                self._as_voltage(v)
                for v in DEFAULT_TRANSLATIONS[requested_dim if requested_dim else 2]
            ]
        else:
            self.translations = [self._as_voltage(v) for v in translations]
            if not self.translations:
                raise ValueError("translations must contain at least one voltage vector.")
            if requested_dim is not None and len(self.translations[0]) != requested_dim:
                raise ValueError(
                    f"dimension='{dimension}' conflicts with explicit translations of "
                    f"dimension {len(self.translations[0])}."
                )

        self.dimension = len(self.translations[0])
        if self.dimension not in (2, 3):
            raise ValueError("Orbit-mode H_dimension currently supports 2D or 3D translations.")
        if any(len(v) != self.dimension for v in self.translations):
            raise ValueError("All translation vectors must have the same dimension.")

        self.space_group = self._normalise_space_group(space_group)
        self.resolved_wyckoff: List[str] = []
        self.resolved_wyckoff_class: Optional[int] = None
        self._wyckoff_classes: Optional[List[WyckoffClass]] = None

        self.raw_symmetry_op_count: int = 0
        self.unique_symmetry_op_count: int = 0
        self.node_mapping_cache_size: int = 0
        self.edge_mapping_attempt_count: int = 0

        self.use_connectivity = bool(use_connectivity)
        self.dimension_pair_certificates = bool(dimension_pair_certificates)
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if weights:
            self.weights.update({k: float(v) for k, v in weights.items()})

        self.rng = np.random.default_rng(seed)

        self.V = self.translations
        self.V_pos = self._positive_voltage_representatives(self.V)

        if wyckoff is not None and wyckoff_class is not None:
            raise ValueError("Provide either wyckoff or wyckoff_class, not both.")

        if wyckoff is not None:
            self.requested_wyckoff: Optional[List[str]] = list(wyckoff)
        else:
            classes = self._classify_wyckoff_classes()
            if not classes:
                raise ValueError(
                    f"No valid Wyckoff combination exists for N={self.N}, "
                    f"N_c={self.N_c} in SG {self.space_group} with "
                    f"{self.dimension}D translations."
                )
            if wyckoff_class is None:
                chosen = min(
                    classes,
                    key=lambda c: (c.n_total, -len(c.members), c.class_id),
                )
            else:
                idx = int(wyckoff_class)
                if idx < 0 or idx >= len(classes):
                    raise ValueError(
                        f"wyckoff_class={idx} out of range; "
                        f"{len(classes)} classes exist (0..{len(classes) - 1})."
                    )
                chosen = classes[idx]
            self.requested_wyckoff = list(chosen.representative)
            self.resolved_wyckoff_class = chosen.class_id
            self._wyckoff_classes = classes

        self.node_symmetry_map: Dict[Tuple[int, int], Tuple[int, Voltage]] = {}

        self.legacy_edge_vars: List[EdgeVar] = []
        self.edge_vars = self.legacy_edge_vars
        self.legacy_edge_by_key: Dict[Tuple[str, int, int, Voltage], EdgeVar] = {}
        self.orbit_vars: List[OrbitVar] = []
        self.qubit_to_edge: Dict[int, Tuple[str, int, int, Voltage]] = {}
        self.qubit_to_edges: Dict[int, Tuple[Tuple[str, int, int, Voltage], ...]] = {}
        self.connectivity_constraints: List[Tuple[List[int], List[SlackVar]]] = []
        self.dimension_certificates: List[int] = []
        self.dimension_slacks: List[SlackVar] = []
        self.and_vars: List[AndVar] = []
        self.variable_names: List[str] = []

        self.node_positions, self.symmetry_ops = self._resolve_node_positions_and_ops()
        self._precompute_node_symmetry_map()
        self._build_legacy_edge_catalog()
        self._build_orbit_catalog()
        self._build_auxiliary_variables()

        self.N_orbit = len(self.orbit_vars)
        self.N_total = len(self.variable_names)
        self.offset = 0.0
        self.h = np.zeros(self.N_total, dtype=float)
        self.J: Dict[QuboKey, float] = {}
        self.compile_qubo()

        self.min_cost = float("inf")
        self.result_tuples: List[Tuple[int, ...]] = []
        self.result_bitstrings: List[List[int]] = []
        self.time_elapsed = 0.0
        self.search_complete = False

    @property
    def wyckoff_class(self) -> List[WyckoffClass]:
        if self._wyckoff_classes is None:
            self._wyckoff_classes = self._classify_wyckoff_classes()
        return self._wyckoff_classes

    def print_wyckoff_classes(self) -> None:
        classes = self.wyckoff_class
        print(
            f"SG {self.space_group}, N={self.N}, N_c={self.N_c}, "
            f"dim={self.dimension}D  ->  {len(classes)} equivalence classes"
        )
        for wc in classes:
            marker = "  <- selected" if wc.class_id == self.resolved_wyckoff_class else ""
            print(
                f"[Class {wc.class_id}]  N_orbit={wc.n_orbit}, "
                f"N_total={wc.n_total}, members={len(wc.members)}{marker}"
            )
            print(f"  representative: {'+'.join(wc.representative)}")
            for m in wc.members[1:]:
                print(f"                  {'+'.join(m)}")

    @classmethod
    def for_all_classes(
        cls,
        N: int,
        N_c: Sequence[int] | int,
        space_group: int | str,
        translations: Optional[Iterable[Sequence[float]]] = None,
        dimension: Optional[str] = None,
        **kwargs,
    ) -> Dict[int, "FullHamiltonian"]:
        probe = cls(
            N=N, N_c=N_c, space_group=space_group,
            translations=translations, dimension=dimension, **kwargs,
        )
        solvers: Dict[int, FullHamiltonian] = {}
        for wc in probe.wyckoff_class:
            if wc.class_id == probe.resolved_wyckoff_class:
                solvers[wc.class_id] = probe
            else:
                solvers[wc.class_id] = cls(
                    N=N, N_c=N_c, space_group=space_group,
                    translations=translations, dimension=dimension,
                    wyckoff_class=wc.class_id, **kwargs,
                )
        return solvers

    def _classification_cache_key(self) -> Tuple:
        return (
            self.space_group,
            self.N,
            tuple(self.N_c),
            tuple(self.translations),
            tuple(sorted(self.weights.items())),
            self.use_connectivity,
            self.dimension_pair_certificates,
        )

    def _classify_wyckoff_classes(self) -> List[WyckoffClass]:
        key = self._classification_cache_key()
        if key in _WYCKOFF_CLASS_CACHE:
            return _WYCKOFF_CLASS_CACHE[key]

        if not isinstance(self.space_group, int):
            raise ValueError("space_group must resolve to an integer for classification.")
        from pyxtal.symmetry import Group

        wps = sorted(
            Group(int(self.space_group), dim=3).Wyckoff_positions,
            key=lambda wp: (int(wp.multiplicity), str(wp.letter)),
        )

        member_lists: Dict[Tuple, List[Tuple[str, ...]]] = {}
        fp_order: List[Tuple] = []

        for combo in self._enumerate_ordered_combos(wps):
            labels = tuple(f"{wp.multiplicity}{wp.letter}" for wp in combo)
            try:
                fh = FullHamiltonian(
                    N=self.N,
                    N_c=list(self.N_c),
                    translations=self.translations,
                    space_group=self.space_group,
                    wyckoff=list(labels),
                    weights=self.weights,
                    use_connectivity=self.use_connectivity,
                    dimension_pair_certificates=self.dimension_pair_certificates,
                )
            except ValueError:
                continue
            fp = fh._fingerprint()
            if fp not in member_lists:
                member_lists[fp] = []
                fp_order.append(fp)
            member_lists[fp].append(labels)

        classes = [
            WyckoffClass(
                class_id=k,
                n_orbit=fp[0],
                n_total=fp[1],
                members=tuple(member_lists[fp]),
            )
            for k, fp in enumerate(fp_order)
        ]
        _WYCKOFF_CLASS_CACHE[key] = classes
        return classes

    def _enumerate_ordered_combos(self, wps) -> List[list]:
        subsets: List[list] = []

        def search(start: int, current: list, total: int) -> None:
            if total == self.N:
                subsets.append(list(current))
                return
            if total > self.N:
                return
            for idx in range(start, len(wps)):
                m = int(wps[idx].multiplicity)
                if total + m <= self.N:
                    current.append(wps[idx])
                    search(idx + 1, current, total + m)
                    current.pop()

        search(0, [], 0)

        ordered: List[list] = []
        uniform_nc = len(set(self.N_c)) == 1
        for subset in subsets:
            if uniform_nc:
                ordered.append(list(subset))
                continue
            seen_assignments: set[frozenset] = set()
            for perm in itertools.permutations(subset):
                chunks = self._nc_chunks_for_ordering(perm)
                if chunks is None:
                    continue
                key = frozenset(
                    (int(wp.multiplicity), str(wp.letter), c)
                    for wp, c in zip(perm, chunks)
                )
                if key in seen_assignments:
                    continue
                seen_assignments.add(key)
                ordered.append(list(perm))
        return ordered

    def _nc_chunks_for_ordering(self, combo) -> Optional[List[int]]:
        chunks: List[int] = []
        idx = 0
        for wp in combo:
            m = int(wp.multiplicity)
            chunk = self.N_c[idx: idx + m]
            if len(chunk) != m or len(set(chunk)) != 1:
                return None
            chunks.append(chunk[0])
            idx += m
        return chunks

    def _fingerprint(self, ndigits: int = 6) -> Tuple:
        orbit_sig = tuple(sorted(
            (
                len(o.edges),
                o.rank,
                tuple(sorted(round(d, 3) for d in o.degree_contrib)),
            )
            for o in self.orbit_vars
        ))
        h_sig = tuple(sorted(round(float(v), ndigits) for v in self.h))
        J_sig = tuple(sorted(round(float(v), ndigits) for v in self.J.values()))
        return (
            self.N_orbit,
            self.N_total,
            orbit_sig,
            h_sig,
            J_sig,
            round(float(self.offset), ndigits),
        )

    @staticmethod
    def _as_voltage(v: Sequence[float]) -> Voltage:
        return tuple(float(x) for x in v)

    @staticmethod
    def _is_zero(v: Sequence[float], tol: float = 1e-12) -> bool:
        return all(abs(x) <= tol for x in v)

    @staticmethod
    def _neg_voltage(v: Voltage) -> Voltage:
        return tuple(-x for x in v)

    @staticmethod
    def _normalise_space_group(space_group: Optional[int | str]) -> Optional[int | str]:
        if space_group is None:
            return None
        if isinstance(space_group, (int, np.integer)):
            return int(space_group)
        text = str(space_group).strip()
        aliases = {
            "pmmm": 47,
            "p4/mmm": 123,
            "p4/mbm": 127,
            "p6/mmm": 191,
        }
        return aliases.get(text.lower(), text)

    def _positive_voltage_representatives(self, voltages: Sequence[Voltage]) -> List[Voltage]:
        representatives: List[Voltage] = []
        seen: set[Voltage] = set()
        for v in voltages:
            if self._is_zero(v):
                continue
            inv_v = self._neg_voltage(v)
            if v not in seen:
                representatives.append(v)
                seen.add(v)
                seen.add(inv_v)
        return representatives

    def _resolve_node_positions_and_ops(self) -> Tuple[List[Voltage], List[SymOp]]:
        return self._resolve_with_pyxtal()

    def _resolve_with_pyxtal(self) -> Tuple[List[Voltage], List[SymOp]]:
        if self.space_group is None or not isinstance(self.space_group, int):
            raise ValueError("space_group must be provided as an integer space-group number.")
        try:
            from pyxtal.symmetry import Group  # type: ignore
        except Exception as exc:
            raise ImportError(
                "pyxtal is required for orbit-variable FullHamiltonian. "
                "Install pyxtal in the active Python environment."
            ) from exc

        group = Group(int(self.space_group), dim=3)
        combo = self._resolve_pyxtal_wyckoff_combo(group.Wyckoff_positions)

        self.resolved_wyckoff = [f"{wp.multiplicity}{wp.letter}" for wp in combo]
        reduced_values = [0.18301, 0.31699, 0.27183]
        positions: List[Voltage] = []
        for wp_idx, wp in enumerate(combo):
            op0 = wp.ops[0]
            rm = np.array(op0.rotation_matrix, dtype=float)
            n_dof = int(round(np.linalg.matrix_rank(rm)))
            free_cols = [j for j in range(3) if np.any(np.abs(rm[:, j]) > 1e-10)][:n_dof]
            xyz = np.zeros(3, dtype=float)
            for local_idx, col in enumerate(free_cols):
                xyz[col] = reduced_values[(wp_idx + local_idx) % len(reduced_values)]
            for op in wp.ops:
                p = np.asarray(op.operate(xyz), dtype=float)
                positions.append(tuple((p[: self.dimension] - np.floor(p[: self.dimension])).tolist()))

        if len(positions) != self.N:
            raise ValueError(
                f"Resolved Wyckoff sector {self.resolved_wyckoff} expands to "
                f"{len(positions)} nodes, expected N={self.N}."
            )

        collision = self._projection_collision_pair(positions)
        if collision is not None:
            raise ValueError(
                f"Wyckoff sector {self.resolved_wyckoff} yields coincident node "
                f"positions after projection to {self.dimension}D "
                f"(nodes {collision[0]} and {collision[1]}); this combo is invalid "
                f"for the given translation dimension."
            )

        ops: List[SymOp] = []
        seen_ops: set[Tuple[SymMatrix, Voltage]] = set()
        group_ops = list(getattr(group, "ops", None) or group.Wyckoff_positions[0].ops)
        self.raw_symmetry_op_count = len(group_ops)
        for op in group_ops:
            rot = np.array(op.rotation_matrix, dtype=float)
            trans = np.array(op.translation_vector, dtype=float)
            matrix = tuple(
                tuple(int(round(rot[row, col])) for col in range(self.dimension))
                for row in range(self.dimension)
            )
            shift = self._canonical_fractional_shift(trans[: self.dimension])
            key = (matrix, shift)
            if key in seen_ops:
                continue
            seen_ops.add(key)
            ops.append(SymOp(matrix=matrix, shift=shift))
        if not ops:
            raise ValueError(f"No symmetry operations were available from pyxtal for SG {self.space_group}.")
        self.unique_symmetry_op_count = len(ops)
        return positions, ops

    @staticmethod
    def _projection_collision_pair(
        positions: Sequence[Voltage], tol: float = 1e-6
    ) -> Optional[Tuple[int, int]]:
        n = len(positions)
        d = len(positions[0]) if n else 0
        for i in range(n):
            for j in range(i + 1, n):
                delta = [positions[i][k] - positions[j][k] for k in range(d)]
                if all(abs(x - round(x)) < tol for x in delta):
                    return (i, j)
        return None

    @staticmethod
    def _canonical_fractional_shift(shift: Sequence[float]) -> Voltage:
        result = []
        for x in shift:
            y = float(x) - math.floor(float(x))
            if abs(y - 1.0) < 1e-10 or abs(y) < 1e-10:
                y = 0.0
            result.append(round(y, 10))
        return tuple(result)

    def _resolve_pyxtal_wyckoff_combo(self, wps):
        if self.requested_wyckoff is None:
            raise ValueError(
                "Internal error: requested_wyckoff must be resolved before "
                "symmetry resolution (explicit label, wyckoff_class, or default class)."
            )
        sorted_wps = sorted(wps, key=lambda wp: (int(wp.multiplicity), str(wp.letter)))
        combo = []
        for label in self.requested_wyckoff:
            label_str = str(label).strip()
            letter = label_str[-1]
            mult_str = label_str[:-1]
            if not mult_str.isdigit():
                raise ValueError(
                    f"Wyckoff label '{label}' is not of the form '<multiplicity><letter>' "
                    f"(e.g. '8A', '2c')."
                )
            requested_mult = int(mult_str)
            match = next(
                (
                    wp for wp in sorted_wps
                    if int(wp.multiplicity) == requested_mult and str(wp.letter) == letter
                ),
                None,
            )
            if match is None:
                match = next(
                    (
                        wp for wp in sorted_wps
                        if int(wp.multiplicity) == requested_mult
                        and str(wp.letter).lower() == letter.lower()
                    ),
                    None,
                )
            if match is None:
                raise ValueError(f"Wyckoff position '{label}' not found in SG {self.space_group}.")
            combo.append(match)
        if sum(int(wp.multiplicity) for wp in combo) != self.N:
            raise ValueError("Selected Wyckoff multiplicities must sum to N.")
        self._validate_positional_nc(combo)
        return combo

    def _validate_positional_nc(self, combo) -> None:
        idx = 0
        for wp in combo:
            m = int(wp.multiplicity)
            chunk = self.N_c[idx: idx + m]
            if len(chunk) != m or len(set(chunk)) != 1:
                raise ValueError(
                    f"Positional N_c {self.N_c} is incompatible with Wyckoff blocks "
                    f"{[f'{w.multiplicity}{w.letter}' for w in combo]}: all nodes "
                    f"within one Wyckoff position must share one coordination number."
                )
            idx += m

    def _precompute_node_symmetry_map(self) -> None:
        self.node_symmetry_map.clear()
        for op_idx, op in enumerate(self.symmetry_ops):
            for node_idx in range(self.N):
                result = self._map_node(node_idx, op)
                self.node_symmetry_map[(op_idx, node_idx)] = result
        self.node_mapping_cache_size = len(self.node_symmetry_map)

    def _map_node(self, node_idx: int, op: SymOp) -> Tuple[int, Voltage]:

        p = self.node_positions[node_idx]
        q_coord = tuple(
            sum(op.matrix[row][col] * p[col] for col in range(self.dimension)) + op.shift[row]
            for row in range(self.dimension)
        )
        for idx, candidate in enumerate(self.node_positions):
            delta = tuple(q_coord[k] - candidate[k] for k in range(self.dimension))
            lattice_shift = tuple(float(round(x)) for x in delta)
            if all(abs(delta[k] - lattice_shift[k]) < 1e-7 for k in range(self.dimension)):
                return idx, lattice_shift
        raise ValueError(
            f"Symmetry operation maps node {node_idx} outside the resolved Wyckoff orbit. "
            "Provide an explicit wyckoff sector or install pyxtal for exact operations."
        )

    def _map_edge(self, edge: EdgeVar, op: SymOp) -> Optional[Tuple[str, int, int, Voltage]]:
        mapped_i, shift_i = self._map_node(edge.i, op)
        mapped_j, shift_j = self._map_node(edge.j, op)
        rv = self._apply_matrix(op.matrix, edge.voltage)
        mapped_voltage = tuple(rv[k] + shift_j[k] - shift_i[k] for k in range(self.dimension))
        return self._canonical_edge(edge.kind, mapped_i, mapped_j, mapped_voltage)

    def _build_legacy_edge_catalog(self) -> None:
        self.legacy_edge_vars.clear()
        self.legacy_edge_by_key.clear()
        q = 0
        for i in range(self.N):
            for j in range(i + 1, self.N):
                for v in self.V:
                    edge = EdgeVar(q=q, kind="inter", i=i, j=j, voltage=v)
                    self.legacy_edge_vars.append(edge)
                    self.legacy_edge_by_key[edge.legacy_tuple] = edge
                    q += 1
        for i in range(self.N):
            for v in self.V_pos:
                edge = EdgeVar(q=q, kind="self", i=i, j=i, voltage=v)
                self.legacy_edge_vars.append(edge)
                self.legacy_edge_by_key[edge.legacy_tuple] = edge
                q += 1

    def _build_orbit_catalog(self) -> None:

        self.orbit_vars.clear()
        self.qubit_to_edge.clear()
        self.qubit_to_edges.clear()
        self.variable_names.clear()
        self.edge_mapping_attempt_count = 0

        seen_edges: set[int] = set()

        for seed_edge in self.legacy_edge_vars:
            if seed_edge.q in seen_edges:
                continue

            seen_edges.add(seed_edge.q)
            member_keys: Dict[Tuple[str, int, int, Voltage], EdgeVar] = {}

            for op_idx, op in enumerate(self.symmetry_ops):
                self.edge_mapping_attempt_count += 1

                mapped_i, shift_i = self.node_symmetry_map[(op_idx, seed_edge.i)]
                mapped_j, shift_j = self.node_symmetry_map[(op_idx, seed_edge.j)]
                rv = self._apply_matrix(op.matrix, seed_edge.voltage)
                mapped_voltage = tuple(
                    rv[k] + shift_j[k] - shift_i[k] for k in range(self.dimension)
                )
                key = self._canonical_edge_unbounded(
                    seed_edge.kind, mapped_i, mapped_j, mapped_voltage
                )
                if key is None or key in member_keys:
                    continue

                target = self.legacy_edge_by_key.get(key)
                if target is not None:
                    member_keys[key] = target
                    seen_edges.add(target.q)
                else:
                    member_keys[key] = EdgeVar(
                        q=-1, kind=key[0], i=key[1], j=key[2], voltage=key[3]
                    )

            orbit_members = list(member_keys.values())

            orbit_members.sort(key=lambda e: (e.q < 0, e.q, e.i, e.j, e.voltage))

            orbit_q = len(self.orbit_vars)
            degree = self._orbit_degree_contrib(orbit_members)
            rank = self._voltage_rank(
                [e.voltage for e in orbit_members if not self._is_zero(e.voltage)]
            )
            orbit = OrbitVar(q=orbit_q, edges=tuple(orbit_members), degree_contrib=degree, rank=rank)
            self.orbit_vars.append(orbit)
            self.qubit_to_edge[orbit_q] = orbit.representative.legacy_tuple
            self.qubit_to_edges[orbit_q] = tuple(e.legacy_tuple for e in orbit_members)
            self.variable_names.append(f"orbit_{orbit_q}")

    def _apply_matrix(self, matrix: SymMatrix, v: Voltage) -> Voltage:
        return tuple(
            float(sum(matrix[row][col] * v[col] for col in range(self.dimension)))
            for row in range(self.dimension)
        )

    def _canonical_edge(self, kind: str, i: int, j: int, voltage: Sequence[float]) -> Optional[Tuple[str, int, int, Voltage]]:

        v = self._canonical_voltage(voltage)
        if kind == "self":
            if i != j:
                return None
            if self._is_zero(v):
                return None
            if v in self.V_pos:
                return ("self", i, i, v)
            inv = self._neg_voltage(v)
            if inv in self.V_pos:
                return ("self", i, i, inv)
            return None

        if i == j:
            return None
        if i < j:
            return ("inter", i, j, v) if v in self.V else None
        inv = self._neg_voltage(v)
        return ("inter", j, i, inv) if inv in self.V else None

    def _canonical_edge_unbounded(self, kind: str, i: int, j: int, voltage: Sequence[float]) -> Optional[Tuple[str, int, int, Voltage]]:

        v = self._canonical_voltage(voltage)
        if kind == "self":
            if i != j or self._is_zero(v):
                return None
            for x in v:
                if x > 0:
                    return ("self", i, i, v)
                if x < 0:
                    return ("self", i, i, self._neg_voltage(v))
            return None
        if i == j:
            return None
        if i < j:
            return ("inter", i, j, v)
        return ("inter", j, i, self._neg_voltage(v))

    @staticmethod
    def _canonical_voltage(voltage: Sequence[float]) -> Voltage:
        result = []
        for x in voltage:
            rounded = round(float(x))
            result.append(float(rounded) if abs(float(x) - rounded) < 1e-8 else float(x))
        return tuple(result)

    def _orbit_degree_contrib(self, edges: Sequence[EdgeVar]) -> Tuple[float, ...]:
        degree = np.zeros(self.N, dtype=float)
        for edge in edges:
            if edge.kind == "inter":
                degree[edge.i] += 1.0
                degree[edge.j] += 1.0
            else:
                degree[edge.i] += 2.0
        return tuple(float(x) for x in degree)

    def _voltage_rank(self, voltages: Sequence[Voltage]) -> int:
        nonzero = [v for v in voltages if not self._is_zero(v)]
        if not nonzero:
            return 0
        matrix = np.asarray(nonzero, dtype=float)
        return int(np.linalg.matrix_rank(matrix, tol=1e-10))

    def _build_auxiliary_variables(self) -> None:
        if self.use_connectivity:
            self._build_connectivity_variables()
        self._build_dimension_variables()

    def _build_connectivity_variables(self) -> None:
        self.connectivity_constraints.clear()
        for cut in self._unique_cuts():
            crossing = [
                orbit.q
                for orbit in self.orbit_vars
                if self._orbit_crosses_cut(orbit, cut)
            ]
            if not crossing:
                self.connectivity_constraints.append(([], []))
                continue
            slack_bits = self._allocate_slack_bits(f"conn_{len(self.connectivity_constraints)}", len(crossing))
            self.connectivity_constraints.append((crossing, slack_bits))

    def _unique_cuts(self) -> List[set[int]]:
        if self.N <= 1:
            return []
        nodes = set(range(self.N))
        cuts: List[set[int]] = []
        for mask in range(1, 2 ** self.N - 1):
            subset = {idx for idx in range(self.N) if (mask >> idx) & 1}
            complement = nodes - subset
            if len(subset) > len(complement):
                continue
            if len(subset) == len(complement) and min(subset) > min(complement):
                continue
            cuts.append(subset)
        return cuts

    @staticmethod
    def _orbit_crosses_cut(orbit: OrbitVar, cut: set[int]) -> bool:
        for edge in orbit.edges:
            if edge.kind == "inter" and ((edge.i in cut) != (edge.j in cut)):
                return True
        return False

    def _allocate_slack_bits(self, name: str, max_count: int) -> List[SlackVar]:
        n_bits = int(math.ceil(math.log2(max_count))) if max_count > 1 else 0
        bits: List[SlackVar] = []
        for bit in range(n_bits):
            q = len(self.variable_names)
            slack = SlackVar(q=q, name=name, power=2 ** bit)
            bits.append(slack)
            self.variable_names.append(f"{name}_slack_{bit}")
        return bits

    def _build_dimension_variables(self) -> None:

        self.dimension_certificates.clear()
        self.dimension_slacks.clear()
        self.and_vars.clear()

        single_cert_orbits = [
            orbit for orbit in self.orbit_vars
            if orbit.rank >= self.dimension
        ]
        self.dimension_certificates.extend(orbit.q for orbit in single_cert_orbits)

        build_pairs = self.dimension_pair_certificates or not single_cert_orbits

        if build_pairs:

            low_rank_orbits = [
                orbit for orbit in self.orbit_vars
                if orbit.rank < self.dimension
            ]

            for a_idx, orbit_a in enumerate(low_rank_orbits):
                for orbit_b in low_rank_orbits[a_idx + 1:]:

                    if orbit_a.rank + orbit_b.rank < self.dimension:
                        continue

                    if self._combined_orbit_rank(orbit_a, orbit_b) < self.dimension:
                        continue

                    q = len(self.variable_names)
                    and_var = AndVar(q=q, x=orbit_a.q, y=orbit_b.q)
                    self.and_vars.append(and_var)
                    self.variable_names.append(
                        f"dim_and_{orbit_a.q}_{orbit_b.q}"
                    )
                    self.dimension_certificates.append(q)

        if self.dimension_certificates:
            self.dimension_slacks = self._allocate_slack_bits(
                "dimension", len(self.dimension_certificates)
            )

    def _combined_orbit_rank(self, orbit_a: OrbitVar, orbit_b: OrbitVar) -> int:
        voltages = [
            edge.voltage
            for edge in itertools.chain(orbit_a.edges, orbit_b.edges)
            if not self._is_zero(edge.voltage)
        ]
        return self._voltage_rank(voltages)

    def compile_qubo(self) -> Tuple[float, np.ndarray, Dict[QuboKey, float]]:
        self.offset = 0.0
        self.h = np.zeros(self.N_total, dtype=float)
        J_accum: DefaultDict[QuboKey, float] = defaultdict(float)

        def add_linear(q: int, coeff: float) -> None:
            self.h[q] += coeff

        def add_quadratic(q: int, r: int, coeff: float) -> None:
            if q == r:
                add_linear(q, coeff)
                return
            key = (q, r) if q < r else (r, q)
            J_accum[key] += coeff

        def add_square(coeffs: Mapping[int, float], target: float, weight: float) -> None:
            self.offset += weight * target * target
            items = [(q, a) for q, a in coeffs.items() if abs(a) > 1e-12]
            for q, a_q in items:
                add_linear(q, weight * (a_q * a_q - 2.0 * target * a_q))
            for idx, (q, a_q) in enumerate(items):
                for r, a_r in items[idx + 1:]:
                    add_quadratic(q, r, weight * 2.0 * a_q * a_r)

        def add_and_constraint(and_var: AndVar, weight: float) -> None:

            add_quadratic(and_var.x, and_var.y, weight)
            add_quadratic(and_var.x, and_var.q, -2.0 * weight)
            add_quadratic(and_var.y, and_var.q, -2.0 * weight)
            add_linear(and_var.q, 3.0 * weight)

        for node in range(self.N):
            coeffs = {
                orbit.q: orbit.degree_contrib[node]
                for orbit in self.orbit_vars
                if abs(orbit.degree_contrib[node]) > 1e-12
            }
            add_square(coeffs, target=float(self.N_c[node]), weight=self.weights["degree"])

        if self.use_connectivity:
            for crossing, slack_bits in self.connectivity_constraints:
                coeffs: Dict[int, float] = {q: 1.0 for q in crossing}
                for bit in slack_bits:
                    coeffs[bit.q] = coeffs.get(bit.q, 0.0) - float(bit.power)
                add_square(coeffs, target=1.0, weight=self.weights["connectivity"])

        for and_var in self.and_vars:
            add_and_constraint(and_var, weight=self.weights["auxiliary"])

        if self.dimension_certificates:
            coeffs = {q: 1.0 for q in self.dimension_certificates}
            for bit in self.dimension_slacks:
                coeffs[bit.q] = coeffs.get(bit.q, 0.0) - float(bit.power)
            add_square(coeffs, target=1.0, weight=self.weights["dimension"])
        else:
            self.offset += self.weights["dimension"]

        self.J = {key: value for key, value in J_accum.items() if abs(value) > 1e-12}
        return self.offset, self.h.copy(), dict(self.J)

    def qubo_dict(self) -> Dict[QuboKey, float]:
        qubo: Dict[QuboKey, float] = {(q, q): float(v) for q, v in enumerate(self.h)}
        qubo.update(self.J)
        return qubo

    def _parse_state_vector(self, state_tuple: Sequence[int]) -> List[Tuple[str, int, int, Voltage]]:
        if len(state_tuple) != self.N_total:
            raise ValueError(f"Expected bitstring of length {self.N_total}, got {len(state_tuple)}.")
        active: List[Tuple[str, int, int, Voltage]] = []
        for orbit in self.orbit_vars:
            if int(state_tuple[orbit.q]) == 1:
                active.extend(edge.legacy_tuple for edge in orbit.edges)
        return active

    def active_edge_vars(self, state_tuple: Sequence[int]) -> List[EdgeVar]:
        if len(state_tuple) != self.N_total:
            raise ValueError(f"Expected bitstring of length {self.N_total}, got {len(state_tuple)}.")
        active: List[EdgeVar] = []
        for orbit in self.orbit_vars:
            if int(state_tuple[orbit.q]) == 1:
                active.extend(orbit.edges)
        return active

    def cost_from_bit(self, bitstring: Sequence[int], verbose: bool = False) -> float:
        if len(bitstring) != self.N_total:
            raise ValueError(f"Expected bitstring of length {self.N_total}, got {len(bitstring)}.")
        x = np.asarray(bitstring, dtype=int)
        if np.any((x != 0) & (x != 1)):
            raise ValueError("bitstring must contain only 0/1 values.")

        linear = float(np.dot(self.h, x))
        quadratic = sum(coeff * x[q] * x[r] for (q, r), coeff in self.J.items())
        total_cost = self.offset + linear + quadratic

        if verbose:
            breakdown = self.energy_breakdown(bitstring)
            print("\n--- Orbit-QUBO Cost Breakdown ---")
            for name, value in breakdown.items():
                print(f"{name:>14}: {value: .3f}")
            print("-" * 43)
            print(f"{'total':>14}: {total_cost: .3f}\n")

        return float(total_cost)

    def energy_breakdown(self, bitstring: Sequence[int]) -> Dict[str, float]:
        x = np.asarray(bitstring, dtype=int)

        degrees = np.zeros(self.N, dtype=float)
        for orbit in self.orbit_vars:
            if x[orbit.q]:
                degrees += np.asarray(orbit.degree_contrib, dtype=float)
        degree = self.weights["degree"] * float(np.sum((degrees - self.N_c) ** 2))

        connectivity = 0.0
        if self.use_connectivity:
            for crossing, slack_bits in self.connectivity_constraints:
                value = sum(float(x[q]) for q in crossing)
                value -= sum(float(bit.power) * float(x[bit.q]) for bit in slack_bits)
                connectivity += self.weights["connectivity"] * (value - 1.0) ** 2

        auxiliary = 0.0
        for and_var in self.and_vars:
            auxiliary += self.weights["auxiliary"] * (
                x[and_var.x] * x[and_var.y]
                - 2 * x[and_var.x] * x[and_var.q]
                - 2 * x[and_var.y] * x[and_var.q]
                + 3 * x[and_var.q]
            )

        if self.dimension_certificates:
            value = sum(float(x[q]) for q in self.dimension_certificates)
            value -= sum(float(bit.power) * float(x[bit.q]) for bit in self.dimension_slacks)
            dimension = self.weights["dimension"] * (value - 1.0) ** 2
        else:
            dimension = self.weights["dimension"]

        return {
            "degree": degree,
            "connectivity": connectivity,
            "dimension": dimension,
            "auxiliary": auxiliary,
        }

    def orbit_bitstring_from_legacy(
        self,
        legacy_bitstring: Sequence[int],
        *,
        strict: bool = True,
    ) -> List[int]:

        if len(legacy_bitstring) != len(self.legacy_edge_vars):
            raise ValueError(
                f"Expected legacy bitstring of length {len(self.legacy_edge_vars)}, "
                f"got {len(legacy_bitstring)}."
            )
        selected = {edge.q for edge in self.legacy_edge_vars if int(legacy_bitstring[edge.q]) == 1}
        bits = [0] * self.N_total
        for orbit in self.orbit_vars:
            orbit_edges = {edge.q for edge in orbit.edges if edge.q >= 0}
            overlap = selected & orbit_edges
            if overlap:
                if strict and overlap != orbit_edges:
                    raise ValueError(
                        "Legacy bitstring selects only part of a symmetry orbit. "
                        f"Orbit {orbit.q} has edges {sorted(orbit_edges)}, "
                        f"selected {sorted(overlap)}."
                    )
                bits[orbit.q] = 1
        return bits

    def print_optimization_stats(self) -> None:
        E = len(self.legacy_edge_vars)
        G = self.unique_symmetry_op_count
        N = self.N

        old_node = 2 * E * G
        new_node = self.node_mapping_cache_size
        node_pct = (1 - new_node / old_node) * 100 if old_node else 0.0

        old_edge = E * G
        new_edge = self.edge_mapping_attempt_count
        edge_pct = (1 - new_edge / old_edge) * 100 if old_edge else 0.0

        n_virtual = sum(
            1 for orbit in self.orbit_vars for e in orbit.edges if e.q < 0
        )

        print("=" * 55)
        print("  QCTD orbit-catalog optimisation report")
        print("=" * 55)
        print(f"  N nodes              : {N}")
        print(f"  |G| unique sym ops   : {G}  (raw: {self.raw_symmetry_op_count})")
        print(f"  |E_legacy|           : {E}")
        print(f"  Orbit variables      : {len(self.orbit_vars)}")
        print(f"  Out-of-window members: {n_virtual}")
        print("-" * 55)
        print(f"  [OPT-1] _map_node() call count")
        print(f"    Old (per edge-op)  : {old_node}")
        print(f"    New (cache build)  : {new_node}  ({node_pct:.1f}% fewer)")
        print("-" * 55)
        print(f"  [OPT-2] Edge-op evaluations in _build_orbit_catalog")
        print(f"    Old (two-phase)    : {old_edge}  + adjacency dict O(|E|x|G|)")
        print(f"    New (single-pass)  : {new_edge}  full-orbit closure ({edge_pct:.1f}%)")
        print("=" * 55)

    def run(self) -> None:
        print("--- Orbit-Variable QUBO Solver Initialized ---")
        print(f"Nodes (N): {self.N}, Target Coordinations: {self.N_c}")
        print(
            f"Space group: {self.space_group}, Wyckoff: {self.resolved_wyckoff}"
            + (f" (class {self.resolved_wyckoff_class})"
               if self.resolved_wyckoff_class is not None else "")
        )
        print(
            f"Legacy edges: {len(self.legacy_edge_vars)}, "
            f"Orbit qubits: {self.N_orbit}, Total Qubits: {self.N_total}"
        )
        print(f"Total Search Space: {2 ** self.N_total:,} states\n" + "-" * 40)

        if self.N_total > 25:
            print("WARNING: Total qubits > 25. Brute-force search skipped.")
            return

        self._reset_results()
        start_time = time.time()
        for i, state_tuple in enumerate(itertools.product([0, 1], repeat=self.N_total)):
            total_cost = self.cost_from_bit(state_tuple, verbose=False)
            self._record_candidate(state_tuple, total_cost)
            if total_cost == self.min_cost and (i % 100000 == 0 or total_cost == 0):
                print(f"Iteration {i}: Current minimum cost: {self.min_cost:.3f}")

        self._finalize_search(start_time)
        print("\n--- Brute-Force Search Complete ---")
        self._print_search_summary()

    def run_sa(
        self,
        steps: int = 200000,
        T_init: float = 10.0,
        T_final: float = 0.01,
    ) -> None:
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if T_init <= 0.0 or T_final <= 0.0:
            raise ValueError("T_init and T_final must be positive.")

        print("--- Orbit-Variable SA QUBO Solver Initialized ---")
        print(f"Nodes (N): {self.N}, Target Coordinations: {self.N_c}")
        print(
            f"Space group: {self.space_group}, Wyckoff: {self.resolved_wyckoff}"
            + (f" (class {self.resolved_wyckoff_class})"
               if self.resolved_wyckoff_class is not None else "")
        )
        print(
            f"Legacy edges: {len(self.legacy_edge_vars)}, "
            f"Orbit qubits: {self.N_orbit}, Total Qubits: {self.N_total}"
        )
        print(f"Search Space: 2^{self.N_total}. Using {steps} SA steps.\n" + "-" * 40)

        self._reset_results()
        current_state = self.rng.integers(0, 2, size=self.N_total, dtype=int)
        current_cost = self.cost_from_bit(current_state, verbose=False)
        self._record_candidate(tuple(current_state), current_cost)

        log_cooling = np.log(T_final / T_init)
        start_time = time.time()
        for step in range(steps):
            T = T_init * np.exp(log_cooling * step / max(steps - 1, 1))
            flip_idx = int(self.rng.integers(self.N_total))
            new_state = current_state.copy()
            new_state[flip_idx] = 1 - new_state[flip_idx]
            new_cost = self.cost_from_bit(new_state, verbose=False)

            delta = new_cost - current_cost
            if delta <= 0.0 or self.rng.random() < np.exp(-delta / T):
                current_state = new_state
                current_cost = new_cost
                old_min = self.min_cost
                self._record_candidate(tuple(current_state), current_cost)
                if self.min_cost < old_min:
                    print(f"Step {step}: New minimum cost found: {self.min_cost:.3f}")

        self._finalize_search(start_time)
        print("\n--- Simulated Annealing Complete ---")
        self._print_search_summary()

    def run_sa_degree_preserving(self, *args, **kwargs) -> None:
        kwargs.pop("translation_swap_prob", None)
        print("Degree-preserving swaps are not defined for orbit variables; using run_sa instead.")
        self.run_sa(*args, **kwargs)

    def _reset_results(self) -> None:
        self.min_cost = float("inf")
        self.result_tuples = []
        self.result_bitstrings = []
        self.time_elapsed = 0.0
        self.search_complete = False

    def _record_candidate(self, state_tuple: Tuple[int, ...], cost: float) -> None:
        if cost < self.min_cost - 1e-12:
            self.min_cost = cost
            self.result_tuples = [state_tuple]
        elif abs(cost - self.min_cost) <= 1e-12 and state_tuple not in self.result_tuples:
            self.result_tuples.append(state_tuple)

    def _finalize_search(self, start_time: float) -> None:
        self.time_elapsed = time.time() - start_time
        self.search_complete = True
        self.result_bitstrings = [[int(bit) for bit in state] for state in self.result_tuples]

    def _print_search_summary(self) -> None:
        print(f"Time elapsed: {self.time_elapsed:.4f} seconds")
        print(f"Minimum Cost: {self.min_cost:.3f}")
        print(f"Degenerate states found: {len(self.result_tuples)}")
        if self.result_tuples:
            self._pretty_print_solution(self.result_tuples[0])

    @property
    def result(self) -> List[Tuple[int, ...]]:
        return self.result_tuples

    @property
    def bitstring(self) -> List[int]:
        return self.result_bitstrings[0] if self.result_bitstrings else []

    @property
    def all_bitstrings(self) -> List[List[int]]:
        return self.result_bitstrings

    def _pretty_print_solution(self, state_tuple: Sequence[int]) -> None:
        print("\n--- Ground State Solution (Selected Edge Orbits) ---")
        for orbit in self.orbit_vars:
            if int(state_tuple[orbit.q]) != 1:
                continue
            print(f"  Orbit {orbit.q}: rank={orbit.rank}, degree={orbit.degree_contrib}")
            for edge in orbit.edges:
                window_tag = "" if edge.q >= 0 else " [out-of-window]"
                if edge.kind == "inter":
                    print(f"    Edge: Node {edge.i} -> Node {edge.j} with translation {edge.voltage}{window_tag}")
                else:
                    print(f"    Self-Loop: Node {edge.i} -> Node {edge.i} with translation {edge.voltage}{window_tag}")

    def visualize_best_states(self, max_states: Optional[int] = None) -> None:
        import matplotlib.pyplot as plt

        if not self.search_complete:
            print("Please run .run() or .run_sa() first.")
            return
        states = self.result_tuples[:max_states] if max_states else self.result_tuples
        if not states:
            return

        nrows = int(np.ceil(np.sqrt(len(states))))
        ncols = int(np.ceil(len(states) / nrows))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False)
        axes = axes.flatten()

        for idx, state_tuple in enumerate(states):
            self._plot_single_state(axes[idx], state_tuple, f"Ground State #{idx + 1}")
        for idx in range(len(states), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        plt.show()

    def visualize_solution(self, state_tuple: Sequence[int], title: str = "Solution", ax=None) -> None:
        import matplotlib.pyplot as plt

        new_fig = False
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 5))
            new_fig = True
        self._plot_single_state(ax, state_tuple, title)
        if new_fig:
            plt.show()

    def _plot_single_state(self, ax, state_tuple: Sequence[int], title: str) -> None:
        active_edges = self.active_edge_vars(state_tuple)
        dynamic_positions = {0: np.zeros(2, dtype=float)}
        unplaced = set(range(1, self.N))

        placed_in_this_pass = True
        while unplaced and placed_in_this_pass:
            placed_in_this_pass = False
            for edge in active_edges:
                if edge.kind != "inter":
                    continue
                v2 = self._voltage_to_2d(edge.voltage)
                if edge.i in dynamic_positions and edge.j in unplaced:
                    dynamic_positions[edge.j] = dynamic_positions[edge.i] + v2
                    unplaced.remove(edge.j)
                    placed_in_this_pass = True
                elif edge.j in dynamic_positions and edge.i in unplaced:
                    dynamic_positions[edge.i] = dynamic_positions[edge.j] - v2
                    unplaced.remove(edge.i)
                    placed_in_this_pass = True

        for node in list(unplaced):
            dynamic_positions[node] = np.array([node * 2.5, 0.0])

        all_pts = []
        for node_idx, pos in dynamic_positions.items():
            ax.scatter(pos[0], pos[1], s=200, zorder=5)
            ax.text(pos[0], pos[1] + 0.1, f"N{node_idx}", ha="center")
            all_pts.append(pos)

        for edge in active_edges:
            start = dynamic_positions[edge.i]
            end = start + self._voltage_to_2d(edge.voltage)
            all_pts.append(end)
            ax.plot([start[0], end[0]], [start[1], end[1]], "gray", linestyle="--")
            if edge.j in dynamic_positions and not np.allclose(end, dynamic_positions[edge.j]):
                ax.scatter(end[0], end[1], s=50, c="gray", alpha=0.5, zorder=4)

        ax.set_title(title, fontsize=14)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":")
        if all_pts:
            pts = np.asarray(all_pts)
            mi, ma = pts.min(axis=0), pts.max(axis=0)
            ax.set_xlim(mi[0] - 0.5, ma[0] + 0.5)
            ax.set_ylim(mi[1] - 0.5, ma[1] + 0.5)

    @staticmethod
    def _voltage_to_2d(voltage: Voltage) -> np.ndarray:
        if len(voltage) == 1:
            return np.array([voltage[0], 0.0], dtype=float)
        return np.array([voltage[0], voltage[1]], dtype=float)