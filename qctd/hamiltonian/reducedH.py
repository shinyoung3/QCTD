from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .fullH import (
    FullHamiltonian,
    QuboKey,
    WyckoffClass,
    _WYCKOFF_CLASS_CACHE,
)


class ReducedHamiltonian(FullHamiltonian):
    """
    Space-group-aware reduced orbit-variable QUBO for QCTD.

    H_degree and H_dimension are inherited unchanged from FullHamiltonian.
    The exponential family of cut constraints in H_connectivity is replaced
    by a single slack-free equality on intra-cell inter-node edges:

        H_connectivity^red
            = lambda_connectivity * ( sum_alpha C_alpha O_alpha - (N-1) )^2

        C_alpha = |{ e = (i, j, T) in O_alpha : kind = inter, T = T0 }|

    C_alpha is an integer orbit-incidence coefficient (an orbit may contain
    several T0 edges), analogous to D_{i,alpha} and A_{s,alpha}. The condition
    is necessary but not sufficient for an intra-cell spanning tree; decoded
    ground states should be verified with intra_cell_connected().
    """

    # ── Wyckoff classification (probe with the reduced QUBO) ────────────────

    def _classification_cache_key(self) -> Tuple:
        return (type(self).__name__,) + super()._classification_cache_key()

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
                # type(self) so fingerprints reflect the reduced QUBO.
                probe = type(self)(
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
            fp = probe._fingerprint()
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

    # ── Reduced connectivity term ───────────────────────────────────────────

    def _build_auxiliary_variables(self) -> None:
        self.reduced_connectivity_coeffs: Dict[int, float] = {}
        super()._build_auxiliary_variables()

    def _build_connectivity_variables(self) -> None:
        # No cut enumeration and no slack qubits in the reduced model.
        self.connectivity_constraints.clear()
        coeffs: Dict[int, float] = {}
        for orbit in self.orbit_vars:
            count = sum(
                1.0
                for edge in orbit.edges
                if edge.kind == "inter" and self._is_zero(edge.voltage)
            )
            if count > 0.0:
                coeffs[orbit.q] = count
        self.reduced_connectivity_coeffs = coeffs

    @property
    def connectivity_target(self) -> float:
        return float(self.N - 1)

    def compile_qubo(self) -> Tuple[float, np.ndarray, Dict[QuboKey, float]]:
        # Parent compiles H_degree + H_dimension (+ AND penalties); its
        # connectivity loop is a no-op because connectivity_constraints is empty.
        super().compile_qubo()
        if self.use_connectivity:
            self._add_square_inplace(
                self.reduced_connectivity_coeffs,
                target=self.connectivity_target,
                weight=self.weights["connectivity"],
            )
        return self.offset, self.h.copy(), dict(self.J)

    def _add_square_inplace(
        self, coeffs: Dict[int, float], target: float, weight: float
    ) -> None:
        # weight * (sum_q a_q x_q - target)^2 folded into offset / h / J.
        self.offset += weight * target * target
        items = sorted((q, a) for q, a in coeffs.items() if abs(a) > 1e-12)
        for q, a_q in items:
            self.h[q] += weight * (a_q * a_q - 2.0 * target * a_q)
        for idx, (q, a_q) in enumerate(items):
            for r, a_r in items[idx + 1:]:
                key = (q, r)
                value = self.J.get(key, 0.0) + weight * 2.0 * a_q * a_r
                if abs(value) > 1e-12:
                    self.J[key] = value
                else:
                    self.J.pop(key, None)

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def reduced_connectivity_value(self, bitstring: Sequence[int]) -> float:
        """sum_alpha C_alpha x_alpha, i.e. the number of selected T0 inter-node edges."""
        if len(bitstring) != self.N_total:
            raise ValueError(f"Expected bitstring of length {self.N_total}, got {len(bitstring)}.")
        x = np.asarray(bitstring, dtype=int)
        return float(sum(
            coeff * float(x[q]) for q, coeff in self.reduced_connectivity_coeffs.items()
        ))

    def energy_breakdown(self, bitstring: Sequence[int]) -> Dict[str, float]:
        breakdown = super().energy_breakdown(bitstring)
        if self.use_connectivity:
            value = self.reduced_connectivity_value(bitstring)
            breakdown["connectivity"] = (
                self.weights["connectivity"] * (value - self.connectivity_target) ** 2
            )
        return breakdown

    def intra_cell_connected(self, bitstring: Sequence[int]) -> bool:
        """Classical post-check: the C_alpha count is necessary but not
        sufficient for an intra-cell spanning tree when N >= 4."""
        adjacency: Dict[int, set] = {i: set() for i in range(self.N)}
        for edge in self.active_edge_vars(bitstring):
            if edge.kind == "inter" and self._is_zero(edge.voltage):
                adjacency[edge.i].add(edge.j)
                adjacency[edge.j].add(edge.i)
        seen = {0}
        stack = [0]
        while stack:
            node = stack.pop()
            for neighbor in adjacency[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        return len(seen) == self.N


__all__ = ["ReducedHamiltonian"]