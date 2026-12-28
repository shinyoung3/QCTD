from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pyxtal.symmetry import Group
from scipy.optimize import minimize


@dataclass
class WyckoffDOF:

    n_dof: int
    free_input_cols: List[int]
    rotation_matrix: np.ndarray
    translation_vector: np.ndarray
    param_offset: int = field(default=0, compare=False)

    @staticmethod
    def from_wyckoff_position(
        wp,
        dimension: str = "3d",
    ) -> "WyckoffDOF":
        rm = np.array(wp.ops[0].rotation_matrix, dtype=float)
        tv = np.array(wp.ops[0].translation_vector, dtype=float)

        candidate_cols = [0, 1] if dimension == "2d" else [0, 1, 2]
        nonzero_cols = [
            j for j in candidate_cols
            if np.any(np.abs(rm[:, j]) > 1e-10)
        ]
        if nonzero_cols:
            n_dof = int(round(np.linalg.matrix_rank(rm[:, nonzero_cols])))
        else:
            n_dof = 0
        free_input_cols = nonzero_cols[:n_dof]

        return WyckoffDOF(
            n_dof=len(free_input_cols),
            free_input_cols=free_input_cols,
            rotation_matrix=rm,
            translation_vector=tv,
        )

    def reduced_to_full_xyz(self, reduced_params: np.ndarray) -> np.ndarray:
        xyz_full = np.zeros(3, dtype=float)
        for k, col in enumerate(self.free_input_cols):
            xyz_full[col] = float(reduced_params[k])
        return xyz_full

    def bounds(self) -> List[Tuple[float, float]]:
        return [(0.0, 1.0)] * self.n_dof


class WyckoffDOFTable:

    def __init__(
        self,
        combo: list,
        dimension: str = "3d",
    ):
        self.dimension = dimension
        self.dofs: List[WyckoffDOF] = []
        offset = 0
        for wp in combo:
            dof = WyckoffDOF.from_wyckoff_position(
                wp,
                dimension=dimension,
            )
            dof.param_offset = offset
            offset += dof.n_dof
            self.dofs.append(dof)
        self.n_params: int = offset

    def bounds(self) -> List[Tuple[float, float]]:
        result: List[Tuple[float, float]] = []
        for dof in self.dofs:
            result.extend(dof.bounds())
        return result

    def apply(
        self,
        reduced_wp_params: np.ndarray,
        combo: list,
        anchor_assignments: List[dict],
    ) -> None:
        for assign in anchor_assignments:
            wp_idx: int = assign["wp_idx"]
            dof = self.dofs[wp_idx]
            slice_ = reduced_wp_params[
                dof.param_offset: dof.param_offset + dof.n_dof
            ]
            xyz_full = dof.reduced_to_full_xyz(slice_)
            operated = np.asarray(
                assign["wp"].ops[assign["op_idx"]].operate(xyz_full),
                dtype=float,
            )
            if self.dimension == "2d":
                operated[2] = 0.0
            assign["frac"] = _wrap_frac(operated)


class CGDGeometryLoss:
    """Geometry loss for unit-edge CGD embedding.

    The quantum model fixes the periodic connectivity.  Classical
    post-processing varies only the symmetry-allowed Wyckoff parameters and
    independent lattice parameters.  For a trial geometry, every selected
    periodic edge is decoded to a Cartesian length l_e and the objective
    drives those lengths toward a common reference value (1.0 by default).

    L_geom = mean_e[(l_e - l_ref)^2] + P_collision

    The first term simultaneously fixes the arbitrary overall length scale
    and favors a regular unit-edge embedding.  P_collision is implemented as
    a hard penalty for coincident crystallographic nodes.
    """

    def __init__(
        self,
        reference_edge_length: float = 1.0,
        collision_tol: float = 1e-3,
        collision_penalty: float = 1e5,
        min_edge_length: float = 1e-6,
    ):
        self.reference_edge_length = float(reference_edge_length)
        self.collision_tol = float(collision_tol)
        self.collision_penalty = float(collision_penalty)
        self.min_edge_length = float(min_edge_length)

    def __call__(
        self,
        anchor_assignments: List[dict],
        cell_matrix: np.ndarray,
        active_edges: list,
        decode_fn,
    ) -> float:
        collision = self._collision_penalty(anchor_assignments)
        if collision > 0.0:
            return collision

        decoded = decode_fn(
            anchor_assignments, active_edges, cell_matrix, deduplicate=False
        )
        if not decoded:
            return self.collision_penalty

        lengths = np.asarray(
            [edge.cart_length for edge in decoded],
            dtype=float,
        )
        if np.any(~np.isfinite(lengths)):
            return self.collision_penalty
        if np.any(lengths < self.min_edge_length):
            return self.collision_penalty

        # Single RCSR-like unit-edge objective:
        #   L_edge = (1 / N_edge) * sum_e (l_e - l_ref)^2
        # This simultaneously fixes the arbitrary scale and favors comparable
        # edge lengths without introducing coordination-based edge classes.
        residual = lengths - self.reference_edge_length
        return float(np.mean(residual * residual))

    def _collision_penalty(self, anchor_assignments: List[dict]) -> float:
        pts = [
            _wrap_frac(np.asarray(a["frac"], dtype=float))
            for a in anchor_assignments
        ]
        n = len(pts)
        for i in range(n):
            for j in range(i + 1, n):
                d = pts[i] - pts[j]
                d -= np.round(d)
                if np.linalg.norm(d) < self.collision_tol:
                    return self.collision_penalty
        return 0.0


def optimise_geometry(
    combo: list,
    anchor_assignments: List[dict],
    active_edges: list,
    decode_fn,
    lat_bounds: List[Tuple[float, float]],
    unconstrained_lat_func,
    dimension: str = "2d",
    c_length_2d: float = 5.0,
    n_restarts: int = 8,
    rng: Optional[np.random.Generator] = None,
    reference_edge_length: float = 1.0,
    collision_tol: float = 1e-3,
    collision_penalty: float = 1e5,
) -> Tuple[Optional[np.ndarray], float, np.ndarray]:
    """Optimize one Wyckoff embedding using independent random restarts.

    Each restart draws a new random initial parameter vector, performs a full
    L-BFGS-B local optimization, and contributes one optimized candidate.
    After all restarts, the optimized candidate with the smallest final
    geometry loss is returned.
    """
    if rng is None:
        rng = np.random.default_rng()

    dof_table = WyckoffDOFTable(combo, dimension=dimension)
    loss_fn = CGDGeometryLoss(
        reference_edge_length=reference_edge_length,
        collision_tol=collision_tol,
        collision_penalty=collision_penalty,
    )

    n_lat = len(lat_bounds)
    wp_bounds = dof_table.bounds()
    all_bounds = lat_bounds + wp_bounds

    def objective(params: np.ndarray) -> float:
        lat_p = params[:n_lat]
        cell_params = unconstrained_lat_func(lat_p)
        if dimension == "2d":
            a, b, _, _, _, ga = cell_params
            cell_params = (a, b, c_length_2d, 90.0, 90.0, ga)
        cell_mat = _params_to_matrix(*cell_params)

        dof_table.apply(params[n_lat:], combo, anchor_assignments)
        return loss_fn(anchor_assignments, cell_mat, active_edges, decode_fn)

    best_cost = float("inf")
    best_params: Optional[np.ndarray] = None

    # Multi-start optimization: every restart performs a complete local
    # optimization from an independently randomized initial geometry.
    for _ in range(n_restarts):
        x0 = np.array(
            [rng.uniform(lo, hi) for lo, hi in all_bounds],
            dtype=float,
        )
        try:
            res = minimize(
                objective,
                x0,
                bounds=all_bounds,
                method="L-BFGS-B",
                options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-13},
            )
        except Exception:
            continue

        if np.isfinite(res.fun) and float(res.fun) < best_cost:
            best_cost = float(res.fun)
            best_params = res.x.copy()

    if best_params is None:
        return None, float("inf"), np.eye(3)

    lat_p = best_params[:n_lat]
    cell_params = unconstrained_lat_func(lat_p)
    if dimension == "2d":
        a, b, _, _, _, ga = cell_params
        cell_params = (a, b, c_length_2d, 90.0, 90.0, ga)
    best_cell_matrix = _params_to_matrix(*cell_params)
    dof_table.apply(best_params[n_lat:], combo, anchor_assignments)

    return best_params, best_cost, best_cell_matrix


def _wrap_frac(p: np.ndarray) -> np.ndarray:
    return p - np.floor(p)


def _params_to_matrix(
    a: float, b: float, c: float,
    alpha: float, beta: float, gamma: float,
) -> np.ndarray:
    al, be, ga = np.radians(alpha), np.radians(beta), np.radians(gamma)
    v1  = [a, 0.0, 0.0]
    v2  = [b * np.cos(ga), b * np.sin(ga), 0.0]
    v3x = c * np.cos(be)
    v3y = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    v3z = float(np.sqrt(max(c**2 - v3x**2 - v3y**2, 0.0)))
    return np.array([v1, v2, [v3x, v3y, v3z]], dtype=float)


@dataclass(frozen=True)
class DecodedCGDEdge:
    edge_type:   str
    i:           int
    j:           int
    voltage:     np.ndarray
    image_shift: np.ndarray
    p1_frac:     np.ndarray
    p2_frac:     np.ndarray
    cart_length: float


def _cycle_lattice_rank_and_index(
    cycle_sums: Iterable[Tuple[int, int, int]], dimension: int
) -> Tuple[int, Optional[int]]:
    """Return the rank and, for a full-rank subgroup of the cell lattice, its index."""
    rows = list(cycle_sums)
    rank = 0
    pivot_product = 1
    for axis in range(3):
        if rank == len(rows):
            break
        # Euclidean row operations preserve the integer span of the cycle sums.
        for row_index in range(rank + 1, len(rows)):
            while rows[row_index][axis]:
                pivot, other = rows[rank], rows[row_index]
                quotient = pivot[axis] // other[axis]
                remainder = tuple(a - quotient * b for a, b in zip(pivot, other))
                rows[rank], rows[row_index] = other, remainder
        if rows[rank][axis]:
            pivot_product *= abs(rows[rank][axis])
            rank += 1

    out_of_plane = dimension == 2 and any(row[2] for row in rows[:rank])
    if rank != dimension or out_of_plane:
        return rank, None
    return rank, pivot_product


class QC2CGDGenerator:

    _REDUCED_VALUES = (0.18301, 0.31699, 0.27183)

    def __init__(
        self,
        sg_number:    int,
        dimension:    str   = "2d",
        a_length:     float = 1.0,
        c_length_2d:  float = 5.0,
        random_seed:  Optional[int] = None,
    ):
        self.sg_number   = int(sg_number)
        self.dimension   = dimension.lower()
        if self.dimension not in ("2d", "3d"):
            raise ValueError("dimension must be '2d' or '3d'")
        self.a_length     = float(a_length)
        self.c_length_2d  = float(c_length_2d)
        self.group        = Group(self.sg_number, dim=3)
        self.lattice_type = getattr(self.group, "lattice_type", "triclinic").lower()
        self.rng          = np.random.default_rng(random_seed)
        self.reference_edge_length = 1.0
        self.geometry_n_restarts = 8
        self.last_decoded_edges: List[DecodedCGDEdge]     = []
        self.last_validation_report: Dict[str, object]    = {}


    @property
    def gen_cgd(self):
        return self._GenCgdInterface(self)

    class _GenCgdInterface:
        def __init__(self, outer):
            self.outer = outer

        def solver(self, result_tuple, solver_inst,
                   out_dir=".", prefix="", wyckoff=None):
            return self.outer._universal_geometric_optimize(
                solver_inst.N,
                solver_inst.N_c,
                out_dir,
                prefix,
                wyckoff,
                bitstring=list(result_tuple),
                solver_inst=solver_inst,
            )


    def _universal_geometric_optimize(
        self,
        N,
        N_c,
        out_dir,
        prefix,
        wyckoff=None,
        bitstring=None,
        solver_inst=None,
    ) -> List[str]:
        self.last_decoded_edges = []
        self.last_validation_report = {}
        if solver_inst is None or not hasattr(solver_inst, "orbit_vars"):
            raise ValueError(
                "This generator requires an orbit-variable FullHamiltonian instance."
            )
        if bitstring is None:
            raise ValueError("bitstring is required.")

        generated_files: List[str] = []

        N_c_list = (
            [int(N_c)] * int(N)
            if isinstance(N_c, (int, np.integer))
            else [int(c) for c in N_c]
        )
        if len(N_c_list) != int(N):
            raise ValueError(
                f"N_c must contain {N} entries for full-Hamiltonian decoding."
            )
        Nc_str = "-".join(map(str, N_c_list))

        active_edges = self._parse_full_hamiltonian_edges(bitstring, solver_inst)
        selected_orbits = self._selected_orbits(bitstring, solver_inst)
        if not active_edges or not selected_orbits:
            raise ValueError("FullHamiltonian bitstring contains no active edge orbit.")

        dimensionality = self._validate_periodic_dimensionality(active_edges, int(N))
        self.last_validation_report["dimensionality"] = dimensionality
        if not dimensionality["valid"]:
            raise ValueError(
                f"Periodic dimensionality check failed: target {self._proj_dim}D, "
                f"observed component ranks {dimensionality['component_ranks']}."
            )
        if not dimensionality["single_net"]:
            indices = dimensionality["component_lattice_indices"]
            raise ValueError(
                "Single-net check failed: expected one quotient component with "
                f"lattice index 1. Found {len(indices)} component(s) with "
                f"lattice indices {indices}."
            )

        os.makedirs(out_dir, exist_ok=True)
        group_symbol = self._get_group_symbol()
        representative_edges = self._selected_orbit_representatives(
            bitstring, solver_inst
        )
        quantum_validation = self._validate_full_hamiltonian_coordination(
            active_edges, expected_cn=N_c_list, n_nodes=int(N)
        )
        orbit_validation = self._validate_selected_orbit_coordination(
            selected_orbits, expected_cn=N_c_list, n_nodes=int(N)
        )
        if not quantum_validation["valid"] or not orbit_validation["valid"]:
            raise ValueError(
                "FullHamiltonian bitstring fails coordination validation. "
                f"expanded={quantum_validation['observed_cn']}, "
                f"orbit={orbit_validation['observed_cn']}, "
                f"expected={N_c_list}"
            )

        valid_combos = self._resolve_wyckoff_combinations(
            self.group.Wyckoff_positions,
            wyckoff,
            target_N=int(N),
            N_c_list=N_c_list,
        )
        if not valid_combos:
            raise ValueError(
                f"No valid Wyckoff combinations found for N={N}, "
                f"N_c={N_c_list} in SG {self.sg_number}."
            )

        for combo in valid_combos:
            combo_label = "+".join(
                f"{wp.multiplicity}{wp.letter}" for wp in combo
            )
            print(f"Optimizing geometry for Wyckoff combination: {combo_label}")

            anchor_assignments = self._assign_coordinations(combo, N_c_list)
            lat_bounds, unconstrained_lat_func = self._get_lattice_dofs()

            best_params, best_cost, cell_matrix = optimise_geometry(
                combo=combo,
                anchor_assignments=anchor_assignments,
                active_edges=active_edges,
                decode_fn=self._decode_full_edges,
                lat_bounds=lat_bounds,
                unconstrained_lat_func=unconstrained_lat_func,
                dimension=self.dimension,
                c_length_2d=self.c_length_2d,
                n_restarts=self.geometry_n_restarts,
                rng=self.rng,
                reference_edge_length=self.reference_edge_length,
            )

            if best_params is None:
                raise RuntimeError(
                    f"Geometry optimization failed for Wyckoff combination "
                    f"{combo_label}."
                )
            if best_cost > 1.0:
                print(f"  -> Warning: Geometry loss remains high ({best_cost:.4f}).")

            cell_params = unconstrained_lat_func(best_params[: len(lat_bounds)])
            if self.dimension == "2d":
                cell_params = (
                    cell_params[0],
                    cell_params[1],
                    self.c_length_2d,
                    90.0,
                    90.0,
                    cell_params[5],
                )
                for assignment in anchor_assignments:
                    assignment["frac"][2] = 0.0
                cell_matrix = self._params_to_matrix(*cell_params)

            # No post-optimization rescaling is applied.  The absolute scale
            # is already fixed inside L_geom by driving every selected edge
            # toward reference_edge_length (= 1.0 by default).
            final_edges_for_stats = self._decode_full_edges(
                anchor_assignments,
                active_edges,
                cell_matrix,
                deduplicate=False,
            )
            final_lengths = np.asarray(
                [edge.cart_length for edge in final_edges_for_stats],
                dtype=float,
            )
            geometry_scale_report = {
                "applied": False,
                "reason": "scale_fixed_by_unit_edge_loss",
                "reference_edge_length": float(self.reference_edge_length),
                "min_edge_length": (
                    float(np.min(final_lengths)) if len(final_lengths) else None
                ),
                "mean_edge_length": (
                    float(np.mean(final_lengths)) if len(final_lengths) else None
                ),
                "max_edge_length": (
                    float(np.max(final_lengths)) if len(final_lengths) else None
                ),
            }

            expanded_decoded_edges = self._decode_full_edges(
                anchor_assignments,
                active_edges,
                cell_matrix,
                deduplicate=False,
            )
            # Write one CGD EDGE representative per selected orbit.
            representative_decoded_edges = self._decode_full_edges(
                anchor_assignments,
                representative_edges,
                cell_matrix,
                deduplicate=False,
            )

            geometry_validation = self._validate_explicit_edge_center_conditions(
                anchor_assignments,
                expanded_decoded_edges,
                expected_cn=N_c_list,
                cell_matrix=cell_matrix,
            )
            collision_validation = self._validate_edge_center_collisions(
                anchor_assignments,
                selected_orbits,
                cell_matrix,
            )
            coverage_validation = self._validate_representative_center_coverage(
                anchor_assignments,
                selected_orbits,
                representative_decoded_edges,
                cell_matrix,
            )

            self.last_decoded_edges = representative_decoded_edges
            self.last_validation_report = {
                "dimensionality": dimensionality,
                "quantum": quantum_validation,
                "orbit": orbit_validation,
                "geometry": geometry_validation,
                "edge_center_collisions": collision_validation,
                "representative_coverage": coverage_validation,
                "geometry_scaling": geometry_scale_report,
            }

            failed = [
                name
                for name, report in (
                    ("geometry", geometry_validation),
                    ("edge_center_collisions", collision_validation),
                    ("representative_coverage", coverage_validation),
                )
                if not report["valid"]
            ]
            if failed:
                raise ValueError(
                    "The zero-cost quotient graph cannot be written as a "
                    "PORMAKE-compatible CGD for this Wyckoff embedding. "
                    f"Failed checks: {failed}. "
                    f"Validation report: {self.last_validation_report}"
                )

            base_name = prefix if prefix else f"N{N}_Nc{Nc_str}_{self.sg_number}"
            filename = os.path.join(
                out_dir, f"{base_name}_{combo_label}.cgd"
            )
            self._write_cgd_file(
                filepath=filename,
                name=f"{base_name}_{combo_label}",
                group_symbol=group_symbol,
                cell_params=cell_params,
                anchor_assignments=anchor_assignments,
                decoded_edges=representative_decoded_edges,
            )
            generated_files.append(filename)

        return generated_files

    @property
    def _proj_dim(self) -> int:
        return 2 if self.dimension == "2d" else 3

    def _combo_projected_positions(self, combo) -> List[Tuple[float, ...]]:
        positions: List[Tuple[float, ...]] = []
        for wp_idx, wp in enumerate(combo):
            rm = np.array(wp.ops[0].rotation_matrix, dtype=float)
            n_dof = int(round(np.linalg.matrix_rank(rm)))
            free_cols = [
                j for j in range(3) if np.any(np.abs(rm[:, j]) > 1e-10)
            ][:n_dof]
            xyz = np.zeros(3, dtype=float)
            for local_idx, col in enumerate(free_cols):
                xyz[col] = self._REDUCED_VALUES[
                    (wp_idx + local_idx) % len(self._REDUCED_VALUES)
                ]
            for op in wp.ops:
                p = np.asarray(op.operate(xyz), dtype=float)[: self._proj_dim]
                positions.append(tuple((p - np.floor(p)).tolist()))
        return positions

    @staticmethod
    def _projection_collision(
        positions: Sequence[Tuple[float, ...]], tol: float = 1e-6
    ) -> bool:
        n = len(positions)
        d = len(positions[0]) if n else 0
        for i in range(n):
            for j in range(i + 1, n):
                delta = [positions[i][k] - positions[j][k] for k in range(d)]
                if all(abs(x - round(x)) < tol for x in delta):
                    return True
        return False

    def _combo_is_geometrically_valid(self, combo) -> bool:
        return not self._projection_collision(
            self._combo_projected_positions(combo)
        )

    @staticmethod
    def _nc_chunks_for_ordering(combo, N_c_list) -> Optional[List[int]]:
        chunks: List[int] = []
        idx = 0
        for wp in combo:
            m = int(wp.multiplicity)
            chunk = N_c_list[idx: idx + m]
            if len(chunk) != m or len(set(chunk)) != 1:
                return None
            chunks.append(chunk[0])
            idx += m
        return chunks


    def _parse_full_hamiltonian_edges(self, bitstring, solver_inst):
        expected = getattr(solver_inst, "N_total", len(bitstring))
        if len(bitstring) != expected:
            raise ValueError(
                f"Expected bitstring of length {expected}, got {len(bitstring)}."
            )
        return solver_inst._parse_state_vector(bitstring)

    def _selected_orbits(self, bitstring, solver_inst):
        expected = getattr(solver_inst, "N_total", len(bitstring))
        if len(bitstring) != expected:
            raise ValueError(
                f"Expected bitstring of length {expected}, got {len(bitstring)}."
            )
        return [
            orbit
            for orbit in solver_inst.orbit_vars
            if int(bitstring[orbit.q]) == 1
        ]

    def _selected_orbit_representatives(self, bitstring, solver_inst):
        representatives = []
        for orbit in self._selected_orbits(bitstring, solver_inst):
            edge = orbit.representative
            representatives.append(
                (edge.kind, int(edge.i), int(edge.j), tuple(edge.voltage))
            )
        return representatives

    def _validate_periodic_dimensionality(self, active_edges, n_nodes):
        adjacency = [[] for _ in range(n_nodes)]
        for _, i, j, voltage in active_edges:
            shift = tuple(map(int, voltage))
            if shift != tuple(voltage):
                raise ValueError("Periodic edge translations must be integer cell offsets.")
            dx, dy, dz = shift + (0,) * (3 - len(shift))
            adjacency[i].append((j, dx, dy, dz))
            adjacency[j].append((i, -dx, -dy, -dz))

        offsets = [None] * n_nodes
        target = self._proj_dim
        ranks = []
        indices = []
        for root in range(n_nodes):
            if offsets[root] is not None:
                continue
            offsets[root] = (0, 0, 0)
            pending = [root]
            cycle_sums = set()
            while pending:
                i = pending.pop()
                x, y, z = offsets[i]
                for j, dx, dy, dz in adjacency[i]:
                    reached = (x + dx, y + dy, z + dz)
                    known = offsets[j]
                    if known is None:
                        offsets[j] = reached
                        pending.append(j)
                    elif reached != known:
                        # The tree path closes this edge with net translation reached - known.
                        cycle_sums.add((
                            reached[0] - known[0],
                            reached[1] - known[1],
                            reached[2] - known[2],
                        ))
            rank, index = _cycle_lattice_rank_and_index(cycle_sums, target)
            ranks.append(rank)
            indices.append(index)

        return {
            "valid": all(rank == target for rank in ranks),
            "target_dimension": target,
            "component_ranks": ranks,
            "component_lattice_indices": indices,
            "single_net": indices == [1],
        }

    def _validate_full_hamiltonian_coordination(
        self, active_edges, expected_cn, n_nodes
    ):
        observed_cn = np.zeros(int(n_nodes), dtype=int)
        for edge_type, i, j, _ in active_edges:
            if edge_type == "inter":
                observed_cn[int(i)] += 1
                observed_cn[int(j)] += 1
            elif edge_type == "self":
                observed_cn[int(i)] += 2
            else:
                raise ValueError(f"Unknown edge type: {edge_type}")
        expected_cn_arr = np.asarray(expected_cn, dtype=int)
        return {
            "valid": bool(np.array_equal(observed_cn, expected_cn_arr)),
            "observed_cn": observed_cn.tolist(),
            "expected_cn": expected_cn_arr.tolist(),
        }

    def _validate_selected_orbit_coordination(
        self, selected_orbits, expected_cn, n_nodes
    ):
        observed_cn = np.zeros(int(n_nodes), dtype=float)
        for orbit in selected_orbits:
            observed_cn += np.asarray(orbit.degree_contrib, dtype=float)
        expected_cn_arr = np.asarray(expected_cn, dtype=float)
        return {
            "valid": bool(np.allclose(observed_cn, expected_cn_arr, atol=1e-10)),
            "observed_cn": observed_cn.tolist(),
            "expected_cn": expected_cn_arr.tolist(),
            "selected_orbits": [int(orbit.q) for orbit in selected_orbits],
        }

    def _resolve_wyckoff_combinations(self, wps, wyckoff, target_N, N_c_list):
        if wyckoff is not None:
            sorted_wps = sorted(
                wps, key=lambda wp: (int(wp.multiplicity), str(wp.letter))
            )
            user_combo = []
            for w_str in wyckoff:
                label = str(w_str).strip()
                letter, mult_str = label[-1], label[:-1]
                if not mult_str.isdigit():
                    raise ValueError(
                        f"Wyckoff label '{w_str}' is not of the form "
                        f"'<multiplicity><letter>' (e.g. '2c')."
                    )
                mult = int(mult_str)

                match = next(
                    (wp for wp in sorted_wps
                     if int(wp.multiplicity) == mult and str(wp.letter) == letter),
                    None,
                )
                if match is None:
                    match = next(
                        (wp for wp in sorted_wps
                         if int(wp.multiplicity) == mult
                         and str(wp.letter).lower() == letter.lower()),
                        None,
                    )
                if match is None:
                    raise ValueError(
                        f"Wyckoff position '{w_str}' not found in "
                        f"Space Group {self.sg_number}"
                    )
                user_combo.append(match)
            if sum(int(wp.multiplicity) for wp in user_combo) != target_N:
                raise ValueError(
                    "Selected Wyckoff multiplicities must sum to N."
                )
            if self._nc_chunks_for_ordering(user_combo, N_c_list) is None:
                raise ValueError(
                    f"Positional N_c {N_c_list} is incompatible with Wyckoff "
                    f"blocks {[f'{wp.multiplicity}{wp.letter}' for wp in user_combo]}: "
                    f"all nodes within one Wyckoff position must share one "
                    f"coordination number."
                )
            if not self._combo_is_geometrically_valid(user_combo):
                raise ValueError(
                    f"Wyckoff combination "
                    f"{[f'{wp.multiplicity}{wp.letter}' for wp in user_combo]} "
                    f"yields coincident node positions after projection to "
                    f"{self._proj_dim}D; this combo is invalid for the given "
                    f"translation dimension."
                )
            return [user_combo]
        return self._find_wyckoff_combinations(
            wps, target_N=target_N, N_c_list=N_c_list
        )

    def _assign_coordinations(self, combo, N_c_list):
        assignments = []
        node_idx    = 0
        for wp_idx, wp in enumerate(combo):
            for op_idx in range(wp.multiplicity):
                if node_idx < len(N_c_list):
                    assignments.append({
                        "wp_idx": wp_idx,
                        "wp":     wp,
                        "op_idx": op_idx,
                        "coord":  int(N_c_list[node_idx]),
                        "frac":   np.zeros(3),
                    })
                    node_idx += 1
        if len(assignments) != len(N_c_list):
            raise ValueError("Wyckoff assignment count does not match N.")
        return assignments


    def _extract_full_edges(
        self, anchor_assignments, bitstring, solver_inst,
        cell_matrix, deduplicate=False
    ):
        representative_edges = self._selected_orbit_representatives(
            bitstring, solver_inst
        )
        return self._decode_full_edges(
            anchor_assignments,
            representative_edges,
            cell_matrix,
            deduplicate=deduplicate,
        )

    def _decode_full_edges(
        self, anchor_assignments, active_edges, cell_matrix, deduplicate=False
    ):
        decoded_edges: List[DecodedCGDEdge] = []
        seen = set()

        # Preserve the exact FullHamiltonian voltage vector.
        for edge_type, i, j, v_raw in active_edges:
            i = int(i)
            j = int(j)
            v_arr = self._pad_voltage(v_raw)
            key = (edge_type, i, j, tuple(float(x) for x in v_arr))
            if deduplicate and key in seen:
                continue
            seen.add(key)

            p1_frac = np.asarray(anchor_assignments[i]["frac"], dtype=float)
            if edge_type == "inter":
                p2_frac = (
                    np.asarray(anchor_assignments[j]["frac"], dtype=float)
                    + v_arr
                )
            elif edge_type == "self":
                p2_frac = p1_frac + v_arr
            else:
                raise ValueError(f"Unknown edge type: {edge_type}")

            cart_length = float(
                np.linalg.norm((p2_frac - p1_frac) @ cell_matrix)
            )
            decoded_edges.append(
                DecodedCGDEdge(
                    edge_type=edge_type,
                    i=i,
                    j=j,
                    voltage=v_arr,
                    image_shift=np.zeros(3, dtype=int),
                    p1_frac=p1_frac.copy(),
                    p2_frac=p2_frac.copy(),
                    cart_length=cart_length,
                )
            )

        return decoded_edges

    def _pad_voltage(self, voltage):
        v_arr = np.asarray(voltage, dtype=float)
        if len(v_arr) == 2:
            return np.array([v_arr[0], v_arr[1], 0.0], dtype=float)
        if len(v_arr) == 1:
            return np.array([v_arr[0], 0.0, 0.0], dtype=float)
        return v_arr[:3].astype(float)

    def _edge_fields(self, edge):
        if hasattr(edge, "kind"):
            return edge.kind, int(edge.i), int(edge.j), self._pad_voltage(edge.voltage)
        edge_type, i, j, voltage = edge
        return edge_type, int(i), int(j), self._pad_voltage(voltage)

    def _edge_center_fractional(self, anchor_assignments, edge):
        edge_type, i, j, voltage = self._edge_fields(edge)
        p1 = np.asarray(anchor_assignments[i]["frac"], dtype=float)
        if edge_type == "inter":
            p2 = np.asarray(anchor_assignments[j]["frac"], dtype=float) + voltage
        elif edge_type == "self":
            p2 = p1 + voltage
        else:
            raise ValueError(f"Unknown edge type: {edge_type}")
        return 0.5 * (p1 + p2)

    def _periodic_cart_distance(self, p1, p2, cell_matrix):
        delta = np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)
        delta -= np.round(delta)
        return float(np.linalg.norm(delta @ cell_matrix))

    def _validate_edge_center_collisions(
        self,
        anchor_assignments,
        selected_orbits,
        cell_matrix,
        overlap_cutoff=0.1,
    ):
        records = []
        for orbit in selected_orbits:
            for edge in orbit.edges:
                records.append({
                    "orbit": int(orbit.q),
                    "edge": self._edge_fields(edge),
                    "center": self.wrap_frac(
                        self._edge_center_fractional(anchor_assignments, edge)
                    ),
                })

        center_center = []
        for idx, first in enumerate(records):
            for second in records[idx + 1:]:
                distance = self._periodic_cart_distance(
                    first["center"], second["center"], cell_matrix
                )
                if distance < overlap_cutoff:
                    center_center.append({
                        "distance": distance,
                        "first_orbit": first["orbit"],
                        "second_orbit": second["orbit"],
                        "first_edge": self._serialise_edge(first["edge"]),
                        "second_edge": self._serialise_edge(second["edge"]),
                        "center": first["center"].tolist(),
                    })

        center_node = []
        for record in records:
            for node_idx, assignment in enumerate(anchor_assignments):
                node = np.asarray(assignment["frac"], dtype=float)
                distance = self._periodic_cart_distance(
                    record["center"], node, cell_matrix
                )
                if distance < overlap_cutoff:
                    center_node.append({
                        "distance": distance,
                        "orbit": record["orbit"],
                        "edge": self._serialise_edge(record["edge"]),
                        "node": int(node_idx),
                        "center": record["center"].tolist(),
                    })

        expected_full_edges = int(round(sum(
            sum(float(v) for v in orbit.degree_contrib)
            for orbit in selected_orbits
        ) / 2.0))

        return {
            "valid": not center_center and not center_node
                     and len(records) == expected_full_edges,
            "center_center_collisions": center_center,
            "center_node_collisions": center_node,
            "num_full_edges": len(records),
            "expected_full_edges": expected_full_edges,
        }

    def _validate_representative_center_coverage(
        self,
        anchor_assignments,
        selected_orbits,
        representative_decoded_edges,
        cell_matrix,
        tol=1e-5,
    ):
        if len(selected_orbits) != len(representative_decoded_edges):
            return {
                "valid": False,
                "reason": "representative_count_mismatch",
                "selected_orbits": len(selected_orbits),
                "representatives": len(representative_decoded_edges),
                "failures": [],
            }

        failures = []
        ops = self._space_group_ops()
        for orbit, representative in zip(
            selected_orbits, representative_decoded_edges
        ):
            target_centers = [
                self.wrap_frac(
                    self._edge_center_fractional(anchor_assignments, edge)
                )
                for edge in orbit.edges
            ]
            rep_center = 0.5 * (
                representative.p1_frac + representative.p2_frac
            )
            generated_centers = [
                self.wrap_frac(np.asarray(op.operate(rep_center), dtype=float))
                for op in ops
            ]

            target_unique = self._unique_fractional_points(
                target_centers, cell_matrix, tol
            )
            generated_unique = self._unique_fractional_points(
                generated_centers, cell_matrix, tol
            )
            missing = [
                point.tolist()
                for point in target_unique
                if not any(
                    self._periodic_cart_distance(point, candidate, cell_matrix) < tol
                    for candidate in generated_unique
                )
            ]
            extra = [
                point.tolist()
                for point in generated_unique
                if not any(
                    self._periodic_cart_distance(point, candidate, cell_matrix) < tol
                    for candidate in target_unique
                )
            ]
            if missing or extra or len(target_unique) != len(orbit.edges):
                failures.append({
                    "orbit": int(orbit.q),
                    "orbit_edges": len(orbit.edges),
                    "unique_target_centers": len(target_unique),
                    "unique_generated_centers": len(generated_unique),
                    "missing": missing,
                    "extra": extra,
                })

        return {
            "valid": not failures,
            "reason": "ok" if not failures else "center_orbit_mismatch",
            "failures": failures,
        }

    def _unique_fractional_points(self, points, cell_matrix, tol):
        unique = []
        for point in points:
            wrapped = self.wrap_frac(point)
            if not any(
                self._periodic_cart_distance(wrapped, existing, cell_matrix) < tol
                for existing in unique
            ):
                unique.append(wrapped)
        return unique

    def _serialise_edge(self, edge):
        edge_type, i, j, voltage = self._edge_fields(edge)
        return {
            "type": edge_type,
            "i": i,
            "j": j,
            "voltage": voltage.tolist(),
        }

    def _validate_explicit_edge_center_conditions(
        self,
        anchor_assignments,
        decoded_edges,
        expected_cn,
        cell_matrix,
        tol=1e-3,
    ):
        observed_cn = np.zeros(len(anchor_assignments), dtype=int)
        max_zerosum_residual = 0.0
        min_edge_length = float("inf")
        nearest_pair_failures = []
        node_images = self._get_node_images_for_validation(
            anchor_assignments, decoded_edges
        )
        node_image_cart = np.array(
            [entry[2] @ cell_matrix for entry in node_images]
        )

        for edge in decoded_edges:
            if edge.edge_type == "inter":
                observed_cn[edge.i] += 1
                observed_cn[edge.j] += 1
            elif edge.edge_type == "self":
                observed_cn[edge.i] += 2

            center_frac = 0.5 * (edge.p1_frac + edge.p2_frac)
            center_cart = center_frac @ cell_matrix
            dists = np.linalg.norm(node_image_cart - center_cart, axis=1)
            order = np.argsort(dists)
            first = node_images[int(order[0])]
            second = node_images[int(order[1])]
            nearest_indices = {first[0], second[0]}
            expected_indices = (
                {edge.i} if edge.edge_type == "self" else {edge.i, edge.j}
            )
            pair_residual = abs(float(dists[order[0]] - dists[order[1]]))
            d1 = node_image_cart[int(order[0])] - center_cart
            d2 = node_image_cart[int(order[1])] - center_cart
            residual = float(np.linalg.norm(d1 + d2))
            max_zerosum_residual = max(max_zerosum_residual, residual)
            min_edge_length = min(min_edge_length, edge.cart_length)

            if (
                nearest_indices != expected_indices
                or pair_residual > tol
                or residual > tol
            ):
                nearest_pair_failures.append({
                    "edge": {
                        "type": edge.edge_type,
                        "i": edge.i,
                        "j": edge.j,
                        "voltage": edge.voltage.tolist(),
                    },
                    "nearest_node_indices": sorted(nearest_indices),
                    "expected_node_indices": sorted(expected_indices),
                    "pair_distance_residual": pair_residual,
                    "zerosum_residual": residual,
                })

        expected_cn_arr = np.asarray(expected_cn, dtype=int)
        coordination_ok = bool(np.array_equal(observed_cn, expected_cn_arr))
        zerosum_ok = bool(max_zerosum_residual <= tol)
        length_ok = bool(min_edge_length > 0.1) if decoded_edges else False
        nearest_pair_ok = not nearest_pair_failures

        return {
            "valid": coordination_ok and zerosum_ok
                     and length_ok and nearest_pair_ok,
            "coordination_ok": coordination_ok,
            "zerosum_ok": zerosum_ok,
            "length_ok": length_ok,
            "nearest_pair_ok": nearest_pair_ok,
            "nearest_pair_failures": nearest_pair_failures,
            "observed_cn": observed_cn.tolist(),
            "expected_cn": expected_cn_arr.tolist(),
            "max_zerosum_residual": max_zerosum_residual,
            "min_edge_length": min_edge_length,
            "num_edges": len(decoded_edges),
        }

    def _get_node_images_for_validation(
        self, anchor_assignments, decoded_edges=None
    ):
        max_shift = 2
        if decoded_edges:
            max_shift = max(
                max_shift,
                int(np.ceil(max(
                    np.max(np.abs(edge.voltage)) for edge in decoded_edges
                ))) + 1,
            )
        z_values = [0] if self.dimension == "2d" else range(-max_shift, max_shift + 1)
        node_images = []
        for idx, assignment in enumerate(anchor_assignments):
            point = np.asarray(assignment["frac"], dtype=float)
            for dx in range(-max_shift, max_shift + 1):
                for dy in range(-max_shift, max_shift + 1):
                    for dz in z_values:
                        shift = np.array([dx, dy, dz], dtype=int)
                        node_images.append((idx, shift, point + shift))
        return node_images

    def _space_group_ops(self):
        if hasattr(self.group, "ops"):
            return self.group.ops
        return self.group.Wyckoff_positions[0].ops

    def _find_wyckoff_combinations(self, wps, target_N, N_c_list) -> List[list]:
        sorted_wps = sorted(
            wps, key=lambda wp: (int(wp.multiplicity), str(wp.letter))
        )
        subsets: List[list] = []

        def search(start: int, current: list, total: int) -> None:
            if total == target_N:
                subsets.append(list(current))
                return
            if total > target_N:
                return
            for idx in range(start, len(sorted_wps)):
                m = int(sorted_wps[idx].multiplicity)
                if total + m <= target_N:
                    current.append(sorted_wps[idx])
                    search(idx + 1, current, total + m)
                    current.pop()

        search(0, [], 0)

        ordered: List[list] = []
        uniform_nc = len(set(N_c_list)) == 1
        for subset in subsets:
            if uniform_nc:
                ordered.append(list(subset))
                continue
            seen_assignments: set = set()
            for perm in itertools.permutations(subset):
                chunks = self._nc_chunks_for_ordering(perm, N_c_list)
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

        return [
            combo for combo in ordered
            if self._combo_is_geometrically_valid(combo)
        ]

    def _get_lattice_dofs(self):
        lat = self.lattice_type

        if self.dimension == "2d":
            if lat in ("cubic", "tetragonal"):
                return (
                    [(1.0, 15.0)],
                    lambda p: (
                        p[0], p[0], self.c_length_2d,
                        90.0, 90.0, 90.0,
                    ),
                )
            if lat in ("hexagonal", "trigonal"):
                return (
                    [(1.0, 15.0)],
                    lambda p: (
                        p[0], p[0], self.c_length_2d,
                        90.0, 90.0, 120.0,
                    ),
                )
            if lat in ("orthorhombic", "monoclinic"):
                return (
                    [(1.0, 15.0), (1.0, 15.0)],
                    lambda p: (
                        p[0], p[1], self.c_length_2d,
                        90.0, 90.0, 90.0,
                    ),
                )
            return (
                [(1.0, 15.0), (1.0, 15.0), (60.0, 120.0)],
                lambda p: (
                    p[0], p[1], self.c_length_2d,
                    90.0, 90.0, p[2],
                ),
            )

        if lat == "cubic":
            return ([(1.0, 15.0)], lambda p: (p[0], p[0], p[0], 90.0, 90.0, 90.0))
        if lat == "tetragonal":
            return ([(1.0, 15.0), (1.0, 15.0)], lambda p: (p[0], p[0], p[1], 90.0, 90.0, 90.0))
        if lat in ("hexagonal", "trigonal"):
            return ([(1.0, 15.0), (1.0, 15.0)], lambda p: (p[0], p[0], p[1], 90.0, 90.0, 120.0))
        if lat == "orthorhombic":
            return ([(1.0, 15.0)] * 3, lambda p: (p[0], p[1], p[2], 90.0, 90.0, 90.0))
        if lat == "monoclinic":
            return ([(1.0, 15.0)] * 3 + [(60.0, 120.0)], lambda p: (p[0], p[1], p[2], 90.0, p[3], 90.0))
        return ([(1.0, 15.0)] * 3 + [(60.0, 120.0)] * 3, lambda p: (p[0], p[1], p[2], p[3], p[4], p[5]))

    def _params_to_matrix(self, a, b, c, alpha, beta, gamma):
        if self.dimension == "2d":
            c = self.c_length_2d
            alpha = 90.0
            beta = 90.0
        al, be, ga = np.radians(alpha), np.radians(beta), np.radians(gamma)
        v1    = [a, 0.0, 0.0]
        v2    = [b * np.cos(ga), b * np.sin(ga), 0.0]
        v3_x  = c * np.cos(be)
        v3_y  = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        v3_z  = np.sqrt(max(c**2 - v3_x**2 - v3_y**2, 0.0))
        return np.vstack([v1, v2, [v3_x, v3_y, v3_z]])

    def wrap_frac(self, p):
        p = np.asarray(p, dtype=float)
        return p - np.floor(p)


    def _get_group_symbol(self):
        if hasattr(self.group, "symbol"):
            return str(self.group.symbol)
        m = re.search(r"\(([^()]+)\)", str(self.group))
        return m.group(1).strip() if m else str(self.group).splitlines()[0].strip()

    def _write_cgd_file(
        self, filepath, name, group_symbol,
        cell_params, anchor_assignments, decoded_edges,
    ):
        a, b, c, al, be, ga = cell_params
        if self.dimension == "2d":
            c = self.c_length_2d
            al = 90.0
            be = 90.0
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"CRYSTAL\n  NAME {name}\n  GROUP {group_symbol}\n")
            f.write(
                f"  CELL {a:.5f} {b:.5f} {c:.5f} "
                f"{al:.4f} {be:.4f} {ga:.4f}\n"
            )
            asymmetric_nodes = [
                assign for assign in anchor_assignments
                if assign["op_idx"] == 0
            ]
            for idx, assign in enumerate(asymmetric_nodes):
                x, y, z = assign["frac"]
                if self.dimension == "2d":
                    z = 0.0
                f.write(
                    f"  NODE {idx + 1} {assign['coord']} "
                    f"{x:.5f} {y:.5f} {z:.5f}\n"
                )
            for edge in decoded_edges:
                x1, y1, z1 = self.wrap_frac(edge.p1_frac)
                x2, y2, z2 = edge.p2_frac
                if self.dimension == "2d":
                    z1 = 0.0
                    z2 = 0.0
                f.write(
                    f"  EDGE {x1:.5f} {y1:.5f} {z1:.5f} "
                    f"{x2:.5f} {y2:.5f} {z2:.5f}\n"
                )
            f.write("END\n")
