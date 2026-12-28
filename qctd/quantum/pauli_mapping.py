from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

PauliTerms = Dict[str, float]   # {"": const, "Z0": coeff, "Z0 Z1": coeff, ...}
QuboKey    = Tuple[int, int]    # (i, j) with i < j


def qubo_to_pauli_z_terms(
    offset: float,
    h: np.ndarray,
    J: Dict[QuboKey, float],
) -> PauliTerms:
    """
    Convert QUBO coefficients (offset c, linear h, quadratic J) to a diagonal
    Pauli-Z term dict: "" -> c_P, "Zi" -> alpha_i, "Zi Zj" -> beta_ij.

    Terms with |coefficient| < 1e-12 are pruned. The constant term does not
    affect which bitstring minimises the cost but is kept for energy tracking.
    """
    terms: PauliTerms = {"": float(offset)}

    # Linear: h_i x_i = (h_i/2) I - (h_i/2) Z_i
    for i, hi in enumerate(h):
        hi = float(hi)
        terms[""]    += 0.5 * hi
        k             = f"Z{i}"
        terms[k]      = terms.get(k, 0.0) - 0.5 * hi

    # Quadratic: Q_ij x_i x_j
    for (i, j), qij in J.items():
        qij           = float(qij)
        ki, kj        = f"Z{i}", f"Z{j}"
        kij           = f"Z{i} Z{j}"          # i < j guaranteed by QUBO builder
        terms[""]    +=  0.25 * qij
        terms[ki]     = terms.get(ki,  0.0) - 0.25 * qij
        terms[kj]     = terms.get(kj,  0.0) - 0.25 * qij
        terms[kij]    = terms.get(kij, 0.0) + 0.25 * qij

    return {k: v for k, v in terms.items() if abs(v) > 1e-12}


def pauli_terms_to_sparse_pauli_op(terms: PauliTerms, n_qubits: int):
    """
    Convert a PauliTerms dict to a qiskit.quantum_info.SparsePauliOp.

    Qubit i maps to string position (n_qubits - 1 - i) to match Qiskit's
    little-endian ordering. n_qubits = FullHamiltonian.N_total.
    """
    try:
        from qiskit.quantum_info import SparsePauliOp
    except ImportError as exc:
        raise ImportError(
            "qiskit is required.  Install with:  pip install qiskit"
        ) from exc

    pauli_list: List[Tuple[str, complex]] = []
    for label, coeff in terms.items():
        arr = ["I"] * n_qubits
        if label != "":
            for part in label.split():        # handles both "Zi" and "Zi Zj"
                q = int(part[1:])
                arr[n_qubits - 1 - q] = "Z"  # little-endian reversal
        pauli_list.append(("".join(arr), coeff))

    return SparsePauliOp.from_list(pauli_list)


# ---------------------------------------------------------------------------
# Main mapper class
# ---------------------------------------------------------------------------

class QCTDPauliMapper:
    """
    Hardware-mapping adapter for a compiled FullHamiltonian / ReducedHamiltonian.

    Converts the QUBO into a Qiskit SparsePauliOp (IBM hardware / Aer) or an
    Analogue-VQE PauliTerms dict.

    Attributes
    ----------
    n_qubits   : int          Total qubit count (= FullHamiltonian.N_total).
    terms      : PauliTerms   Pauli-Z term dict, computed once at construction.
    n_identity : int          Number of identity (constant) terms (0 or 1).
    n_single_z : int          Number of single-qubit Z terms.
    n_zz       : int          Number of two-qubit ZZ terms.
    """

    def __init__(self, full_hamiltonian) -> None:
        self._fh      = full_hamiltonian
        self.n_qubits = full_hamiltonian.N_total
        self.terms    = qubo_to_pauli_z_terms(
            full_hamiltonian.offset,
            full_hamiltonian.h,
            full_hamiltonian.J,
        )
        self.n_identity = 1 if "" in self.terms else 0
        self.n_single_z = sum(1 for k in self.terms if k != "" and " " not in k)
        self.n_zz       = sum(1 for k in self.terms if " "  in k)

    # ── Qiskit export ────────────────────────────────────────────────────────

    def to_sparse_pauli_op(self):
        """Return a qiskit.quantum_info.SparsePauliOp for this Hamiltonian."""
        return pauli_terms_to_sparse_pauli_op(self.terms, self.n_qubits)

    # ── Analogue-VQE export ──────────────────────────────────────────────────

    def to_avqe_terms(self) -> PauliTerms:
        """
        Return a PauliTerms dict for analogue_vqe.QubitArray.factored_pauli_hamiltonian.
        The "" key is the constant offset; other keys use "Zi" / "Zi Zj".
        """
        return dict(self.terms)

    # ── Energy-scale normalisation ────────────────────────────────────────────

    def rescaled_terms(self, scale: float) -> PauliTerms:
        """
        Rescale all non-constant Pauli coefficients by `scale`.

        QCTD ZZ coefficients can be much larger than typical hardware coupling
        scales, which makes VQE optimisation numerically stiff. Rescaling
        preserves the ground-state bitstring while improving optimizer
        stability. The constant offset is left unchanged (it shifts all
        eigenvalues uniformly and does not affect which bitstring wins).
        """
        if scale <= 0.0:
            raise ValueError(f"scale must be positive; got {scale}.")
        result: PauliTerms = {}
        for k, v in self.terms.items():
            result[k] = v if k == "" else v * scale
        return {k: v for k, v in result.items() if abs(v) > 1e-12}

    # ── Hardware qubit remapping ──────────────────────────────────────────────

    def remap_qubits(
        self,
        qubit_map: Dict[int, int],
        terms: Optional[PauliTerms] = None,
    ) -> PauliTerms:
        """
        Rename qubit indices via a hardware embedding map
        {logical_index: hardware_index}, e.g. {0: 0, 1: 2, 2: 7, 3: 11}.
        Defaults to self.terms; pass rescaled_terms() to combine both.
        """
        if terms is None:
            terms = self.terms

        result: PauliTerms = {}
        for label, coeff in terms.items():
            if label == "":
                result[""] = result.get("", 0.0) + coeff
            elif " " not in label:
                new_key = f"Z{qubit_map[int(label[1:])]}"
                result[new_key] = result.get(new_key, 0.0) + coeff
            else:
                parts  = label.split()
                q0_new = qubit_map[int(parts[0][1:])]
                q1_new = qubit_map[int(parts[1][1:])]
                i_new, j_new = (q0_new, q1_new) if q0_new < q1_new else (q1_new, q0_new)
                new_key = f"Z{i_new} Z{j_new}"
                result[new_key] = result.get(new_key, 0.0) + coeff

        return {k: v for k, v in result.items() if abs(v) > 1e-12}

    # ── Brute-force cross-validation ─────────────────────────────────────────

    def validate(
        self,
        verbose: bool = True,
        max_qubits_brute_force: int = 20,
        max_display: Optional[int] = None,
    ) -> Dict:
        """
        Cross-check the Pauli-Z operator against classical QUBO costs.

        For every basis state |z> (all 2^n bitstrings), verify that the QUBO
        cost equals the diagonal Pauli expectation <z|H_P|z> to within 1e-8.
        The "Bitstring" column uses qubit-0-first ordering (leftmost = qubit 0),
        matching FullHamiltonian.cost_from_bit().

        Parameters
        ----------
        verbose : bool
            Print the per-state table and summary.
        max_qubits_brute_force : int
            Skip full enumeration if n_qubits exceeds this limit.
        max_display : int or None
            Max rows to print (None = all 2^n). Rows with |error| > 1e-8 are
            always printed.

        Returns
        -------
        dict with keys:
            "max_error"     float        — worst |QUBO cost - Pauli expectation|
            "n_states"      int          — number of states checked
            "passed"        bool         — True if max_error < 1e-8
            "min_cost"      float        — ground-state energy from enumeration
            "ground_states" list[list]   — bitstrings (qubit-0-first) at min_cost
            "all_rows"      list[dict]   — per-state data for validate_and_plot()
        """
        n     = self.n_qubits
        fh    = self._fh
        terms = self.terms

        if n > max_qubits_brute_force:
            if verbose:
                print(f"[validate] n_qubits={n} > {max_qubits_brute_force}: "
                      "full enumeration skipped.")
            return {"max_error": float("nan"), "n_states": 0, "passed": False,
                    "min_cost": float("nan"), "ground_states": [], "all_rows": []}

        if verbose:
            print(f"\n{'═'*68}")
            print(f"  QCTDPauliMapper  —  Validation  ({n} qubits, {2**n} states)")
            print(f"{'═'*68}")
            print(f"  {'Bitstring':>{n}}  {'QUBO cost':>12}  {'Pauli ⟨H⟩':>12}  {'|Δ|':>10}")
            print(f"  {'─'*n}  {'─'*12}  {'─'*12}  {'─'*10}")

        max_error   = 0.0
        min_cost    = float("inf")
        ground_states: List[List[int]] = []
        all_rows:      List[Dict]      = []

        for bits in range(2 ** n):
            # Decode integer -> qubit-0-first bitstring (LSB = qubit 0),
            # matching FullHamiltonian.cost_from_bit().
            bitstring = [(bits >> i) & 1 for i in range(n)]

            bitstring_str = "".join(str(b) for b in bitstring)

            cost_qubo = fh.cost_from_bit(bitstring)

            # Diagonal Pauli expectation: Z_i eigenvalue = 1 - 2*x_i
            z = np.array([1.0 - 2.0 * b for b in bitstring])
            pauli_exp = 0.0
            for label, coeff in terms.items():
                if label == "":
                    pauli_exp += coeff
                elif " " not in label:
                    pauli_exp += coeff * z[int(label[1:])]
                else:
                    p = label.split()
                    pauli_exp += coeff * z[int(p[0][1:])] * z[int(p[1][1:])]

            err       = abs(cost_qubo - pauli_exp)
            max_error = max(max_error, err)

            if cost_qubo < min_cost - 1e-12:
                min_cost      = cost_qubo
                ground_states = [bitstring]
            elif abs(cost_qubo - min_cost) < 1e-12:
                ground_states.append(bitstring)

            all_rows.append({
                "bitstring":     bitstring,
                "bitstring_str": bitstring_str,
                "cost_qubo":     cost_qubo,
                "pauli_exp":     pauli_exp,
                "error":         err,
            })

            within_limit = (max_display is None) or (bits < max_display)
            if verbose and (within_limit or err > 1e-8):
                flag = "  ← ERROR" if err > 1e-8 else ""
                print(f"  {bitstring_str:>{n}}  {cost_qubo:>12.3f}  "
                      f"{pauli_exp:>12.3f}  {err:>10.2e}{flag}")

        passed = max_error < 1e-8
        if verbose:
            status = "PASSED ✓" if passed else "FAILED ✗"
            print(f"\n  Max |error| over all {2**n} states : {max_error:.2e}   [{status}]")
            print(f"  Ground-state energy              : {min_cost:.3f}")
            print(f"  Degenerate ground states         : {len(ground_states)}")
            if ground_states:
                gs_str = "".join(str(b) for b in ground_states[0])
                print(f"  Ground-state bitstring (example) : {ground_states[0]}"
                      f"  →  display: \"{gs_str}\"")
            print(f"{'═'*68}\n")

        return {
            "max_error":     max_error,
            "n_states":      2 ** n,
            "passed":        passed,
            "min_cost":      min_cost,
            "ground_states": ground_states,
            "all_rows":      all_rows,
        }

    def summary(self) -> None:
        """Print a compact overview of the Pauli operator."""
        print(f"\n{'─'*56}")
        print(f"  QCTD → Pauli-Z Operator  |  QCTDPauliMapper")
        print(f"{'─'*56}")
        print(f"  Qubits              : {self.n_qubits}")
        print(f"  Hilbert-space dim   : 2^{self.n_qubits} = {2**self.n_qubits:,}")
        print(f"  Total Pauli terms   : {len(self.terms)}")
        print(f"    Identity (const)  : {self.n_identity}")
        print(f"    Single-qubit Z    : {self.n_single_z}")
        print(f"    Two-body ZZ       : {self.n_zz}")
        print(f"\n  Pauli coefficients:")
        for k, v in sorted(self.terms.items(), key=lambda x: (len(x[0]), x[0])):
            print(f"    {k:>16} : {v:+.3f}")
        print(f"{'─'*56}\n")


# ---------------------------------------------------------------------------
# Qiskit Aer local simulation helper
# ---------------------------------------------------------------------------

def run_aer_statevector(
    sparse_pauli_op,
    n_qubits: int,
    ansatz_circuit=None,
    shots: int = 4096,
) -> Dict:
    """
    Run a Qiskit Aer statevector simulation and return bitstring statistics.

    If ansatz_circuit is None, uses the uniform superposition H^⊗n |0⟩ as a
    placeholder for smoke-testing operator construction.

    Returns
    -------
    dict:
        "bitstring_counts"  : dict {bitstring_str: int}
        "expectation_value" : float  (exact statevector expectation)

    Note
    ----
    Qiskit measurement bitstrings are big-endian (qubit 0 rightmost). Reverse
    before passing to cost_from_bit():
        bits_qctd = [int(b) for b in reversed(bitstring_str)]
    """
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
        from qiskit_aer import AerSimulator
    except ImportError as exc:
        raise ImportError(
            "qiskit and qiskit-aer are required.  "
            "Install with:  pip install qiskit qiskit-aer"
        ) from exc

    if ansatz_circuit is None:
        qc = QuantumCircuit(n_qubits)
        qc.h(range(n_qubits))
    else:
        qc = ansatz_circuit

    sv      = Statevector.from_instruction(qc)
    exp_val = float(sv.expectation_value(sparse_pauli_op).real)

    qc_meas = qc.copy()
    qc_meas.measure_all()
    sim     = AerSimulator(method="statevector")
    job     = sim.run(qc_meas, shots=shots)
    counts  = job.result().get_counts()

    return {"bitstring_counts": counts, "expectation_value": exp_val}