# QCTD — Quantum Computing-based Crystalline Topology Design

[![Python](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/) [![License](https://img.shields.io/badge/license-MIT-green)](LICENSE) ![Platform](https://img.shields.io/badge/platform-linux%20%7C%20macOS-lightgrey)

QCTD is a hybrid quantum-classical framework for designing periodic crystalline topologies for porous materials. It encodes the crystal topology design problem as a combinatorial optimization cost function, solves it with both quantum and classical algorithms, and outputs periodic crystalline nets in CGD format compatible with tools such as RCSR and pormake.

------

## Table of contents

- [Project objective](#project-objective)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Citation](#citation)

------

## Project objective

Periodic crystalline topologies form the abstract scaffolding that fixes the geometry and connectivity of crystalline porous materials (MOFs, COFs). Discovering topologies beyond the ~3,000 catalogued in RCSR requires searching an exponentially large space of candidate node, edge configurations.

QCTD approaches this as a hybrid quantum-classical optimization:

1. **Model** an infinite crystal as a finite voltage graph on a periodic unit cell, using space-group symmetry to group candidate edges into orbit variables.
2. **Encode** the design constraints (coordination number, connectivity, dimensionality) as a native QUBO — quadratic in the binary variables, with no higher-order terms.
3. **Solve** the QUBO with classical solvers (brute force, simulated annealing) for benchmarking and quantum solvers (e.g. Qiskit/IBM) for scaling.
4. **Output** discovered topologies as CGD files for downstream crystallographic tools (RCSR, EPINET, pormake).

------

## Installation

Use Python 3.11. The following commands create a Conda environment and install the dependencies for QCTD and both example notebooks.

```bash
git clone https://github.com/shinyoung3/QCTD.git
cd QCTD
conda create -n qctd-env python=3.11
conda activate qctd-env
python -m pip install -r requirements.txt
```

Run the examples from the repository root so Python can import the local `qctd` package.

------

## Quick start

In VS Code with the Python and Jupyter extensions, open the `QCTD` folder, select `qctd-env` as the notebook kernel, and choose **Run All**.

- [Reconstruct the honeycomb net](test_qctd.ipynb) compares exact enumeration with Sampling VQE and saves the validated `hcb` net to `example_outputs/hcb/`.
- [Search the PORMAKE library](topo_search.ipynb) reconstructs `bcu`, compares it with reference nets, and saves CGD and CIF files to `example_outputs/bcu/`.

PORMAKE creates or replaces `runtime.log` in the working directory when imported.

### Build a Hamiltonian and solve classically

```python
from qctd import FullHamiltonian

# Two three-connected nodes in P6/mmm (No. 191)
fh = FullHamiltonian(N=2, N_c=3, space_group=191, wyckoff=["2c"], dimension="2d")

fh.run()             # brute-force search (skipped above 25 qubits)
print(fh.result)     # all minimum-cost bitstrings
```

`ReducedHamiltonian` (from `qctd.hamiltonian.reducedH`) offers the same interface with a slack-free connectivity term for larger cases.

### Simulated annealing

```python
fh.run_sa(steps=200_000, T_init=10.0, T_final=0.01)
```

### Convert to Pauli-Z / Ising form

```python
from qctd.quantum.pauli_mapping import QCTDPauliMapper

mapper = QCTDPauliMapper(fh)
mapper.summary()               # print Pauli coefficients and term counts
report = mapper.validate()     # cross-check the mapping against the QUBO costs

sparse_op  = mapper.to_sparse_pauli_op()  # Qiskit SparsePauliOp
scaled     = mapper.rescaled_terms(scale=0.05)   # rescale to hardware energy scale

# Embed logical qubits onto physical indices (map must cover every logical qubit)
hw_terms   = mapper.remap_qubits({i: i for i in range(mapper.n_qubits)})
```

These Pauli terms form the cost function fed to Qiskit/IBM or any other quantum-computing-based workflow.

------

## Citation

If you use QCTD in your research, please cite the following paper.

Shinyoung Kang and Jihan Kim.  
**Quantum Computing-Based Discovery of Crystalline Network Topologies.**  
*arXiv:2612.44228* (2026).  
[arXiv](https://arxiv.org/abs/2612.44228) | [PDF](https://arxiv.org/pdf/2612.44228)
