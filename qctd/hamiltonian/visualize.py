from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Type

import matplotlib.pyplot as plt
import numpy as np

try:
    from .fullH import FullHamiltonian, DEFAULT_TRANSLATIONS
except ImportError:
    from fullH import FullHamiltonian, DEFAULT_TRANSLATIONS  # type: ignore

try:
    from .reducedH import ReducedHamiltonian
except ImportError:
    try:
        from reducedH import ReducedHamiltonian  # type: ignore
    except ImportError:
        ReducedHamiltonian = None  # type: ignore


DEFAULT_TRANSLATIONS_2D: Tuple[Tuple[float, ...], ...] = DEFAULT_TRANSLATIONS[2]


@dataclass
class ScalingPoint:
    N: int
    wyckoff: List[str]
    wyckoff_mode: str
    N_orbit: int
    N_total: int
    model: str = "full"
    wyckoff_class_id: Optional[int] = None
    n_classes: Optional[int] = None
    build_time_s: float = 0.0
    N_connectivity_slack: int = 0
    N_dimension_slack: int = 0
    N_and: int = 0
    N_aux: int = field(init=False)
    N_slack: int = field(init=False)

    def __post_init__(self) -> None:
        self.N_aux = self.N_total - self.N_orbit
        self.N_slack = self.N_aux


class QubitScalingVisualizer:
    """
    Qubit-count scaling scan over N.

    model:
      "full"       use FullHamiltonian from fullH.py.
      "reduced"    use ReducedHamiltonian from reducedH.py.

    selection:
      "default_class"  delegate Wyckoff choice to the selected Hamiltonian's
                       built-in class selection.
      "first_single"   first single Wyckoff position with multiplicity == N.
                       If no valid single sector builds, falls back to
                       "default_class".
    """

    def __init__(
        self,
        N_c: int,
        space_group: int | str,
        N_min: int = 1,
        N_max: int = 10,
        translations: Optional[Sequence[Sequence[float]]] = None,
        dimension: Optional[str] = None,
        use_connectivity: bool = True,
        selection: str = "default_class",
        model: str = "full",
        hamiltonian_cls: Optional[Type[FullHamiltonian]] = None,
        verbose: bool = True,
    ):
        if N_min < 1:
            raise ValueError("N_min must be >= 1.")
        if N_max < N_min:
            raise ValueError("N_max must be >= N_min.")
        if selection not in ("default_class", "first_single"):
            raise ValueError("selection must be 'default_class' or 'first_single'.")

        self.N_c = N_c
        self.space_group = space_group
        self.N_min = int(N_min)
        self.N_max = int(N_max)
        self.translations = list(translations) if translations is not None else None
        self.dimension = dimension
        self.use_connectivity = bool(use_connectivity)
        self.selection = selection
        self.model = str(model).strip().lower()
        self.hamiltonian_cls = self._resolve_hamiltonian_cls(hamiltonian_cls)
        self.verbose = bool(verbose)
        self.points: List[ScalingPoint] = []

    def _resolve_hamiltonian_cls(
        self,
        hamiltonian_cls: Optional[Type[FullHamiltonian]],
    ) -> Type[FullHamiltonian]:
        if hamiltonian_cls is not None:
            self.model = getattr(hamiltonian_cls, "__name__", "custom")
            return hamiltonian_cls

        if self.model in ("full", "fullhamiltonian"):
            self.model = "full"
            return FullHamiltonian

        if self.model in ("reduced", "reducedhamiltonian"):
            if ReducedHamiltonian is None:
                raise ImportError(
                    "ReducedHamiltonian could not be imported. Make sure "
                    "qctd/hamiltonian/reducedH.py exists and defines ReducedHamiltonian."
                )
            self.model = "reduced"
            return ReducedHamiltonian  # type: ignore[return-value]

        raise ValueError("model must be 'full' or 'reduced'.")

    # ── Wyckoff selection strategies ─────────────────────────────────────────

    def _single_wyckoff_labels(self, N: int) -> List[str]:
        from pyxtal.symmetry import Group

        normalised_sg = self.hamiltonian_cls._normalise_space_group(self.space_group)
        if not isinstance(normalised_sg, int):
            raise ValueError(f"space_group={self.space_group!r} must resolve to an integer.")

        group = Group(normalised_sg, dim=3)
        sorted_wps = sorted(
            group.Wyckoff_positions,
            key=lambda wp: (int(wp.multiplicity), str(wp.letter)),
        )
        return [
            f"{wp.multiplicity}{wp.letter}"
            for wp in sorted_wps
            if int(wp.multiplicity) == N
        ]

    def _new_hamiltonian(self, N: int, wyckoff: Optional[List[str]]) -> FullHamiltonian:
        return self.hamiltonian_cls(
            N=N,
            N_c=self.N_c,
            space_group=self.space_group,
            wyckoff=wyckoff,
            translations=self.translations,
            dimension=self.dimension,
            use_connectivity=self.use_connectivity,
        )

    @staticmethod
    def _count_auxiliary_qubits(h) -> Dict[str, int]:
        names = list(getattr(h, "variable_names", []))
        n_orbit = int(getattr(h, "N_orbit", 0))
        n_total = int(getattr(h, "N_total", len(names)))
        n_conn_slack = sum(
            1 for name in names
            if name.startswith("conn_") and "_slack_" in name
        )
        n_dim_slack = sum(
            1 for name in names
            if name.startswith("dimension_slack_")
        )
        n_and = len(getattr(h, "and_vars", []))
        return {
            "N_aux": n_total - n_orbit,
            "N_connectivity_slack": n_conn_slack,
            "N_dimension_slack": n_dim_slack,
            "N_and": n_and,
        }

    def _scaling_point_from_hamiltonian(
        self,
        N: int,
        h,
        wyckoff_mode: str,
        build_time_s: float,
    ) -> ScalingPoint:
        aux = self._count_auxiliary_qubits(h)
        classes = getattr(h, "wyckoff_class", None) if wyckoff_mode == "default-class" else None
        return ScalingPoint(
            N=N,
            wyckoff=list(h.resolved_wyckoff),
            wyckoff_mode=wyckoff_mode,
            N_orbit=h.N_orbit,
            N_total=h.N_total,
            model=self.model,
            wyckoff_class_id=getattr(h, "resolved_wyckoff_class", None),
            n_classes=len(classes) if classes is not None else None,
            build_time_s=build_time_s,
            N_connectivity_slack=aux["N_connectivity_slack"],
            N_dimension_slack=aux["N_dimension_slack"],
            N_and=aux["N_and"],
        )

    def _build_point_first_single(self, N: int) -> Optional[ScalingPoint]:
        for label in self._single_wyckoff_labels(N):
            t0 = time.perf_counter()
            try:
                h = self._new_hamiltonian(N, wyckoff=[label])
            except ValueError:
                continue
            dt = time.perf_counter() - t0
            return self._scaling_point_from_hamiltonian(
                N=N,
                h=h,
                wyckoff_mode="single",
                build_time_s=dt,
            )
        return None

    def _build_point_default_class(self, N: int) -> ScalingPoint:
        t0 = time.perf_counter()
        h = self._new_hamiltonian(N, wyckoff=None)
        dt = time.perf_counter() - t0
        return self._scaling_point_from_hamiltonian(
            N=N,
            h=h,
            wyckoff_mode="default-class",
            build_time_s=dt,
        )

    def _build_point(self, N: int) -> ScalingPoint:
        if self.selection == "first_single":
            p = self._build_point_first_single(N)
            if p is not None:
                return p
        return self._build_point_default_class(N)

    # ── Scan / table / plot ──────────────────────────────────────────────────

    def run_scan(self, force: bool = False) -> List[ScalingPoint]:
        if not force and self.points:
            return self.points

        points: List[ScalingPoint] = []
        if self.verbose:
            print(
                f"{'N':>3}  {'model':<8}  {'wyckoff':<16}  {'mode':<14}  {'class':>6}  "
                f"{'N_orbit':>8}  {'N_conn':>7}  {'N_dim':>6}  {'N_and':>6}  "
                f"{'N_aux':>7}  {'N_total':>8}  {'time(s)':>8}"
            )
            print("-" * 118)

        for N in range(self.N_min, self.N_max + 1):
            try:
                p = self._build_point(N)
            except ValueError as exc:
                if self.verbose:
                    print(f"{N:>3}  -- skipped: {exc}")
                continue
            points.append(p)
            if self.verbose:
                cls = "" if p.wyckoff_class_id is None else f"{p.wyckoff_class_id}/{p.n_classes}"
                print(
                    f"{p.N:>3}  {p.model:<8}  {'+'.join(p.wyckoff):<16}  {p.wyckoff_mode:<14}  {cls:>6}  "
                    f"{p.N_orbit:>8}  {p.N_connectivity_slack:>7}  {p.N_dimension_slack:>6}  "
                    f"{p.N_and:>6}  {p.N_aux:>7}  {p.N_total:>8}  {p.build_time_s:>8.3f}"
                )

        self.points = points
        return points

    def plot_scaling(
        self,
        save_dir: Optional[str] = None,
        filename: Optional[str] = None,
        log_scale: bool = True,
        annotate_wyckoff: bool = True,
        show_auxiliary: bool = True,
        figsize: Tuple[float, float] = (8.0, 5.5),
        dpi: int = 160,
        title_fontsize: int = 14,
        label_fontsize: int = 13,
        tick_fontsize: int = 11,
        legend_fontsize: int = 11,
        annotation_fontsize: int = 9,
    ) -> plt.Figure:
        points = self.run_scan()
        if not points:
            raise ValueError("No scaling points were built; all N values failed.")

        Ns = np.asarray([p.N for p in points], dtype=float)

        if filename is None:
            filename = f"qubit_scaling_N_{self.model}.png"

        fig, ax = plt.subplots(figsize=figsize)

        def positive_xy(y_values):
            y = np.asarray(y_values, dtype=float)
            if log_scale:
                mask = y > 0.0
            else:
                mask = np.ones_like(y, dtype=bool)
            return Ns[mask], y[mask]

        def plot_line_only(y_values, label: str, color: str, marker: str, linewidth: float = 2.0):
            x_plot, y_plot = positive_xy(y_values)
            if len(x_plot) == 0:
                return
            ax.plot(
                x_plot,
                y_plot,
                marker=marker,
                linewidth=linewidth,
                markersize=6,
                color=color,
                label=label,
                zorder=3,
            )

        total_values = [p.N_total for p in points]
        orbit_values = [p.N_orbit for p in points]
        aux_values = [p.N_aux for p in points]

        plot_line_only(
            total_values,
            label="Total qubits  (orbit + auxiliary)",
            color="#d62728",
            marker="o",
            linewidth=2.0,
        )
        plot_line_only(
            orbit_values,
            label="Orbit qubits  (physical edge-orbit variables)",
            color="#1f77b4",
            marker="s",
            linewidth=2.0,
        )

        if show_auxiliary and any(p.N_aux > 0 for p in points):
            plot_line_only(
                aux_values,
                label="Auxiliary qubits",
                color="#2ca02c",
                marker="^",
                linewidth=1.8,
            )

        mode_str = (
            "min-qubit equivalence class"
            if self.selection == "default_class"
            else "first single-multiplicity Wyckoff sector"
        )
        model_str = "ReducedHamiltonian" if self.model == "reduced" else "FullHamiltonian"

        ax.set_xlabel("Number of asymmetric-unit nodes  N", fontsize=label_fontsize)
        ax.set_ylabel("Number of qubits", fontsize=label_fontsize)
        ax.set_title(
            f"QCTD qubit count vs. N  ({model_str})\n"
            f"(N_c = {self.N_c}, space group = {self.space_group}, {mode_str})",
            fontsize=title_fontsize,
        )

        ax.set_xticks(Ns.astype(int))
        ax.tick_params(axis="both", labelsize=tick_fontsize)

        if log_scale:
            ax.set_yscale("log")
            positive_values = []
            for values in (total_values, orbit_values, aux_values):
                positive_values.extend([v for v in values if v > 0])
            if positive_values:
                ymin = max(0.8, min(positive_values) * 0.7)
                ymax = max(positive_values) * 1.35
                ax.set_ylim(ymin, ymax)

        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=legend_fontsize, framealpha=0.95)

        if annotate_wyckoff:
            for p in points:
                ax.annotate(
                    "+".join(p.wyckoff),
                    xy=(p.N, p.N_total),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=annotation_fontsize,
                    color="#555555",
                    zorder=4,
                )

        fig.tight_layout()

        if save_dir is not None:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / filename
            fig.savefig(out_path, dpi=dpi)
            if self.verbose:
                print(f"Saved plot to {out_path}")

        plt.close(fig)
        return fig

    def to_table(self) -> List[dict]:
        return [
            {
                "N": p.N,
                "model": p.model,
                "wyckoff": "+".join(p.wyckoff),
                "wyckoff_mode": p.wyckoff_mode,
                "wyckoff_class_id": p.wyckoff_class_id,
                "n_classes": p.n_classes,
                "N_orbit": p.N_orbit,
                "N_connectivity_slack": p.N_connectivity_slack,
                "N_dimension_slack": p.N_dimension_slack,
                "N_and": p.N_and,
                "N_aux": p.N_aux,
                "N_slack": p.N_slack,
                "N_total": p.N_total,
                "build_time_s": p.build_time_s,
            }
            for p in self.run_scan()
        ]


def plot_shot_histogram(
    ansatz,
    optimal_point,
    solver,
    n_shots: int = 100_000,
    seed: int = 42,
    save_dir: Optional[str] = None,
    filename: str = "shot_histogram.png",
    show: bool = True,
    figsize: Tuple[float, float] = (9.0, 5.0),
    title_fontsize: int = 13,
    label_fontsize: int = 12,
    tick_fontsize: int = 11,
    dpi: int = 160,
    *,
    prob_threshold: Optional[float] = None,
    cost_max: Optional[float] = None,
    known_min: Optional[float] = None,
    categorical: bool = False,
    return_data: bool = False,
) -> plt.Figure:
    from qiskit_aer.primitives import SamplerV2

    circuit = ansatz.remove_final_measurements(inplace=False)
    bound = circuit.assign_parameters(optimal_point).measure_all(inplace=False)
    counts: dict = SamplerV2(seed=seed).run([bound], shots=n_shots).result()[0].data.meas.get_counts()

    total = sum(counts.values())
    cost_prob: dict = defaultdict(float)
    for bitstring, count in counts.items():
        cost_prob[solver.cost_from_bit([int(b) for b in reversed(bitstring)])] += count / total

    if known_min is None:
        known_min = getattr(solver, "min_cost", None)
    if known_min is None or not np.isfinite(known_min):
        known_min = min(cost_prob) if cost_prob else None

    items = sorted(cost_prob.items())
    if cost_max is not None:
        items = [(c, p) for c, p in items if c <= cost_max]
    if prob_threshold is not None:
        items = [(c, p) for c, p in items if p >= prob_threshold]
    if not items:
        raise ValueError("All bars filtered out; relax prob_threshold / cost_max.")

    disp_costs = [c for c, _ in items]
    disp_probs = [p for _, p in items]
    shown_mass = sum(disp_probs)
    hidden_mass = 1.0 - shown_mass

    fig, ax = plt.subplots(figsize=figsize)

    if categorical:
        x = np.arange(len(disp_costs))
        ax.bar(x, disp_probs, width=0.8, color="#1f77b4", alpha=0.85, label="Shot probability")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{c:.1f}" for c in disp_costs],
            rotation=60,
            ha="right",
            fontsize=max(7, tick_fontsize - 3),
        )
        if known_min is not None and known_min in disp_costs:
            k = disp_costs.index(known_min)
            ax.bar(
                [k],
                [disp_probs[k]],
                width=0.8,
                color="#d62728",
                alpha=0.95,
                label=f"Known minimum  (cost = {known_min:.2f})",
            )
    else:
        if len(disp_costs) > 1:
            gaps = np.diff(np.sort(disp_costs))
            gaps = gaps[gaps > 1e-9]
            bar_width = 0.8 * gaps.min() if gaps.size else 1.0
        else:
            bar_width = 1.0
        ax.bar(
            disp_costs,
            disp_probs,
            width=bar_width,
            color="#1f77b4",
            alpha=0.85,
            label="Shot probability",
        )
        if known_min is not None and known_min in cost_prob and (
            cost_max is None or known_min <= cost_max
        ):
            ax.bar(
                [known_min],
                [cost_prob[known_min]],
                width=bar_width,
                color="#d62728",
                alpha=0.95,
                label=f"Known minimum  (cost = {known_min:.2f})",
            )

    ax.set_xlabel("Hamiltonian cost", fontsize=label_fontsize)
    ax.set_ylabel("Probability", fontsize=label_fontsize)

    filt_bits = []
    if cost_max is not None:
        filt_bits.append(f"cost \u2264 {cost_max:g}")
    if prob_threshold is not None:
        filt_bits.append(f"p \u2265 {prob_threshold:g}")
    filt_str = ("  |  filter: " + ", ".join(filt_bits)) if filt_bits else ""

    peak_cost = disp_costs[int(np.argmax(disp_probs))]
    ax.set_title(
        f"Shot-based measurement distribution  (n_shots = {n_shots:,},  seed = {seed})\n"
        f"Peak cost = {peak_cost:.2f}  |  "
        f"Known minimum = {f'{known_min:.2f}' if known_min is not None else 'N/A'}  |  "
        f"shown = {shown_mass:.3f}, hidden = {hidden_mass:.3f}{filt_str}",
        fontsize=title_fontsize,
    )
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    ax.legend(fontsize=tick_fontsize)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    fig.tight_layout()

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / filename, dpi=dpi)
        print(f"Saved to {out_dir / filename}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    if return_data:
        data = {
            "counts": dict(counts),
            "cost_prob": dict(cost_prob),
            "displayed": {c: p for c, p in items},
            "shown_mass": shown_mass,
            "hidden_mass": hidden_mass,
            "known_min": known_min,
        }
        return fig, data
    return fig