"""
Source code to create Fig. 6 and Fig. 7

This script contains entanglement generation rate calculations,
optimisation over graph-state size, CSV export, and plotting.  
Run:
    python entanglement_gen_rate.py

Outputs are written to ./outputs by default.
"""

from __future__ import annotations

import csv
import itertools
from math import ceil, comb, factorial as fact
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter


C_KM_PER_NS = 2.0e5 / 1.0e9

# Gate-time parameters, in ns.
EMITTER_INIT = 1.0
EMITTER_H = 1.0
EMITTER_EMIT_PHOTON = 2.0
PHOTON_EMISSION_BUFFER = 1.0
EMITTER_MEASURE = 20.0


class LBSMRateModel:
    """Rate model for static, dynamic, and adaptive tree-based LBSM schemes."""

    def __init__(
        self,
        num_repeater: int,
        total_distance: float,
        T_CZ: float,
        tree_vec: list[int] | tuple[int, ...],
        p_loss_length: float = 0.2,
        QFC_loss: float = 0,
        detector_eff: float = 1.0,
        collection_eff: float = 0.85,
    ) -> None:
        self.num_repeater = int(num_repeater)
        self.total_distance = float(total_distance)
        self.T_CZ = float(T_CZ)
        self.tree_vec = self._validate_tree(tree_vec)
        self.p_loss_length = float(p_loss_length)
        self.QFC_loss = float(QFC_loss)
        self.detector_eff = float(detector_eff)
        self.collection_eff = float(collection_eff)

        qchannel_length = self.total_distance / (2.0 * (self.num_repeater + 1.0))
        fiber_prob_loss = 1.0 - (1.0 - self.QFC_loss) * 10.0 ** (
            -qchannel_length * self.p_loss_length / 10.0
        )
        self.prob_ph = self.collection_eff * (1.0 - fiber_prob_loss) * self.detector_eff

    @staticmethod
    def _validate_tree(tree_vec: list[int] | tuple[int, ...]) -> list[int]:
        if len(tree_vec) not in (2, 3):
            raise ValueError("Only two-level [b0,b1] and three-level [b0,b1,b2] trees are supported.")
        out = [int(x) for x in tree_vec]
        if any(x <= 0 for x in out):
            raise ValueError("All tree branching parameters must be positive integers.")
        return out

    @staticmethod
    def lbsm_pair_size(tree_vec: list[int] | tuple[int, ...]) -> int:
        if len(tree_vec) == 2:
            b0, b1 = tree_vec
            return 2 * (b0 + b0 * b1)
        if len(tree_vec) == 3:
            b0, b1, b2 = tree_vec
            return 2 * (b0 + b0 * b1 + b0 * b1 * b2)
        raise ValueError("Only two-level and three-level trees are supported.")

    def cal_gs_time(self) -> float:
        """Generation time of one LBSM graph state, in ns."""
        cycle1 = EMITTER_INIT + EMITTER_EMIT_PHOTON + PHOTON_EMISSION_BUFFER
        if len(self.tree_vec) == 2:
            b0, b1 = self.tree_vec
            cycle2 = cycle1 * b1 + self.T_CZ + EMITTER_EMIT_PHOTON + PHOTON_EMISSION_BUFFER + EMITTER_H + EMITTER_MEASURE
            return cycle2 * b0 + self.T_CZ + EMITTER_MEASURE

        b0, b1, b2 = self.tree_vec
        cycle2 = cycle1 * b2 + self.T_CZ + EMITTER_EMIT_PHOTON + PHOTON_EMISSION_BUFFER + EMITTER_H + EMITTER_MEASURE
        cycle3 = cycle2 * b1 + self.T_CZ + EMITTER_EMIT_PHOTON + PHOTON_EMISSION_BUFFER + EMITTER_H + EMITTER_MEASURE
        return cycle3 * b0 + self.T_CZ + EMITTER_MEASURE

    def cal_exact_prob_lbsm_static(self) -> float:
        d = len(self.tree_vec)
        tree_vec = self.tree_vec
        eta = self.prob_ph
        Dxx = eta**2 / 2.0
        Dzz = eta**2

        Szz = [0.0 for _ in range(d + 1)]
        Izz = [0.0 for _ in range(d + 1)]
        Mzz = [0.0 for _ in range(d + 1)]
        Mzz[d] = Dzz

        for k in range(d - 1, 0, -1):
            if k == d - 1:
                Szz[k] = Dxx
            else:
                Szz[k] = Dxx * (Mzz[k + 2] ** tree_vec[k + 1])
            Izz[k] = 1.0 - (1.0 - Szz[k]) ** tree_vec[k]
            Mzz[k] = Dzz + (1.0 - Dzz) * Izz[k]

        prob_lbsm = 0.0
        b0 = tree_vec[0]
        for m_c in range(1, b0 + 1):
            for m_p in range(b0 - m_c + 1):
                m_f = b0 - m_c - m_p
                prob_Mzz_logic_f = Izz[1] ** m_f
                prob_Mxx_logic_c = 1.0 - (1.0 - (Mzz[2] ** tree_vec[1])) ** m_c
                multinom = fact(b0) / (fact(m_c) * fact(m_p) * fact(m_f))
                prob_bsm_cpf = multinom * (eta**2 / 2.0) ** (m_c + m_p) * (1.0 - eta**2) ** m_f
                prob_lbsm += prob_bsm_cpf * prob_Mzz_logic_f * prob_Mxx_logic_c
        return prob_lbsm

    def cal_exact_prob_lbsm_dynamic(self) -> float:
        d = len(self.tree_vec)
        tree_vec = self.tree_vec
        eta = self.prob_ph
        Dxx = eta**2 / 2.0
        Dzz = eta**2

        Sz = [0.0 for _ in range(d + 1)]
        Iz = [0.0 for _ in range(d + 1)]
        Mz = [0.0 for _ in range(d + 1)]
        Izz = [0.0 for _ in range(d + 1)]
        Mzz = [0.0 for _ in range(d + 1)]
        Mz[d] = eta
        Mzz[d] = Dzz

        for k in range(d - 1, 0, -1):
            if k == d - 1:
                Sz[k] = eta
            else:
                Sz[k] = eta * (Mz[k + 2] ** tree_vec[k + 1])
            Iz[k] = 1.0 - (1.0 - Sz[k]) ** tree_vec[k]
            Mz[k] = eta + (1.0 - eta) * Iz[k]
            Izz[k] = Iz[k] ** 2
            Mzz[k] = Dzz + (1.0 - Dzz) * Izz[k]

        prob_lbsm = 0.0
        b0 = tree_vec[0]
        for m_c in range(1, b0 + 1):
            for m_p in range(b0 - m_c + 1):
                m_f = b0 - m_c - m_p
                prob_Mzz_logic_f = Izz[1] ** m_f
                prob_Mxx_logic_c = 1.0 - (1.0 - (Mzz[2] ** tree_vec[1])) ** m_c
                multinom = fact(b0) / (fact(m_c) * fact(m_p) * fact(m_f))
                prob_bsm_cpf = multinom * (eta**2 / 2.0) ** (m_c + m_p) * (1.0 - eta**2) ** m_f
                prob_lbsm += prob_bsm_cpf * prob_Mzz_logic_f * prob_Mxx_logic_c
        return prob_lbsm

    def cal_exact_prob_lbsm_adaptive(self) -> float:
        d = len(self.tree_vec)
        tree_vec = self.tree_vec
        eta = self.prob_ph

        Sz = [0.0 for _ in range(d + 1)]
        Iz = [0.0 for _ in range(d + 1)]
        Mz = [0.0 for _ in range(d + 1)]
        Mz[d] = eta

        for k in range(d - 1, 0, -1):
            if k == d - 1:
                Sz[k] = eta
            else:
                Sz[k] = eta * (Mz[k + 2] ** tree_vec[k + 1])
            Iz[k] = 1.0 - (1.0 - Sz[k]) ** tree_vec[k]
            Mz[k] = eta + (1.0 - eta) * Iz[k]

        Pxx_logical = (eta**2 / 2.0) * (Mz[2] ** (2 * tree_vec[1]))
        prob_lbsm = 0.0
        b0 = tree_vec[0]
        for i in range(b0):
            term = 0.0
            for j in range(i + 1):
                term += comb(i, j) * (1.0 - eta**2) ** j * (eta**2 / 2.0) ** (i - j) * (Iz[1] ** (2 * j))
            prob_lbsm += term * Pxx_logical * (Mz[1] ** (b0 - i - 1))
        return prob_lbsm

    def cal_repeater_rate(self, scheme: str) -> tuple[float, int, float, float, int]:
        scheme_to_probability = {
            "static": self.cal_exact_prob_lbsm_static,
            "dynamic": self.cal_exact_prob_lbsm_dynamic,
            "adaptive": self.cal_exact_prob_lbsm_adaptive,
        }
        if scheme not in scheme_to_probability:
            raise ValueError("scheme must be 'static', 'dynamic', or 'adaptive'.")

        T_gs = self.cal_gs_time()
        L0 = self.total_distance / (self.num_repeater + 1)
        qubits_per_end = 1 + ceil((self.total_distance - L0) / C_KM_PER_NS / T_gs)
        matter_qubit = qubits_per_end
        prob_repeater_chain = scheme_to_probability[scheme]() ** (self.num_repeater + 1)
        repeater_rate_hz = prob_repeater_chain / T_gs * 1.0e9
        return repeater_rate_hz, matter_qubit, T_gs, prob_repeater_chain, qubits_per_end


# -----------------------------------------------------------------------------
# RGS rate utilities.
# -----------------------------------------------------------------------------

def rgs_size(m: int, b0: int, b1: int) -> int:
    return (b0 + b0 * b1) * 2 * m + 2 * m


def rgs_generation_time(b0: int, b1: int, m: int, T_CZ: float = 100.0) -> float:
    emitter_init_prog_period = EMITTER_INIT + EMITTER_H + T_CZ
    level1_subtree_duration = (
        emitter_init_prog_period
        + (EMITTER_EMIT_PHOTON + PHOTON_EMISSION_BUFFER) * (b1 + 1)
        + EMITTER_H
        + EMITTER_MEASURE
    )
    apeqr_clock_period = level1_subtree_duration * (b0 + 1) + T_CZ + EMITTER_MEASURE
    return apeqr_clock_period * 2 * m


def single_photon_survival(
    length_km: float,
    p_loss_length: float,
    QFC_loss: float,
    detector_eff: float,
    collection_eff: float,
) -> float:
    fiber_prob_loss = 1.0 - (1.0 - QFC_loss) * 10.0 ** (-length_km * p_loss_length / 10.0)
    return collection_eff * (1.0 - fiber_prob_loss) * detector_eff


def repeaterless_rate(
    total_distance: float,
    p_loss_length: float = 0.2,
    QFC_loss: float = 0.0,
    detector_eff: float = 1.0,
    collection_eff: float = 1.0,
) -> float:
    survival = single_photon_survival(total_distance / 2.0, p_loss_length, QFC_loss, detector_eff, collection_eff)
    return (survival**2) / 2.0 / (total_distance / C_KM_PER_NS) * 1.0e9


def cal_exact_prob_rgs(
    m: int,
    b0: int,
    b1: int,
    total_distance: float,
    num_repeater: int,
    p_loss_length: float,
    QFC_loss: float,
    detector_eff: float,
    collection_eff: float,
) -> float:
    qchannel_length = total_distance / (2.0 * (num_repeater + 1.0))
    eta = single_photon_survival(qchannel_length, p_loss_length, QFC_loss, detector_eff, collection_eff)
    prob_bsm = eta**2 / 2.0
    prob_meas_x = eta
    prob_meas_z = eta

    Mz2 = prob_meas_z
    s1 = prob_meas_x
    r1 = 1.0 - (1.0 - s1) ** b1
    Mz1 = prob_meas_z + (1.0 - prob_meas_z) * r1
    s0 = prob_meas_x * Mz2**b1
    Mx_logical = 1.0 - (1.0 - s0) ** b0
    Mz_logical = Mz1**b0

    prob_two_repeaters = (1.0 - (1.0 - prob_bsm) ** m) * (Mx_logical**2) * (Mz_logical ** (2 * m - 2))
    prob_repeater_end_node = (1.0 - (1.0 - prob_bsm) ** m) * Mx_logical * (Mz_logical ** (m - 1))
    return (prob_repeater_end_node**2) * (prob_two_repeaters ** (num_repeater - 1))


def cal_rgs_repeater_rate(
    m: int,
    b0: int,
    b1: int,
    total_distance: float,
    num_repeater: int,
    T_CZ: float,
    p_loss_length: float,
    QFC_loss: float,
    detector_eff: float,
    collection_eff: float,
) -> tuple[float, int, float, float, int]:
    prob_repeater_chain = cal_exact_prob_rgs(
        m, b0, b1, total_distance, num_repeater, p_loss_length, QFC_loss, detector_eff, collection_eff
    )
    T_gs = rgs_generation_time(b0, b1, m, T_CZ=T_CZ)
    L0 = total_distance / (num_repeater + 1)
    qubits_per_end = m + ceil(L0 / C_KM_PER_NS / T_gs) * m + ceil((total_distance - L0) / C_KM_PER_NS / T_gs)
    matter_qubit = qubits_per_end
    repeater_rate_hz = prob_repeater_chain / T_gs * 1.0e9
    return repeater_rate_hz, matter_qubit, T_gs, prob_repeater_chain, qubits_per_end


# -----------------------------------------------------------------------------
# Optimisation and plotting helpers.
# -----------------------------------------------------------------------------

def normalize_range(values, name: str) -> list[int]:
    if isinstance(values, range):
        out = list(values)
    elif isinstance(values, tuple) and len(values) == 2:
        lo, hi = map(int, values)
        out = list(range(lo, hi + 1))
    else:
        out = [int(v) for v in values]
    if not out or any(v <= 0 for v in out):
        raise ValueError(f"{name} must contain positive integers.")
    return out


def normalize_size_filter(gs_size_range):
    if isinstance(gs_size_range, tuple) and len(gs_size_range) == 2:
        lo, hi = map(int, gs_size_range)
        return lambda size: lo <= int(size) <= hi
    allowed = {int(v) for v in gs_size_range}
    return lambda size: int(size) in allowed


def build_valid_lbsm_trees(
    tree_level: str,
    b0_range,
    b1_range,
    b2_range,
    gs_size_range,
) -> list[list[int]]:
    size_allowed = normalize_size_filter(gs_size_range)
    b0_values = normalize_range(b0_range, "b0_range")
    b1_values = normalize_range(b1_range, "b1_range")

    valid = []
    if tree_level == "two":
        for b0, b1 in itertools.product(b0_values, b1_values):
            tree = [b0, b1]
            if size_allowed(LBSMRateModel.lbsm_pair_size(tree)):
                valid.append(tree)
    elif tree_level == "three":
        b2_values = normalize_range(b2_range, "b2_range")
        for b0, b1, b2 in itertools.product(b0_values, b1_values, b2_values):
            tree = [b0, b1, b2]
            if size_allowed(LBSMRateModel.lbsm_pair_size(tree)):
                valid.append(tree)
    else:
        raise ValueError("tree_level must be 'two' or 'three'.")
    return valid


def build_valid_rgs_trees(m_range, b0_range, b1_range, gs_size_range) -> list[tuple[int, int, int]]:
    size_allowed = normalize_size_filter(gs_size_range)
    valid = []
    for m, b0, b1 in itertools.product(
        normalize_range(m_range, "m_range"),
        normalize_range(b0_range, "rgs_b0_range"),
        normalize_range(b1_range, "rgs_b1_range"),
    ):
        if size_allowed(rgs_size(m, b0, b1)):
            valid.append((m, b0, b1))
    return valid


def short_curve_label(scheme: str, tree_level: str) -> str:
    return {"static": "S", "dynamic": "D", "adaptive": "A"}[scheme] + {"two": "2", "three": "3"}[tree_level]


def optimise_lbsm_curve(
    total_distance: float,
    T_CZ: float,
    valid_trees: list[list[int]],
    num_repeater_list,
    scheme: str,
    p_loss_length: float,
    QFC_loss: float,
    detector_eff: float,
    collection_eff: float,
) -> list[dict]:
    rows = []
    for nr in num_repeater_list:
        best = None
        for tree in valid_trees:
            model = LBSMRateModel(
                num_repeater=nr,
                total_distance=total_distance,
                T_CZ=T_CZ,
                tree_vec=tree,
                p_loss_length=p_loss_length,
                QFC_loss=QFC_loss,
                detector_eff=detector_eff,
                collection_eff=collection_eff,
            )
            rate_hz, matter_qubit, T_gs, prob_repeater_chain, qubits_per_end = model.cal_repeater_rate(scheme)
            rate_per_mq = rate_hz / matter_qubit
            candidate = {
                "num_repeater": nr,
                "collection_eff": collection_eff,
                "QFC_eff": 1.0 - QFC_loss,
                "detector_eff": detector_eff,
                "p_loss_length": p_loss_length,
                "effective_prob_ph": model.prob_ph,
                "best_rate_per_mq": rate_per_mq,
                "best_rate_hz": rate_hz,
                "best_tree": str(tree),
                "graph_size": LBSMRateModel.lbsm_pair_size(tree),
                "T_gs": T_gs,
                "prob_repeater_chain": prob_repeater_chain,
                "qubits_per_end": qubits_per_end,
                "matter_qubit": matter_qubit,
            }
            if best is None or rate_per_mq > best["best_rate_per_mq"]:
                best = candidate
        rows.append(best)
        print(
            f"[{total_distance:g} km, {scheme}] nr={nr}: "
            f"rate/memory={best['best_rate_per_mq']:.3e} Hz, tree={best['best_tree']}, "
            f"size={best['graph_size']}"
        )
    return rows


def optimise_rgs_curve(
    total_distance: float,
    T_CZ: float,
    valid_rgs_trees: list[tuple[int, int, int]],
    num_repeater_list,
    p_loss_length: float,
    QFC_loss: float,
    detector_eff: float,
    collection_eff: float,
) -> list[dict]:
    rows = []
    for nr in num_repeater_list:
        best = None
        for m, b0, b1 in valid_rgs_trees:
            rate_hz, matter_qubit, T_gs, prob_repeater_chain, qubits_per_end = cal_rgs_repeater_rate(
                m=m,
                b0=b0,
                b1=b1,
                total_distance=total_distance,
                num_repeater=nr,
                T_CZ=T_CZ,
                p_loss_length=p_loss_length,
                QFC_loss=QFC_loss,
                detector_eff=detector_eff,
                collection_eff=collection_eff,
            )
            rate_per_mq = rate_hz / matter_qubit
            candidate = {
                "num_repeater": nr,
                "collection_eff": collection_eff,
                "QFC_eff": 1.0 - QFC_loss,
                "detector_eff": detector_eff,
                "p_loss_length": p_loss_length,
                "effective_prob_ph": single_photon_survival(
                    total_distance / (2.0 * (nr + 1.0)), p_loss_length, QFC_loss, detector_eff, collection_eff
                ),
                "best_rate_per_mq": rate_per_mq,
                "best_rate_hz": rate_hz,
                "best_tree": str((m, b0, b1)),
                "graph_size": rgs_size(m, b0, b1),
                "T_gs": T_gs,
                "prob_repeater_chain": prob_repeater_chain,
                "qubits_per_end": qubits_per_end,
                "matter_qubit": matter_qubit,
            }
            if best is None or rate_per_mq > best["best_rate_per_mq"]:
                best = candidate
        rows.append(best)
        print(
            f"[{total_distance:g} km, RGS] nr={nr}: "
            f"rate/memory={best['best_rate_per_mq']:.3e} Hz, params={best['best_tree']}, "
            f"size={best['graph_size']}"
        )
    return rows


CSV_FIELDS = [
    "curve_index",
    "label",
    "scheme",
    "tree_level",
    "total_distance_km",
    "num_repeater",
    "collection_eff",
    "QFC_eff",
    "detector_eff",
    "p_loss_length",
    "effective_prob_ph",
    "best_rate_per_mq",
    "best_rate_hz",
    "best_tree",
    "graph_size",
    "T_gs",
    "prob_repeater_chain",
    "qubits_per_end",
    "matter_qubit",
]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_grouped_rows(path: Path) -> dict[tuple[int, str], list[dict]]:
    grouped = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["curve_index"]), row["label"])
            grouped.setdefault(key, []).append(row)
    return grouped


def format_rate_axis(ax, rate_log_scale: bool) -> None:
    ax.set_xlabel("Number of repeaters", fontsize=11, fontweight="bold")
    ax.set_ylabel("Entanglement generation rate (Hz)", fontsize=11, fontweight="bold")
    ax.grid(True)
    if rate_log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=100))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", labelsize=9)


def plot_rate_csv(
    csv_path: Path,
    output_pdf: Path,
    total_distance: float,
    num_repeater_list,
    p_loss_length: float,
    QFC_loss: float,
    detector_eff: float,
    collection_eff: float,
    rate_log_scale: bool = True,
    ax=None,
    show_repeaterless: bool = True,
    legend_title: str | None = None,
    reverse_legend: bool = False,
):
    grouped = read_grouped_rows(csv_path)
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
    else:
        fig = ax.figure

    for curve_index, label in sorted(grouped):
        rows = sorted(grouped[(curve_index, label)], key=lambda r: int(r["num_repeater"]))
        x = [int(r["num_repeater"]) for r in rows]
        y = [float(r["best_rate_per_mq"]) for r in rows]
        ax.plot(x, y, marker="o", markersize=3, linewidth=1.2, label=label)

    if show_repeaterless:
        r_rl = repeaterless_rate(total_distance, p_loss_length, QFC_loss, detector_eff, collection_eff)
        ax.hlines(
            r_rl,
            xmin=min(num_repeater_list),
            xmax=max(num_repeater_list),
            linestyle="dashed",
            color="black",
            linewidth=1.0,
            label=rf"$R_{{rl}}$={r_rl:.2f} Hz",
        )

    format_rate_axis(ax, rate_log_scale)
    ax.set_xticks(list(num_repeater_list))

    handles, labels = ax.get_legend_handles_labels()
    if reverse_legend:
        handles, labels = handles[::-1], labels[::-1]
    ax.legend(handles, labels, fontsize=7, title=legend_title, title_fontsize=8, loc="best", frameon=True)

    if own_fig:
        fig.tight_layout()
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_pdf, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig, ax


def plot_max_repeater_rate_over_trees_multi_scheme(
    total_distance: float = 50,
    T_CZ: float = 100,
    b0_range=range(1, 50),
    b1_range=range(1, 50),
    b2_range=range(1, 50),
    gs_size_range=(1, 100),
    num_repeater_list=range(1, 12),
    scheme_list=("static", "dynamic", "adaptive", "static", "dynamic", "adaptive"),
    tree_level_list=("two", "two", "two", "three", "three", "three"),
    include_rgs: bool = True,
    rgs_m_range=None,
    rgs_b0_range=None,
    rgs_b1_range=None,
    p_loss_length: float = 0.2,
    QFC_loss: float = 0,
    detector_eff: float = 1.0,
    collection_eff: float = 0.85,
    rate_log_scale: bool = True,
    save_prefix: str | None = None,
    output_dir: str | Path = "outputs",
) -> dict:
    """Optimise and plot the multi-scheme rate comparison for one distance."""
    if len(scheme_list) != len(tree_level_list):
        raise ValueError("scheme_list and tree_level_list must have the same length.")

    output_dir = Path(output_dir)
    prefix = save_prefix or f"multi_scheme_{int(total_distance)}km"
    csv_path = output_dir / f"{prefix}_plot_data.csv"
    pdf_path = output_dir / f"{prefix}_rate_only.pdf"

    rows = []
    for curve_index, (scheme, tree_level) in enumerate(zip(scheme_list, tree_level_list)):
        valid_trees = build_valid_lbsm_trees(tree_level, b0_range, b1_range, b2_range, gs_size_range)
        if not valid_trees:
            raise ValueError(f"No valid {tree_level}-level trees found for {scheme}.")
        curve_rows = optimise_lbsm_curve(
            total_distance, T_CZ, valid_trees, num_repeater_list, scheme,
            p_loss_length, QFC_loss, detector_eff, collection_eff
        )
        label = short_curve_label(scheme, tree_level)
        for row in curve_rows:
            rows.append({
                "curve_index": curve_index,
                "label": label,
                "scheme": scheme,
                "tree_level": tree_level,
                "total_distance_km": total_distance,
                **row,
            })

    if include_rgs:
        curve_index = len(scheme_list)
        if rgs_m_range is None:
            rgs_m_range = b0_range
        if rgs_b0_range is None:
            rgs_b0_range = b0_range
        if rgs_b1_range is None:
            rgs_b1_range = b1_range
        valid_rgs = build_valid_rgs_trees(rgs_m_range, rgs_b0_range, rgs_b1_range, gs_size_range)
        if not valid_rgs:
            raise ValueError("No valid RGS parameters found.")
        curve_rows = optimise_rgs_curve(
            total_distance, T_CZ, valid_rgs, num_repeater_list,
            p_loss_length, QFC_loss, detector_eff, collection_eff
        )
        for row in curve_rows:
            rows.append({
                "curve_index": curve_index,
                "label": "RGS",
                "scheme": "RGS",
                "tree_level": "two",
                "total_distance_km": total_distance,
                **row,
            })

    write_rows(csv_path, rows)
    plot_rate_csv(
        csv_path, pdf_path, total_distance, num_repeater_list,
        p_loss_length, QFC_loss, detector_eff, collection_eff,
        rate_log_scale=rate_log_scale, show_repeaterless=True
    )
    return {"csv_data": str(csv_path), "plot_file": str(pdf_path)}


def plot_collection_efficiency_sensitivity_dynamic_three_level_50km(
    total_distance: float = 50,
    T_CZ: float = 100,
    b0_range=range(1, 300),
    b1_range=range(1, 150),
    b2_range=range(1, 50),
    gs_size_range=(1, 3000),
    num_repeater_list=range(1, 12),
    collection_eff_list=(0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
    p_loss_length: float = 0.2,
    QFC_loss: float = 0.0,
    detector_eff: float = 1.0,
    rate_log_scale: bool = True,
    save_prefix: str | None = None,
    output_dir: str | Path = "outputs",
) -> dict:
    """Optimise and plot the collection-efficiency sensitivity curve for D3 at 50 km."""
    output_dir = Path(output_dir)
    prefix = save_prefix or f"sensitivity_dynamic_three_{int(total_distance)}km"
    csv_path = output_dir / f"{prefix}_plot_data.csv"
    pdf_path = output_dir / f"{prefix}_rate_only.pdf"

    valid_trees = build_valid_lbsm_trees("three", b0_range, b1_range, b2_range, gs_size_range)
    if not valid_trees:
        raise ValueError("No valid three-level trees found.")

    rows = []
    for curve_index, eta_coll in enumerate(collection_eff_list):
        curve_rows = optimise_lbsm_curve(
            total_distance, T_CZ, valid_trees, num_repeater_list, "dynamic",
            p_loss_length, QFC_loss, detector_eff, eta_coll
        )
        for row in curve_rows:
            rows.append({
                "curve_index": curve_index,
                "label": f"{eta_coll:.2f}",
                "scheme": "dynamic",
                "tree_level": "three",
                "total_distance_km": total_distance,
                **row,
            })

    write_rows(csv_path, rows)
    plot_rate_csv(
        csv_path, pdf_path, total_distance, num_repeater_list,
        p_loss_length, QFC_loss, detector_eff, collection_eff=1.0,
        rate_log_scale=rate_log_scale,
        show_repeaterless=False,
        legend_title=r"$\eta_{\mathrm{coll}}$",
        reverse_legend=True,
    )
    return {"csv_data": str(csv_path), "plot_file": str(pdf_path)}


def make_fig6_combined(output_dir: str | Path = "outputs") -> str:
    """Create the two-panel Fig. 6 PDF from the saved 50 km and 100 km CSV files."""
    output_dir = Path(output_dir)
    common = dict(
        T_CZ=100,
        b0_range=range(1, 300),
        b1_range=range(1, 150),
        b2_range=range(1, 50),
        gs_size_range=(1, 3000),
        num_repeater_list=range(1, 12),
        scheme_list=("static", "dynamic", "adaptive", "static", "dynamic", "adaptive"),
        tree_level_list=("two", "two", "two", "three", "three", "three"),
        include_rgs=True,
        p_loss_length=0.2,
        QFC_loss=0,
        detector_eff=1.0,
        collection_eff=0.85,
        rate_log_scale=True,
        output_dir=output_dir,
    )
    plot_max_repeater_rate_over_trees_multi_scheme(total_distance=50, save_prefix="fig6_50km", **common)
    plot_max_repeater_rate_over_trees_multi_scheme(total_distance=100, save_prefix="fig6_100km", **common)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
    for ax, distance, label in zip(axes, (50, 100), ("(a) 50 km", "(b) 100 km")):
        csv_path = output_dir / f"fig6_{distance}km_plot_data.csv"
        plot_rate_csv(
            csv_path,
            output_pdf=output_dir / "unused.pdf",
            total_distance=distance,
            num_repeater_list=range(1, 12),
            p_loss_length=0.2,
            QFC_loss=0,
            detector_eff=1.0,
            collection_eff=0.85,
            rate_log_scale=True,
            ax=ax,
            show_repeaterless=True,
        )
    fig.tight_layout()
    pdf_path = output_dir / "fig6_rate_comparison.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(pdf_path)


def make_fig7(output_dir: str | Path = "outputs") -> dict:
    return plot_collection_efficiency_sensitivity_dynamic_three_level_50km(output_dir=output_dir)


if __name__ == "__main__":
    out = Path("outputs")
    fig6_pdf = make_fig6_combined(out)
    fig7 = make_fig7(out)
    print("\nGenerated files:")
    print(f"  Fig. 6: {fig6_pdf}")
    print(f"  Fig. 7: {fig7['plot_file']}")
