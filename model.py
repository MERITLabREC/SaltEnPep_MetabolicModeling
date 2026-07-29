# ---------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------

import argparse
import csv
import os
import textwrap
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------

def build_parser():
    """
    Create the command-line argument parser.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Generate IPTG induction figures using the Hill induction model."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Examples
            --------
            Built-in proteins:
                python IPTG_Hill_Expression_Model.py

            FASTA input:
                python IPTG_Hill_Expression_Model.py --fasta proteins.fasta

            CSV input:
                python IPTG_Hill_Expression_Model.py --csv proteins.csv

            Direct sequence:
                python IPTG_Hill_Expression_Model.py --seq MVSKGEELFTG... --name GFP
            """
        ),
    )

    parser.add_argument(
        "--fasta",
        type=str,
        default=None,
        metavar="FILE",
        help="Input FASTA file (single or multi-sequence).",
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        metavar="FILE",
        help="CSV file containing 'name' and 'length_aa' columns.",
    )

    parser.add_argument(
        "--seq",
        type=str,
        default=None,
        metavar="SEQUENCE",
        help="Protein sequence supplied directly.",
    )

    parser.add_argument(
        "--name",
        type=str,
        default="User Protein",
        metavar="NAME",
        help="Name assigned to the sequence provided with --seq.",
    )

    parser.add_argument(
        "--k_half",
        type=float,
        default=0.10,
        metavar="FLOAT",
        help="Effective Hill half-saturation constant (mM).",
    )

    parser.add_argument(
        "--n",
        type=float,
        default=2.0,
        metavar="FLOAT",
        help="Hill coefficient.",
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=3e-4,
        metavar="FLOAT",
        help="Phenomenological protein-length scaling coefficient.",
    )

    parser.add_argument(
        "--outdir",
        type=str,
        default="iptg_model_outputs_v4",
        metavar="DIR",
        help="Directory for generated figures.",
    )

    return parser

# ---------------------------------------------------------------------
# Protein input
# ---------------------------------------------------------------------

from collections import OrderedDict


def parse_fasta(filepath):
    """
    Read protein sequences from a FASTA file.

    Returns
    -------
    dict
        Dictionary mapping protein names to sequence lengths.
    """

    proteins = {}
    current_name = None
    current_sequence = []

    with open(filepath, "r", encoding="utf-8") as handle:

        for line in handle:

            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if current_name is not None:
                    sequence = "".join(current_sequence)
                    sequence = sequence.replace("-", "").replace("*", "")
                    proteins[current_name] = len(sequence)

                current_name = line[1:].split()[0]
                current_sequence = []

            else:
                current_sequence.append(line)

    if current_name is not None:
        sequence = "".join(current_sequence)
        sequence = sequence.replace("-", "").replace("*", "")
        proteins[current_name] = len(sequence)

    if not proteins:
        raise ValueError(f"No valid FASTA records found in: {filepath}")

    return proteins


def parse_csv(filepath):
    """
    Read protein names and lengths from a CSV file.

    Accepted columns
    ----------------
    name, length_aa

    Legacy aliases
    --------------
    protein, length
    """

    proteins = {}

    with open(filepath, newline="", encoding="utf-8-sig") as handle:

        reader = csv.DictReader(handle)

        for row in reader:

            row = {k.strip().lower(): v.strip() for k, v in row.items()}

            name = row.get("name", row.get("protein"))
            length = row.get("length_aa", row.get("length"))

            if name is None or length is None:
                raise ValueError(
                    "CSV must contain 'name' and 'length_aa' columns."
                )

            try:
                proteins[name] = int(length)

            except ValueError:
                print(f"Warning: skipping invalid row: {row}")

    if not proteins:
        raise ValueError(f"No valid rows found in CSV: {filepath}")

    return proteins


def seq_to_length(sequence):
    """
    Return the number of amino acid residues in a sequence.
    """

    residues = "".join(
        aa for aa in sequence
        if aa.isalpha()
    )

    if not residues:
        raise ValueError("Sequence contains no alphabetic characters.")

    return len(residues)


def collect_proteins(args):
    """
    Collect protein inputs from FASTA, CSV, direct sequence,
    or built-in reference proteins.
    """

    proteins = OrderedDict()

    defaults = {
        "GFP (238 aa)": 238,
        "mCherry (236 aa)": 236,
        "His₆-POI (350 aa)": 350,
        "Large POI (800 aa)": 800,
    }

    user_provided = False

    if args.fasta:

        print(f"\nLoading FASTA: {args.fasta}")

        for name, length in parse_fasta(args.fasta).items():
            proteins[f"{name} ({length} aa)"] = length
            print(f"  {name}: {length} aa")

        user_provided = True

    if args.csv:

        print(f"\nLoading CSV: {args.csv}")

        for name, length in parse_csv(args.csv).items():
            proteins[f"{name} ({length} aa)"] = length
            print(f"  {name}: {length} aa")

        user_provided = True

    if args.seq:

        length = seq_to_length(args.seq)
        proteins[f"{args.name} ({length} aa)"] = length

        print(f"\nSequence '{args.name}': {length} aa")

        user_provided = True

    if not user_provided:

        print("\nNo external protein data provided. Using built-in reference proteins.")

        proteins.update(defaults)

    if len(proteins) > 8:
        print(f"Loaded {len(proteins)} proteins.")

    return proteins


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

np.random.seed(42)

# ---------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------

# Embed TrueType fonts in vector graphics for journal compatibility.
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

mpl.rcParams.update({

    # Font settings
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,

    # Axis labels
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.labelpad": 5,
    "axes.linewidth": 0.9,

    # Tick labels
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.minor.size": 2.5,
    "ytick.minor.size": 2.5,

    # Line properties
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",

    # Legend
    "legend.fontsize": 8,
    "legend.title_fontsize": 8.5,
    "legend.frameon": True,
    "legend.framealpha": 0.96,
    "legend.edgecolor": "0.72",
    "legend.borderpad": 0.7,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.38,

    # Figure output
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.10,

    # Math text
    "mathtext.fontset": "stixsans",
    "mathtext.default": "regular",

    # Axes
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------

# Okabe–Ito colour-blind-safe palette.
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
    "gray": "#555555",
}

# Colours used when comparing Hill coefficients.
N_COLS = [
    OI["blue"],
    OI["green"],
    OI["orange"],
    OI["red"],
    OI["purple"],
]


def get_protein_palette(n):
    """
    Return a colour-blind-safe palette for an arbitrary number of proteins.
    """

    palette = [
        OI["blue"],
        OI["sky"],
        OI["orange"],
        OI["red"],
        OI["purple"],
        OI["green"],
        OI["yellow"],
        OI["gray"],
    ]

    return [palette[i % len(palette)] for i in range(n)]

# ---------------------------------------------------------------------
# Mathematical model
# ---------------------------------------------------------------------

def hill(c, v_max, k_half, n):
    """
    Hill equation describing IPTG-dependent protein expression.
    """

    c = np.asarray(c, dtype=float)

    return v_max * c**n / (k_half**n + c**n)


def fnorm(c, k_half, n):
    """
    Normalized Hill induction response.
    """

    c = np.asarray(c, dtype=float)

    return c**n / (k_half**n + c**n)


def c_sat_fn(k_half, n, frac=0.95):
    """
    Analytical IPTG concentration required to reach a specified
    fraction of maximal induction.
    """

    return k_half * (frac / (1.0 - frac)) ** (1.0 / n)


def dfdC(c, k_half, n):
    """
    First derivative of the normalized Hill equation.
    """

    c = np.asarray(c, dtype=float)

    numerator = (
        n
        * k_half**n
        * c**(n - 1)
    )

    denominator = (
        k_half**n
        + c**n
    ) ** 2

    return numerator / denominator


def vmax_eff_fn(v_max_base, length_aa, alpha):
    """
    Phenomenological scaling of maximum expression with protein length.
    """

    return v_max_base / (1.0 + alpha * length_aa)

# ---------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------

def panel_label(ax, label, x=-0.16, y=1.04):
    """
    Add a bold panel label (e.g. A, B) to an axis.
    """

    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
    )


def hline(ax, y, **kwargs):
    """
    Draw a horizontal reference line.
    """

    ax.axhline(y, **kwargs)


def vline(ax, x, **kwargs):
    """
    Draw a vertical reference line.
    """

    ax.axvline(x, **kwargs)


def fig_legend(
    fig,
    handles,
    x_center=0.50,
    y_fig=0.03,
    title=None,
    ncol=None,
    **kwargs,
):
    """
    Place a figure-level legend using figure coordinates.
    """

    if ncol is None:
        ncol = min(len(handles), 4)

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(x_center, y_fig),
        ncol=ncol,
        title=title,
        borderpad=0.7,
        columnspacing=1.0,
        handletextpad=0.5,
        **kwargs,
    )


# Hill coefficients used in sensitivity analyses.
N_VALUES = [1.0, 1.5, 2.0, 2.5, 3.5]

# ---------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------

def main():
    """
    Generate all figures for the IPTG Hill induction model.
    """

    # Parse command-line arguments
    parser = build_parser()

    try:
        args = parser.parse_args()
    except SystemExit:
        args = parser.parse_args([])

    # Output directory
    OUTPUT_DIR = args.outdir
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Model parameters
    K_HALF = args.k_half
    N = args.n
    V_MAX = 1.0
    ALPHA = args.alpha
    SAT_FRAC = 0.95

    # Protein inputs
    PROTEINS = collect_proteins(args)

    names = list(PROTEINS.keys())
    lengths = list(PROTEINS.values())
    P_COLS = get_protein_palette(len(names))

    # Concentration grids
    c_lin = np.linspace(0, 1.5, 8000)
    c_log = np.logspace(-4, 1.0, 6000)

    # Model outputs
    f_main = fnorm(c_lin, K_HALF, N)
    df_main = dfdC(c_lin[1:], K_HALF, N)
    csat_main = c_sat_fn(K_HALF, N)

    prot_vmax = {
        name: vmax_eff_fn(V_MAX, length, ALPHA)
        for name, length in PROTEINS.items()
    }

    vmaxes = [prot_vmax[name] for name in names]

    # Summary
    print("\n" + "=" * 72)
    print("IPTG Hill Induction Model")
    print("=" * 72)
    print(f"K½            : {K_HALF:.3f} mM")
    print(f"Hill coefficient (n): {N:.2f}")
    print(f"Length scaling (α): {ALPHA:.1e} aa⁻¹")
    print(f"95% saturation : {csat_main:.4f} mM")
    print()

    print("Hill coefficient sensitivity")
    print("-" * 40)
    print(f"{'n':>5} {'c_sat (mM)':>14}")

    for nv in N_VALUES:
        cs = c_sat_fn(K_HALF, nv)
        print(f"{nv:>5.1f} {cs:>14.4f}")

    print()

    print(f"Proteins ({len(names)})")
    print("-" * 60)
    print(f"{'Protein':35} {'Length':>8} {'v_max,eff':>12}")

    for name, length, vmax in zip(names, lengths, vmaxes):
        clean = (
            name.replace("$", "")
            .replace("{", "")
            .replace("}", "")
        )

        print(
            f"{clean:35}"
            f"{length:>8d}"
            f"{vmax:>12.4f}"
        )

    print("=" * 72)

    # ---------------------------------------------------------------------
    # FIGURE 1 — Canonical Induction Curve + Monotonicity Proof
    # ---------------------------------------------------------------------

    leg_1a = [
        Line2D([0],[0], color=OI["blue"],   lw=2.2,
               label="Induction curve"),
        mpatches.Patch(color=OI["orange"], alpha=0.30,
                       label="Saturation region (>95%)"),
        Line2D([0],[0], color="0.60",    lw=0.8, ls=(0,(5,3)),
               label=r"$K_{1/2}$ — 50% induction"),
        Line2D([0],[0], color="0.60", lw=0.8, ls=(0,(3,3)),
               label=r"$c_{\rm sat}$ — 95% induction"),
    ]
    leg_1b = [
        Line2D([0],[0], color=OI["green"], lw=2.2,
               label=r"Induction rate $\mathrm{d}f/\mathrm{d}c$"),
    ]

    fig1 = plt.figure(figsize=(7.2, 5.2))
    gs1  = GridSpec(1, 2, figure=fig1, wspace=0.44,
                    left=0.09, right=0.97, top=0.93, bottom=0.36)

    # -- (a) Normalized induction curve -----------------------------------
    ax1a = fig1.add_subplot(gs1[0])

    ax1a.plot(c_lin, f_main, color=OI["blue"], lw=2.2, zorder=5)
    ax1a.fill_betweenx([0, 1.0], csat_main * 0.9, 1.5,
                       color="#E6CFA3", alpha=0.18, zorder=1)
    hline(ax1a, 0.50, color="0.78", lw=0.8, ls=(0,(5,3)), zorder=2)
    vline(ax1a, K_HALF, color="0.78", lw=0.8, ls=(0,(5,3)), zorder=2)
    hline(ax1a, 0.95, color="0.78", lw=0.8, ls=(0,(3,3)), zorder=2)
    vline(ax1a, csat_main, color="0.78", lw=0.8, ls=(0,(3,3)), zorder=2)
    hline(ax1a, 1.00, color="0.82", lw=0.6, ls=":", zorder=1)

    ax1a.set_xlim(0, 1.5);  ax1a.set_ylim(-0.04, 1.14)
    ax1a.set_xlabel(r"IPTG concentration, $c$ (mM)", labelpad=5)
    ax1a.set_ylabel(r"Normalized induction, $f(c) = v_{\rm prot}/v_{\max}$",
                    labelpad=5)
    ax1a.set_title(rf"Hill induction curve ($n = {N},\ K_{{1/2}} = {K_HALF}$ mM)",
                   pad=7, fontsize=9)
    ax1a.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax1a.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax1a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:.1f}"))
    ax1a.tick_params(which="both", top=False, right=False)

    # -- (b) First derivative — monotonicity proof ------------------------
    ax1b = fig1.add_subplot(gs1[1])

    ax1b.plot(c_lin[1:], df_main, color=OI["green"], lw=2.2, zorder=5)
    ax1b.fill_between(c_lin[1:], 0, df_main,
                      color=OI["green"], alpha=0.14, zorder=1)
    ax1b.axhline(0, color="0.30", lw=0.9, zorder=2)

    ax1b.set_xlim(0, 1.5);  ax1b.set_ylim(-0.5, df_main.max() * 1.22)
    ax1b.set_xlabel(r"IPTG concentration, $c$ (mM)", labelpad=5)
    ax1b.set_ylabel(r"$\mathrm{d}f/\mathrm{d}c\ \ (\mathrm{mM}^{-1})$", labelpad=5)
    ax1b.set_title(r"Induction rate ($\mathrm{d}f/\mathrm{d}c$)",
                   pad=7, fontsize=10)
    ax1b.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax1b.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax1b.tick_params(which="both", top=False, right=False)

    # Figure-level legends
    fig_legend(fig1, leg_1a, x_center=0.27, y_fig=0.015,
               ncol=2, title="Induction curve", frameon=False)
    fig_legend(fig1, leg_1b, x_center=0.75, y_fig=0.015,
               ncol=1, title="Monotonicity", frameon=False)

    fig1.savefig(os.path.join(OUTPUT_DIR, "Fig1_Induction_Curve_Monotonicity.pdf"),
                 bbox_inches="tight")
    print("Saved Figure 1.")

    # ---------------------------------------------------------------------
    # FIGURE 2 — Hill Coefficient Sensitivity
    # ---------------------------------------------------------------------
    fig2 = plt.figure(figsize=(7.2, 5.4))
    gs2  = GridSpec(1, 2, figure=fig2, wspace=0.44,
                    left=0.09, right=0.97, top=0.92, bottom=0.36)

    # -- (a) Induction curves varying n  ----------------------------------
    ax2a = fig2.add_subplot(gs2[0])

    for nv, col in zip(N_VALUES, N_COLS):
        fn  = fnorm(c_lin, K_HALF, nv)
        ax2a.plot(c_lin, fn, color=col, lw=1.8)

    hline(ax2a, 0.95, color="0.82", lw=0.7, ls=(0,(3,3)), zorder=0)
    vline(ax2a, K_HALF, color="0.82", lw=0.7, ls=(0,(5,5)), zorder=0)

    ax2a.set_xlim(0, 1.5);  ax2a.set_ylim(-0.03, 1.14)
    ax2a.set_xlabel(r"IPTG concentration, $c$ (mM)", labelpad=5)
    ax2a.set_ylabel(r"Normalized induction, $f(c)$", labelpad=5)
    ax2a.set_title("Effect of Hill coefficient on induction sharpness",
                   pad=7, fontsize=9)
    ax2a.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax2a.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax2a.tick_params(which="both", top=False, right=False)

    # --- (b) c_sat vs n analytical --------------------------------------------
    ax2b = fig2.add_subplot(gs2[1])

    n_cont  = np.linspace(0.5, 5.5, 800)
    cs_cont = c_sat_fn(K_HALF, n_cont)

    ax2b.plot(n_cont, cs_cont, color=OI["blue"], lw=2.2, zorder=4)

    for nv, col in zip(N_VALUES, N_COLS):
        cs = c_sat_fn(K_HALF, nv)
        ax2b.scatter(nv, cs, color=col, s=50, zorder=7,
                     edgecolors="white", linewidths=0.8)

    ax2b.set_xlim(0.5, 5.5);  ax2b.set_ylim(0, 2.20)
    ax2b.set_xlabel(r"Hill coefficient, $n$", labelpad=5)
    ax2b.set_ylabel(r"95% saturation threshold, $c_{\rm sat}$ (mM)", labelpad=5)
    ax2b.set_title(r"$c_{\rm sat}$ decreases with increasing cooperativity",
                   pad=7, fontsize=9)
    ax2b.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax2b.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax2b.tick_params(which="both", top=False, right=False)

    # Figure-level legends
    leg_2a_h = [
        Line2D([0],[0], color=col, lw=1.8,
               label=f"$n={nv}$  —  $c_{{\\rm sat}}={c_sat_fn(K_HALF,nv):.3f}$ mM")
        for nv, col in zip(N_VALUES, N_COLS)
    ]
    fig_legend(fig2, leg_2a_h, x_center=0.27, y_fig=0.015,
               ncol=1, title=r"$n$ and $c_{\rm sat}$", frameon=False)

    leg_2b_h = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor=col,
               markersize=7, label=f"$n = {nv}$")
        for nv, col in zip(N_VALUES, N_COLS)
    ]
    fig_legend(fig2, leg_2b_h, x_center=0.75, y_fig=0.015,
               ncol=5, title="Discrete $n$ values",
               handlelength=0.6, frameon=False)

    fig2.savefig(os.path.join(OUTPUT_DIR, "Fig2_Hill_Coefficient_Sensitivity.pdf"),
                 bbox_inches="tight")
    print("Saved Figure 2.")

    # ---------------------------------------------------------------------
    # FIGURE 3 — Protein-Length v_max Scaling
    # ---------------------------------------------------------------------

    n_prot     = len(names)
    # Reserve 0.36 figure fraction for legends + labels; add 0.06 per extra row
    leg_rows   = max(1, (n_prot + 1) // 2)
    fig3_h     = 4.8 + max(0, leg_rows - 2) * 0.30

    fig3 = plt.figure(figsize=(7.2, fig3_h))
    gs3  = GridSpec(1, 2, figure=fig3, wspace=0.46,
                    left=0.09, right=0.97, top=0.92, bottom=0.36)

    # -- (a) Induction curves per protein ---------------------------------
    ax3a = fig3.add_subplot(gs3[0])

    for nm, col in zip(names, P_COLS):
        vm  = prot_vmax[nm]
        vp  = hill(c_lin, vm, K_HALF, N)
        ax3a.plot(c_lin, vp, color=col, lw=1.8)
        hline(ax3a, vm, color=col, lw=0.9, ls="--", alpha=0.40)

    vline(ax3a, csat_main, color="0.78", lw=0.7, ls=(0,(3,3)), zorder=2)
    ax3a.set_xlim(0, 1.5);  ax3a.set_ylim(-0.02, 1.10)
    ax3a.set_xlabel(r"IPTG concentration, $c$ (mM)", labelpad=5)
    ax3a.set_ylabel(r"Expression level, $v_{\rm prot}$ (AU)", labelpad=5)
    ax3a.set_title("Protein length affects effective expression ceiling",
                   pad=7, fontsize=10)
    ax3a.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax3a.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax3a.tick_params(which="both", top=False, right=False, bottom=False)

    # -- (b) v_max,eff bar chart ------------------------------------------
    ax3b = fig3.add_subplot(gs3[1])

    x_pos = np.arange(n_prot)
    bars  = ax3b.bar(x_pos, vmaxes, color=P_COLS, width=0.55,
                     edgecolor="white", linewidth=0.8, alpha=0.85, zorder=4)
    hline(ax3b, 1.0, color="0.65", lw=0.8, ls=(0,(4,3)), zorder=3)

    short = []
    for nm, L in zip(names, lengths):
        base  = nm.replace("$","").replace("{","").replace("}","")
        words = base.split()
        short.append(words[0] + f"\n({L} aa)")

    ax3b.set_xticks(x_pos)
    ax3b.set_xticklabels(short, fontsize=7.5)
    ax3b.set_ylim(0.75, 1.05)
    ax3b.set_ylabel(r"Effective $v_{\max,\rm eff}$ (AU)", labelpad=5)
    ax3b.set_xlabel("Recombinant protein", labelpad=5)
    ax3b.set_title(r"Phenomenological $v_{\max}$ reduction with protein length",
                   pad=7, fontsize=9)
    ax3b.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax3b.tick_params(which="both", top=False, right=False, bottom=False)

    # Figure-level legends
    leg_3a_h = [
        Line2D([0],[0], color=col, lw=1.8,
               label=nm.replace("$","").replace("{","").replace("}",""))
        for nm, col in zip(names, P_COLS)
    ]
    ncol_3a = min(2, n_prot)
    fig_legend(fig3, leg_3a_h, x_center=0.27, y_fig=0.015,
               ncol=ncol_3a, title="Recombinant protein", frameon=False)

    leg_3b_h = [
        Line2D([0],[0], color="0.55", lw=0.9, ls="--",
               label=r"$v_{\max}$ ceiling per protein"),
    ]
    fig_legend(fig3, leg_3b_h, x_center=0.75, y_fig=0.015,
               ncol=1, title=r"$v_{\max}$ reference", frameon=False)

    fig3.savefig(os.path.join(OUTPUT_DIR, "Fig3_ProteinLength_vmax_Scaling.pdf"),
                 bbox_inches="tight")
    print("Saved Figure 3.")

    # ---------------------------------------------------------------------
    # Figure 4: Log-scale dynamic range
    # ---------------------------------------------------------------------

    fig4 = plt.figure(figsize=(5.2, 5.4))
    gs4  = GridSpec(1, 1, figure=fig4,
                    left=0.14, right=0.97, top=0.92, bottom=0.24)
    ax4  = fig4.add_subplot(gs4[0])

    for nv, col in zip(N_VALUES, N_COLS):
        fl = fnorm(c_log, K_HALF, nv)
        ax4.semilogx(c_log, fl, color=col, lw=1.8)

    hline(ax4, 0.95, color="0.82", lw=0.7, ls=(0,(3,3)), zorder=0)
    hline(ax4, 0.50, color="0.82", lw=0.7, ls=(0,(5,4)), zorder=0)
    vline(ax4, K_HALF, color="0.82", lw=0.7, ls=(0,(5,5)), zorder=0)

    ax4.axvspan(c_log[0], 0.005,      alpha=0.04, color="0.5",        zorder=0)
    ax4.axvspan(csat_main, c_log[-1], alpha=0.04, color=OI["orange"], zorder=0)

    # Decimal tick labels
    major_ticks  = [1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1]
    major_labels = ["0.0001", "0.001", "0.01", "0.1", "1", "10"]
    ax4.set_xticks(major_ticks)
    ax4.set_xticklabels(major_labels, fontsize=8)

    minor_ticks = [m * d for d in [1e-4, 1e-3, 1e-2, 1e-1, 1e0]
                   for m in [2, 3, 4, 5, 6, 7, 8, 9]]
    ax4.xaxis.set_minor_locator(mticker.FixedLocator(minor_ticks))
    ax4.xaxis.set_minor_formatter(mticker.NullFormatter())

    ax4.set_xlim(c_log[0], c_log[-1])
    ax4.set_ylim(-0.03, 1.12)
    ax4.set_xlabel(r"IPTG concentration, $c$ (mM)", labelpad=5)
    ax4.set_ylabel(r"Normalized induction, $f(c)$", labelpad=5)
    ax4.set_title("Induction dynamic range spans four IPTG decades",
                  pad=7, fontsize=9)
    ax4.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax4.tick_params(which="both", top=False, right=False)

    # Figure-level legends
    leg_4_h = [
        Line2D([0],[0], color=col, lw=1.8, label=f"$n = {nv}$")
        for nv, col in zip(N_VALUES, N_COLS)
    ]
    fig_legend(fig4, leg_4_h, x_center=0.55, y_fig=0.015,
               ncol=5, title="Hill coefficient $n$", frameon=False)
    fig4.savefig(os.path.join(OUTPUT_DIR, "Fig4_Log_Scale_Dynamic_Range.pdf"),
                 bbox_inches="tight")
    print("Saved Figure 4.")

    print(f"\nFigures saved to: {OUTPUT_DIR}")


# ---------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
