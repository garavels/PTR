"""Shared style constants for all thesis figures."""
import shutil
import matplotlib
import matplotlib.pyplot as plt

# ── palette ──────────────────────────────────────────────────────────────────
C_FATAL  = "#D4604A"   # warm terracotta — fatal OOD / selected / active
C_SAFE   = "#5B87C8"   # muted steel blue — safe OOD / reference / passive
C_ID     = "#9B9B9B"   # medium grey — in-distribution / neutral
C_THRESH = "#AAAAAA"   # threshold / separator lines
C_TEXT   = "#2B2B2B"   # annotations and labels
C_MISSED = "#E8A838"   # orange — for "missed" cases (polarity figure only)

ALPHA_FILL  = 0.15     # fill under curves
ALPHA_HIST  = 0.25     # histogram bars


def apply():
    """Call once at the top of every figure script."""
    HAS_LATEX = shutil.which("pdflatex") is not None
    if HAS_LATEX:
        matplotlib.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
        })
    else:
        matplotlib.rcParams.update({
            "text.usetex": False,
            "font.family": "serif",
            "mathtext.fontset": "cm",
        })
    matplotlib.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "#FAFAFA",
        "axes.linewidth":   0.6,
        "axes.edgecolor":   "#CCCCCC",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.color":      "#555555",
        "ytick.color":      "#555555",
        "xtick.labelsize":  8.5,
        "ytick.labelsize":  8.5,
        "font.size":        10,
        "axes.spines.top":    True,
        "axes.spines.right":  True,
        "axes.spines.left":   True,
        "axes.spines.bottom": True,
    })


def style_ax(ax):
    """Apply panel-level styling: all spines light grey, no top/right ticks."""
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")
        spine.set_linewidth(0.6)
    ax.tick_params(top=False, right=False, which="both")
    ax.set_facecolor("#FAFAFA")


def legend(ax, **kwargs):
    """Consistent legend style."""
    defaults = dict(
        fontsize=7.5, framealpha=0.92, edgecolor="#CCCCCC",
        fancybox=False, handlelength=1.6, handletextpad=0.5,
        borderpad=0.6,
    )
    defaults.update(kwargs)
    return ax.legend(**defaults)
