"""Schema van de werkverdeling tussen Stapp en auditstat.

Gebruikt in ``uitleg_stapp_voorbeeld.qmd``.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

_BLAUW = "#dbe9f6"
_BLAUW_RAND = "#2c6fa8"
_GROEN = "#dff0d8"
_GROEN_RAND = "#4a8a3a"
_GRIJS = "#f2f2f2"
_GRIJS_RAND = "#666666"


def _doos(ax, x, y, b, h, tekst, vul, rand, fontsize=9.5, gewicht="normal", **kw):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            b,
            h,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=vul,
            edgecolor=rand,
            linewidth=1.3,
            **kw,
        )
    )
    if tekst:
        ax.text(
            x + b / 2,
            y + h / 2,
            tekst,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=gewicht,
        )


def _pijl(ax, van, naar, kleur="#333333"):
    ax.add_patch(
        FancyArrowPatch(
            van,
            naar,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.6,
            color=kleur,
            shrinkA=0,
            shrinkB=0,
        )
    )


def teken_werkverdeling_stapp():
    """Werkverdeling tussen de auditor, Stapp en ``evalueer_geldsteek_gestratificeerd()``."""
    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Auditor.
    _doos(
        ax, 0.1, 2.1, 2.2, 1.8,
        "Auditor\n\nlevert parameters\nen data aan\nStapp",
        _GRIJS, _GRIJS_RAND, gewicht="bold",
    )
    _pijl(ax, (2.3, 3.0), (2.8, 3.0))

    # Stapp.
    _doos(ax, 2.8, 0.4, 3.5, 5.2, "", _BLAUW, _BLAUW_RAND)
    ax.text(4.55, 5.25, "Stapp", ha="center", va="center",
            fontsize=13, fontweight="bold", color=_BLAUW_RAND)
    ax.text(4.55, 4.7, "plannen, trekken, controleren\nen evalueren per steekproef",
            ha="center", va="center", fontsize=9, color="#333333")
    namen = ["stratum A", "stratum B", "stratum C"]
    for i, naam in enumerate(namen):
        y = 3.05 - i * 1.3
        _doos(
            ax, 3.1, y, 2.9, 1.0,
            f"enkelvoudige steekproef\n{naam}",
            "white", _BLAUW_RAND,
        )

    # Parameters naar auditstat.
    _pijl(ax, (6.3, 3.0), (8.3, 3.0))
    ax.text(
        7.3, 3.2,
        "per stratum:\nnaam, waarde_laag,\nn_laag, k_laag,\nihr, ibr, car,\nwaarde_hoog,\nfout_hoog,\nmaterialiteit",
        ha="center", va="bottom", fontsize=8, color="#333333",
    )

    # auditstat.
    _doos(ax, 8.3, 0.4, 4.6, 5.2, "", _GROEN, _GROEN_RAND)
    ax.text(10.6, 5.25, "auditstat", ha="center", va="center",
            fontsize=13, fontweight="bold", color=_GROEN_RAND)
    ax.text(10.6, 4.75, "evalueer_geldsteek_gestratificeerd()", ha="center",
            va="center", fontsize=9, family="monospace", color="#333333")
    _doos(
        ax, 8.6, 3.2, 4.0, 1.1,
        "betrouwbare evaluatie van elk stratum\n(kanskromme per stratum)",
        "white", _GROEN_RAND,
    )
    _pijl(ax, (10.6, 3.2), (10.6, 2.7))
    _doos(
        ax, 8.6, 1.6, 4.0, 1.1,
        "convolutie van de kanskrommen\n(kanskromme van het geheel)",
        "white", _GROEN_RAND,
    )
    _pijl(ax, (10.6, 1.6), (10.6, 1.1))
    _doos(
        ax, 8.6, 0.55, 4.0, 0.55,
        "uitkomst: o.a. maximale fout, alle strata",
        "white", _GROEN_RAND, fontsize=9,
    )
    return fig
