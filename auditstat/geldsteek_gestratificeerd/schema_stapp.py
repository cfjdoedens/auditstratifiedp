"""Schema van de werkverdeling tussen Stapp en auditstat.

Gebruikt in ``uitleg_stapp_voorbeeld.qmd``.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

_GEEL = "#fdf1cf"
_GEEL_RAND = "#b8860b"
_BLAUW = "#dbe9f6"
_BLAUW_RAND = "#2c6fa8"
_GROEN = "#dff0d8"
_GROEN_RAND = "#4a8a3a"
_GRIJS = "#f2f2f2"
_GRIJS_RAND = "#666666"

# Verkleining van de figuren (afmetingen en letters samen): de figuren passen zo
# op een A4-pagina en in de kolom van een HTML-pagina zonder af te lopen.
_B = 0.68  # schaal van de figuurafmetingen
_F = 0.82  # schaal van letters en lijnen (assen vullen de hele figuur)


def _doos(ax, x, y, b, h, tekst, vul, rand, fontsize=9.5 * _F, gewicht="normal", **kw):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            b,
            h,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=vul,
            edgecolor=rand,
            linewidth=1.3 * _F,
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
            mutation_scale=16 * _F,
            linewidth=1.6 * _F,
            color=kleur,
            shrinkA=0,
            shrinkB=0,
        )
    )


def teken_werkverdeling_stapp():
    """Werkverdeling tussen de auditor, Stapp en ``evalueer_geldsteek_gestratificeerd()``."""
    fig, ax = plt.subplots(figsize=(12.0 * _B, 5.6 * _B))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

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
            fontsize=13 * _F, fontweight="bold", color=_BLAUW_RAND)
    ax.text(4.55, 4.7, "plannen, trekken, controleren\nen evalueren per steekproef",
            ha="center", va="center", fontsize=9 * _F, color="#333333")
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
        ha="center", va="bottom", fontsize=8 * _F, color="#333333",
    )

    # auditstat.
    _doos(ax, 8.3, 0.4, 4.6, 5.2, "", _GROEN, _GROEN_RAND)
    ax.text(10.6, 5.25, "auditstat", ha="center", va="center",
            fontsize=13 * _F, fontweight="bold", color=_GROEN_RAND)
    ax.text(10.6, 4.75, "evalueer_geldsteek_gestratificeerd()", ha="center",
            va="center", fontsize=9 * _F, family="monospace", color="#333333")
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
        "white", _GROEN_RAND, fontsize=9 * _F,
    )
    return fig


def teken_vergelijking_stapp():
    """Twee paden vanuit dezelfde auditstat-invoer naar één maximale fout."""
    fig, ax = plt.subplots(figsize=(12.9 * _B, 6.4 * _B))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 6.9)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    # Gezamenlijke invoer.
    _doos(
        ax, 0.1, 1.9, 2.8, 2.2,
        "invoer voor auditstat\n\nper stratum:\nnaam, waarde_laag,\nn_laag, k_laag, ihr, ibr,\ncar, waarde_hoog,\nfout_hoog, materialiteit",
        _GRIJS, _GRIJS_RAND, fontsize=8.5 * _F,
    )

    # Pad 1: direct auditstat.
    ax.text(3.2, 6.65, "pad 1: direct met auditstat", fontsize=10 * _F,
            fontweight="bold", color=_GROEN_RAND, va="center")
    ax.plot([2.9, 3.5], [3.6, 5.55], color="#333333", linewidth=1.6 * _F)
    _doos(
        ax, 3.5, 4.75, 1.6, 1.6,
        "omzetten invoer\nvoor auditstat\n(auditstat app):\nbedragen van te\ntrekken posten\nnaar hoogstratum",
        _GRIJS, _GRIJS_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (5.1, 5.55), (11.1, 5.55))
    ax.text(8.1, 5.7, "rechtstreeks, zonder Stapp", ha="center", va="bottom",
            fontsize=8.5 * _F, color="#333333")
    _doos(
        ax, 11.1, 5.0, 1.9, 1.1,
        "evalueer_geldsteek_\ngestratificeerd()\nop de strata-invoer",
        _GROEN, _GROEN_RAND, fontsize=8.5 * _F,
    )
    _doos(ax, 11.1, 3.95, 1.9, 0.8, "maximale fout\nover alle strata", "white", _GROEN_RAND, fontsize=8.5 * _F)

    # Pad 2: via Stapp.
    ax.text(3.2, 3.35, "pad 2: via Stapp", fontsize=10 * _F,
            fontweight="bold", color=_BLAUW_RAND, va="center")
    _pijl(ax, (2.9, 2.4), (3.5, 1.7))
    _doos(
        ax, 3.5, 0.6, 1.6, 2.3,
        "omzetten invoer\nvoor Stapp\n(auditstat app):\nk_laag als\nfoutbedragen in\nhet massabestand",
        _GRIJS, _GRIJS_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (5.1, 1.75), (5.4, 1.75))
    _doos(
        ax, 5.4, 0.6, 1.6, 2.3,
        "Stapp\ntrekt de posten\nper stratum",
        _BLAUW, _BLAUW_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (7.0, 1.75), (7.3, 1.75))
    _doos(
        ax, 7.3, 0.6, 1.6, 2.3,
        "auditor voert de\nresultaten van de\ncontrole van de\ngetrokken posten\nmet de hand in\n(hier: fictief,\nuit de generator)",
        _GEEL, _GEEL_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (8.9, 1.75), (9.2, 1.75))
    _doos(
        ax, 9.2, 0.6, 1.6, 2.3,
        "Stapp evalueert\nen geeft\nparameters door\naan evalueer_\ngeldsteek_\ngestratificeerd()",
        _BLAUW, _BLAUW_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (10.8, 1.75), (11.1, 1.75))
    _doos(
        ax, 11.1, 1.2, 1.9, 1.1,
        "evalueer_geldsteek_\ngestratificeerd()\nop de strata-invoer",
        _GROEN, _GROEN_RAND, fontsize=8.5 * _F,
    )
    _doos(ax, 11.1, 2.75, 1.9, 0.8, "maximale fout\nover alle strata", "white", _GROEN_RAND, fontsize=8.5 * _F)

    # Vergelijking.
    _pijl(ax, (11.85, 5.0), (11.85, 4.75))
    _pijl(ax, (11.85, 2.3), (11.85, 2.75))
    ax.plot([12.05, 12.05], [3.55, 3.95], color="#a33", linewidth=1.6 * _F,
            linestyle=(0, (2, 2)))
    ax.text(12.25, 3.75, "gelijk?", ha="left", va="center", fontsize=11 * _F,
            fontweight="bold", color="#a33")
    return fig


def teken_gelijktrekken_stapp():
    """Generator: invoerbestanden voor Stapp en de verwachte doorgegeven parameters."""
    fig, ax = plt.subplots(figsize=(13.0 * _B, 5.8 * _B))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    # Invoer en generator.
    _doos(
        ax, 0.1, 2.2, 2.6, 2.0,
        "invoertabel\nvoor auditstat\n\nper stratum o.a.\nwaarde_laag, n_laag,\nk_laag",
        _GRIJS, _GRIJS_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (2.7, 3.2), (3.1, 3.2))
    _doos(
        ax, 3.1, 1.9, 2.6, 2.6,
        "generator\n(auditstat app)\n\naantal posten N,\npostwaarde\nw = waarde_laag / N,\nelke post dezelfde\ntaint t = k / n",
        _GROEN, _GROEN_RAND, fontsize=8.5 * _F,
    )

    # Pad naar Stapp.
    ax.text(6.1, 6.1, "bestanden voor Stapp, verwerking door Stapp", fontsize=10 * _F,
            fontweight="bold", color=_BLAUW_RAND, va="center")
    _pijl(ax, (5.7, 4.0), (6.1, 4.9))
    _doos(
        ax, 6.1, 4.2, 2.6, 1.6,
        "massa_<stratum>.csv\n\nid, bedrag, bedrag_fout\nN posten, elk w",
        _GRIJS, _GRIJS_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (8.7, 5.0), (9.1, 5.0))
    _doos(
        ax, 9.1, 4.2, 2.1, 1.6,
        "Stapp\n\ntrekt n posten\nen beoordeelt ze",
        _BLAUW, _BLAUW_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (11.2, 5.0), (11.6, 5.0))
    _doos(
        ax, 11.6, 3.9, 2.7, 2.2,
        "parameters door Stapp\nvoor evalueer_\ngeldsteek_gestratificeerd()\n\nwaarde_laag = (N - n) w\nn_laag = n, k_laag = k\nwaarde_hoog = n w\nfout_hoog = k w",
        _BLAUW, _BLAUW_RAND, fontsize=8 * _F,
    )

    # Pad rechtstreeks.
    ax.text(6.1, 0.35, "rechtstreeks berekend door de generator", fontsize=10 * _F,
            fontweight="bold", color=_GROEN_RAND, va="center")
    _pijl(ax, (5.7, 2.4), (6.1, 1.5))
    _doos(
        ax, 6.1, 0.8, 5.1, 1.4,
        "de generator bepaalt n, k en de\nsommen van bedragen en fouten\nrechtstreeks uit de gegenereerde posten\n(voorbeeld.json en rapport.pdf)",
        _GRIJS, _GRIJS_RAND, fontsize=8.5 * _F,
    )
    _pijl(ax, (11.2, 1.5), (11.6, 1.5))
    _doos(
        ax, 11.6, 0.4, 2.7, 2.2,
        "verwachte parameters\nvoor evalueer_\ngeldsteek_gestratificeerd()\n\nwaarde_laag = (N - n) w\nn_laag = n, k_laag = k\nwaarde_hoog = n w\nfout_hoog = k w",
        _GROEN, _GROEN_RAND, fontsize=8 * _F,
    )

    # Vergelijking.
    _pijl(ax, (12.95, 3.9), (12.95, 2.6), kleur="#a33")
    ax.text(13.1, 3.25, "gelijk?", ha="left", va="center", fontsize=11 * _F,
            fontweight="bold", color="#a33")
    return fig
