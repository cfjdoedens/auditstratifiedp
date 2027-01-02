"""Schema van de werkverdeling tussen Stapp en auditstat.

Gebruikt in ``uitleg_stapp_voorbeeld.qmd``.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Definieer het kleurenpalet voor de blokken in de schema's.
_GEEL = "#fdf1cf"
_GEEL_RAND = "#b8860b"
_BLAUW = "#dbe9f6"
_BLAUW_RAND = "#2c6fa8"
_GROEN = "#dff0d8"
_GROEN_RAND = "#4a8a3a"
_GRIJS = "#f2f2f2"
_GRIJS_RAND = "#666666"

# Verklein de figuren (afmetingen en letters samen) zodat ze op A4 en in HTML passen.
_B = 0.68
_F = 0.82


def _doos(ax, x, y, b, h, tekst, vul, rand, fontsize=9.5 * _F, gewicht="normal", **kw):
    """Teken een afgerond blok met gecentreerde tekst."""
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
    """Teken een pijl van punt ``van`` naar punt ``naar``."""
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


def _is_gelijk_teken(ax, x, y, halve_breedte=0.18, afstand=0.08):
    """Teken twee korte evenwijdige lijnen (=), los van de omliggende blokken."""
    for dy in (-afstand, afstand):
        ax.plot(
            [x - halve_breedte, x + halve_breedte],
            [y + dy, y + dy],
            color="#a33",
            linewidth=1.5 * _F,
            solid_capstyle="butt",
        )


def teken_werkverdeling_stapp():
    """Teken de werkverdeling tussen auditor, Stapp en ``evalueer_geldsteek_gestratificeerd()``."""
    fig, ax = plt.subplots(figsize=(12.0 * _B, 5.6 * _B))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    # Teken het blok voor de auditor en de pijl naar Stapp.
    _doos(
        ax,
        0.1,
        2.1,
        2.2,
        1.8,
        "Auditor\n\nlevert parameters\nen data aan\nStapp",
        _GRIJS,
        _GRIJS_RAND,
        gewicht="bold",
    )
    _pijl(ax, (2.3, 3.0), (2.8, 3.0))

    # Teken het blok voor Stapp met de afzonderlijke strata.
    _doos(ax, 2.8, 0.4, 3.5, 5.2, "", _BLAUW, _BLAUW_RAND)
    ax.text(
        4.55,
        5.25,
        "Stapp",
        ha="center",
        va="center",
        fontsize=13 * _F,
        fontweight="bold",
        color=_BLAUW_RAND,
    )
    ax.text(
        4.55,
        4.7,
        "plannen, trekken, controleren\nen evalueren per steekproef",
        ha="center",
        va="center",
        fontsize=9 * _F,
        color="#333333",
    )
    namen = ["stratum A", "stratum B", "stratum C"]
    for i, naam in enumerate(namen):
        y = 3.05 - i * 1.3
        _doos(
            ax,
            3.1,
            y,
            2.9,
            1.0,
            f"enkelvoudige steekproef\n{naam}",
            "white",
            _BLAUW_RAND,
        )

    # Teken de parameteroverdracht van Stapp naar auditstat.
    _pijl(ax, (6.3, 3.0), (8.3, 3.0))
    ax.text(
        7.3,
        3.2,
        "per stratum:\nnaam, waarde_laag,\nn_laag, k_laag,\nihr, ibr, car,\nwaarde_hoog,\nfout_hoog,\nmaterialiteit",
        ha="center",
        va="bottom",
        fontsize=8 * _F,
        color="#333333",
    )

    # Teken het blok voor auditstat en de deelstappen van de convolutie.
    _doos(ax, 8.3, 0.4, 4.6, 5.2, "", _GROEN, _GROEN_RAND)
    ax.text(
        10.6,
        5.25,
        "auditstat",
        ha="center",
        va="center",
        fontsize=13 * _F,
        fontweight="bold",
        color=_GROEN_RAND,
    )
    ax.text(
        10.6,
        4.75,
        "evalueer_geldsteek_gestratificeerd()",
        ha="center",
        va="center",
        fontsize=9 * _F,
        family="monospace",
        color="#333333",
    )
    _doos(
        ax,
        8.6,
        3.2,
        4.0,
        1.1,
        "betrouwbare evaluatie van elk stratum\n(kanskromme per stratum)",
        "white",
        _GROEN_RAND,
    )
    _pijl(ax, (10.6, 3.2), (10.6, 2.7))
    _doos(
        ax,
        8.6,
        1.6,
        4.0,
        1.1,
        "convolutie van de kanskrommen\n(kanskromme van het geheel)",
        "white",
        _GROEN_RAND,
    )
    _pijl(ax, (10.6, 1.6), (10.6, 1.1))
    _doos(
        ax,
        8.6,
        0.55,
        4.0,
        0.55,
        "uitkomst: o.a. maximale fout, alle strata",
        "white",
        _GROEN_RAND,
        fontsize=9 * _F,
    )
    return fig


def teken_vergelijking_stapp():
    """Teken de twee paden vanuit dezelfde auditstat-invoer naar een maximale fout."""
    fig, ax = plt.subplots(figsize=(10.9 * _B, 4.6 * _B))
    ax.set_xlim(0, 12.7)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    # Teken de gezamenlijke invoer aan de linkerkant.
    _doos(
        ax,
        0.1,
        1.9,
        2.6,
        1.8,
        "invoer voor auditstat\n\nper stratum:\nnaam, waarde_laag,\nn_laag, k_laag, ...",
        _GRIJS,
        _GRIJS_RAND,
        fontsize=8.5 * _F,
    )

    # Teken pad 1 rechtstreeks naar de evaluatiefunctie.
    ax.text(
        3.3,
        5.3,
        "pad 1: direct met auditstat",
        fontsize=10 * _F,
        fontweight="bold",
        color=_GROEN_RAND,
        va="center",
    )
    ax.plot([2.7, 3.3], [3.3, 4.3], color="#333333", linewidth=1.6 * _F)
    _pijl(ax, (3.3, 4.3), (6.9, 4.3))
    ax.text(
        5.1,
        4.45,
        "rechtstreeks, zonder Stapp",
        ha="center",
        va="bottom",
        fontsize=8.5 * _F,
        color="#333333",
    )

    # Teken pad 2 via Stapp.
    ax.text(
        3.3,
        3.0,
        "pad 2: via Stapp",
        fontsize=10 * _F,
        fontweight="bold",
        color=_BLAUW_RAND,
        va="center",
    )
    _pijl(ax, (2.7, 2.3), (3.3, 1.5))
    _doos(
        ax,
        3.3,
        0.85,
        2.6,
        1.3,
        "Stapp\ntrekt, controleert\nen evalueert",
        _BLAUW,
        _BLAUW_RAND,
        fontsize=8.5 * _F,
    )
    _pijl(ax, (5.9, 1.5), (6.9, 1.5))

    # Teken evaluatie en uitkomst voor beide paden.
    for y in (3.75, 0.95):
        _doos(
            ax,
            6.9,
            y,
            2.4,
            1.1,
            "evalueer_geldsteek_\ngestratificeerd()",
            _GROEN,
            _GROEN_RAND,
            fontsize=8.5 * _F,
        )
        _pijl(ax, (9.3, y + 0.55), (9.7, y + 0.55))
        _doos(
            ax,
            9.7,
            y + 0.05,
            2.3,
            1.0,
            "maximale fout\nover alle strata",
            "white",
            _GROEN_RAND,
            fontsize=8.5 * _F,
        )

    # Teken het vergelijkingsteken tussen beide uitkomsten.
    _is_gelijk_teken(ax, 10.85, 2.9)
    ax.text(
        11.2,
        2.9,
        "gelijk?",
        ha="left",
        va="center",
        fontsize=11 * _F,
        fontweight="bold",
        color="#a33",
    )
    return fig


def teken_vergelijking_detail_stapp():
    """Teken het detailschema met de omzettingen van de invoer en de rol van de auditor."""
    fig, ax = plt.subplots(figsize=(13.2 * _B, 6.6 * _B))
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 7.1)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    # Teken de gezamenlijke invoer aan de linkerkant.
    _doos(
        ax,
        0.1,
        2.1,
        2.8,
        2.2,
        "invoer voor auditstat\n\nper stratum:\nnaam, waarde_laag,\nn_laag, k_laag, ihr, ibr,\ncar, waarde_hoog,\nfout_hoog, materialiteit",
        _GRIJS,
        _GRIJS_RAND,
        fontsize=8.5 * _F,
    )

    # Teken pad 1 met de omzetting van de te trekken posten naar het hoogstratum.
    ax.text(
        3.2,
        6.82,
        "pad 1: direct met auditstat",
        fontsize=10 * _F,
        fontweight="bold",
        color=_GROEN_RAND,
        va="center",
    )
    _pijl(ax, (2.9, 3.8), (3.5, 5.75))
    _doos(
        ax,
        3.5,
        4.85,
        1.9,
        1.8,
        "omzetten invoer\nvoor auditstat\n(auditstat app):\nbedragen en\nfoutbedragen van\nte trekken posten\nnaar hoogstratum",
        _GRIJS,
        _GRIJS_RAND,
        fontsize=8.2 * _F,
    )
    _pijl(ax, (5.4, 5.75), (11.1, 5.75))
    ax.text(
        8.25,
        5.9,
        "rechtstreeks, zonder Stapp",
        ha="center",
        va="bottom",
        fontsize=8.5 * _F,
        color="#333333",
    )
    _doos(
        ax,
        11.1,
        5.2,
        1.9,
        1.1,
        "evalueer_geldsteek_\ngestratificeerd()\nop de strata-invoer",
        _GROEN,
        _GROEN_RAND,
        fontsize=8.5 * _F,
    )
    _doos(
        ax,
        11.1,
        4.0,
        1.9,
        0.8,
        "maximale fout\nover alle strata",
        "white",
        _GROEN_RAND,
        fontsize=8.5 * _F,
    )

    # Teken pad 2 via omzetting naar massabestanden, Stapp en de auditor.
    ax.text(
        3.2,
        3.35,
        "pad 2: via Stapp",
        fontsize=10 * _F,
        fontweight="bold",
        color=_BLAUW_RAND,
        va="center",
    )
    _pijl(ax, (2.9, 2.6), (3.5, 1.75))
    _doos(
        ax,
        3.5,
        0.6,
        1.6,
        2.3,
        "omzetten invoer\nvoor Stapp\n(auditstat app):\nk_laag als\nfoutbedragen in\nhet massabestand",
        _GRIJS,
        _GRIJS_RAND,
        fontsize=8.5 * _F,
    )
    _pijl(ax, (5.1, 1.75), (5.4, 1.75))
    _doos(
        ax,
        5.4,
        0.6,
        1.6,
        2.3,
        "Stapp\ntrekt de posten\nper stratum",
        _BLAUW,
        _BLAUW_RAND,
        fontsize=8.5 * _F,
    )
    _pijl(ax, (7.0, 1.75), (7.3, 1.75))
    _doos(
        ax,
        7.3,
        0.6,
        1.6,
        2.3,
        "auditor voert de\nresultaten van de\ncontrole van de\ngetrokken posten\nmet de hand in\n(hier: fictief,\nuit de generator)",
        _GEEL,
        _GEEL_RAND,
        fontsize=8.5 * _F,
    )
    _pijl(ax, (8.9, 1.75), (9.2, 1.75))
    _doos(
        ax,
        9.2,
        0.6,
        1.6,
        2.3,
        "Stapp evalueert\nen geeft\nparameters door\naan evalueer_\ngeldsteek_\ngestratificeerd()",
        _BLAUW,
        _BLAUW_RAND,
        fontsize=8.5 * _F,
    )
    _pijl(ax, (10.8, 1.75), (11.1, 1.75))
    _doos(
        ax,
        11.1,
        1.2,
        1.9,
        1.1,
        "evalueer_geldsteek_\ngestratificeerd()\nop de strata-invoer",
        _GROEN,
        _GROEN_RAND,
        fontsize=8.5 * _F,
    )
    _doos(
        ax,
        11.1,
        2.7,
        1.9,
        0.8,
        "maximale fout\nover alle strata",
        "white",
        _GROEN_RAND,
        fontsize=8.5 * _F,
    )

    # Teken de symmetrische verticale pijlen en het vergelijkingsteken op het midden x = 12,05.
    _pijl(ax, (12.05, 5.2), (12.05, 4.8))
    _pijl(ax, (12.05, 2.3), (12.05, 2.7))
    _is_gelijk_teken(ax, 12.05, 3.75, afstand=0.07)
    ax.text(
        12.35,
        3.75,
        "gelijk?",
        ha="left",
        va="center",
        fontsize=11 * _F,
        fontweight="bold",
        color="#a33",
    )
    return fig
