"""PDF-rapport van een geprojecteerde eindevaluatie (geldsteekproef).

Gebruikt reportlab (optionele dependency, extra ``pdf``) en dezelfde opmaak
als het SSO- en het planningsrapport.
"""

from __future__ import annotations

import datetime
import io
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from auditstat._formatting import nl_getal
from auditstat.geldsteek_gestratificeerd.projecteer_geldsteek_gestratificeerd import (
    scenario_label,
)
from auditstat.sso.rapport_pdf import (
    _LETTER,
    _auditstat_versie,
    _figuur_als_afbeelding,
    _registreer_lettertypen,
    _stijlen,
    _tabel,
)

_SCENARIOS = ("optimistisch", "verwacht", "pessimistisch")

_INVOER_KOLOMMEN = [
    "naam",
    "waarde_laag",
    "n_laag",
    "n_tot_nu",
    "k_tot_nu",
    "ihr",
    "ibr",
    "car",
    "materialiteit",
    "waarde_hoog",
    "fout_hoog",
]


def _nl(x: float, decimalen: int = 0) -> str:
    return nl_getal(x, decimalen)


def _paginanummer(canvas, doc) -> None:
    from reportlab.lib import colors

    canvas.saveState()
    canvas.setFont(_LETTER, 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Pagina {doc.page}")
    canvas.drawString(2 * cm, 1.2 * cm, "auditstat \u2014 projectierapport")
    canvas.restoreState()


def maak_projectie_rapport_pdf(
    res: dict,
    invoer: pd.DataFrame,
    tijdstip: datetime.datetime | None = None,
) -> bytes:
    """Maak een PDF-rapport van een geprojecteerde eindevaluatie.

    Parameters
    ----------
    res : dict
        Het resultaat van ``projecteer_geldsteek_gestratificeerd``.
    invoer : pandas.DataFrame
        De invoer van de projectie (de strata zoals ze aan de functie zijn
        gegeven), met de kolommen ``naam``, ``waarde_laag``, ``n_laag``,
        ``n_tot_nu``, ``k_tot_nu``, ``ihr``, ``ibr``, ``car``,
        ``materialiteit`` (fractie), ``waarde_hoog`` en ``fout_hoog``.
    tijdstip : datetime.datetime, optional
        Datum en tijd van maken (standaard nu).

    Returns
    -------
    bytes
        De inhoud van het PDF-bestand.

    Raises
    ------
    ValueError
        Bij ontbrekende kolommen of sleutels.
    """
    for sleutel in ("strata", "samenvatting", "evaluaties", "invoer"):
        if sleutel not in res:
            raise ValueError(f"Resultaat mist onderdeel: {sleutel}.")
    ontbreekt = [k for k in _INVOER_KOLOMMEN if k not in invoer.columns]
    if ontbreekt:
        raise ValueError(f"Ontbrekende kolommen in de invoer: {', '.join(ontbreekt)}.")
    if invoer.empty:
        raise ValueError("Er is geen projectie om in een rapport op te nemen.")

    _registreer_lettertypen()
    stijlen = _stijlen()
    tijdstip = tijdstip or datetime.datetime.now()
    breedte = A4[0] - 4 * cm - 12  # min de opvulling (2 x 6 pt) van het kader

    instel = res["invoer"]
    kwantiel = float(instel["pessimistisch_zekerheid"])
    sam = res["samenvatting"]
    strata = res["strata"]
    materialiteit_geld = float(res["materialiteit_geld"])
    optimistisch_over = bool(
        sam.set_index("scenario").loc["optimistisch", "overschreden"]
    )
    tekst_overschreden = (
        "al overschreden, ook zonder extra fouten"
        if optimistisch_over
        else "overschreden door verwachte fouten in andere strata"
    )

    onderdelen: list = [
        Paragraph("Projectierapport geldsteek gestratificeerd", stijlen["titel"]),
        Paragraph(
            f"Gemaakt op {tijdstip.day}-{tijdstip.month}-{tijdstip.year}.",
            stijlen["klein"],
        ),
        Paragraph(
            "Dit is een projectie, geen evaluatie van de afgeronde steekproef. De "
            "scenario's zeggen hoe de uitkomst eruit kan zien, niet hoe waarschijnlijk "
            "die is. De extrapolatie neemt aan dat de rest van de posten "
            "dezelfde foutfractie heeft als het al beoordeelde deel (of de ingevulde "
            "p_rest); bij een steekproef per tranche is dat een zware aanname.",
            stijlen["klein"],
        ),
        Paragraph("Instellingen", stijlen["kop1"]),
        _tabel(
            ["Instelling", "Waarde"],
            [
                ["Zekerheid", _nl(float(instel["zekerheid"]), 4)],
                ["Model", str(instel["model"])],
                ["Granulariteit", _nl(float(instel["granulariteit"]), 0)],
                [
                    "Zekerheid pessimistisch scenario",
                    _nl(float(instel["pessimistisch_zekerheid"]), 4),
                ],
                ["Materialiteit totaal (euro)", _nl(materialiteit_geld, 2)],
            ],
            [breedte * 0.5, breedte * 0.5],
            stijlen,
            rechts={1},
        ),
        Paragraph("Invoer per stratum", stijlen["kop1"]),
        _tabel(
            [
                "Stratum",
                "Waarde laag (euro)",
                "n gepland",
                "n tot nu",
                "k tot nu",
                "IHR",
                "IBR",
                "CAR",
                "Materialiteit",
            ],
            [
                [
                    str(r.naam),
                    _nl(r.waarde_laag, 2),
                    _nl(r.n_laag, 0),
                    _nl(r.n_tot_nu, 0),
                    _nl(r.k_tot_nu, 2),
                    str(r.ihr),
                    str(r.ibr),
                    str(r.car),
                    _nl(r.materialiteit, 4),
                ]
                for r in invoer.itertuples()
            ],
            [
                breedte * f
                for f in (0.14, 0.17, 0.11, 0.11, 0.11, 0.07, 0.07, 0.07, 0.15)
            ],
            stijlen,
            rechts={1, 2, 3, 4, 8},
        ),
        Paragraph(
            "Hoogstratum", stijlen["kop2"] if "kop2" in stijlen else stijlen["kop1"]
        ),
        _tabel(
            ["Stratum", "Waarde hoog (euro)", "Fout hoog (euro)"],
            [
                [str(r.naam), _nl(r.waarde_hoog, 2), _nl(r.fout_hoog, 2)]
                for r in invoer.itertuples()
            ],
            [breedte * f for f in (0.3, 0.35, 0.35)],
            stijlen,
            rechts={1, 2},
        ),
        Paragraph("Uitkomst per scenario", stijlen["kop1"]),
        _tabel(
            [
                "Scenario",
                "Max fout (euro)",
                "Materialiteit (euro)",
                "Onder materialiteit",
            ],
            [
                [
                    scenario_label(r.scenario, kwantiel),
                    _nl(r.max_fout_geld, 2),
                    _nl(r.materialiteit_geld, 2),
                    "nee" if r.overschreden else "ja",
                ]
                for r in sam.itertuples()
            ],
            [breedte * f for f in (0.4, 0.2, 0.22, 0.18)],
            stijlen,
            rechts={1, 2},
        ),
        Paragraph(
            f"Pessimistisch ({_nl(kwantiel * 100, 0)}%-grens): aangenomen is dat "
            f"de werkelijke fout gelijk is aan de {_nl(kwantiel * 100, 0)}%-grens "
            "van de gezamenlijke verdeling van de huidige stand. De verdeling van "
            "de extrapolatie aan het einde is opgeschoven met het verschil tussen "
            "die grens en het gezamenlijke gemiddelde van de huidige stand "
            f"(euro {_nl(float(res['verschuiving_populatie']), 2)}), vermenigvuldigd "
            "met het aandeel van de nog te beoordelen posten "
            f"({_nl(float(res['aandeel_rest']), 2)}); de verschuiving is euro "
            f"{_nl(float(res['verschuiving_pessimistisch']), 2)}. De spreiding is "
            "altijd die van de Beta-verdeling, ook bij het Poisson-model. Het is een "
            "stresstest (wat als het tegenvalt) en geen kans. De extra "
            "foutloze posten van het HARo tellen mee in de berekening.",
            stijlen["klein"],
        ),
        Paragraph("Scenario's en marge per stratum", stijlen["kop1"]),
        _tabel(
            [
                "Stratum",
                "k geen extra",
                "k extrapol.",
                "Extra posten (HARo)",
                "Max extra fouten in de rest",
                "Marge t.o.v. extrapolatie",
            ],
            [
                [
                    str(r.naam),
                    _nl(r.k_optimistisch, 2),
                    _nl(r.k_verwacht, 2),
                    _nl(r.extra_foutloze_posten, 0),
                    tekst_overschreden
                    if pd.isna(r.max_extra_k)
                    else _nl(r.max_extra_k, 0),
                    ""
                    if pd.isna(r.marge_boven_verwacht)
                    else _nl(r.marge_boven_verwacht, 1),
                ]
                for r in strata.itertuples()
            ],
            [breedte * f for f in (0.16, 0.12, 0.14, 0.16, 0.26, 0.16)],
            stijlen,
            rechts={1, 2, 3, 5},
        ),
        Paragraph(
            "Max extra fouten in de rest: het grootste aantal extra fouten in de nog "
            "te beoordelen posten van dit stratum waarbij de maximale fout niet boven "
            "de materialiteit komt, terwijl de andere strata hun verwachte aantal "
            "fouten houden. De marges van de strata zijn niet tegelijk beschikbaar: "
            "gebruikt het ene stratum zijn marge, dan krimpt die van de andere.",
            stijlen["klein"],
        ),
    ]

    stijlen["scenario"] = ParagraphStyle(
        "scenario",
        parent=stijlen["kop2"],
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#444444"),
        spaceBefore=6,
        spaceAfter=0,
    )
    onderdelen.append(Paragraph("Kanskrommen per scenario", stijlen["kop1"]))
    for scenario in _SCENARIOS:
        tekst = scenario_label(scenario, kwantiel)
        onderdelen.append(
            KeepTogether([
                Paragraph(f"Scenario: {escape(tekst)}", stijlen["scenario"]),
                _figuur_als_afbeelding(
                    res["evaluaties"][scenario],
                    breedte,
                    toon_waarden=True,
                    materialiteit_geld=materialiteit_geld,
                ),
                Spacer(1, 8),
            ])
        )

    onderdelen.append(Spacer(1, 12))
    onderdelen.append(
        Paragraph(
            f"Dit rapport is gemaakt met auditstat versie {escape(_auditstat_versie())} "
            f"op {tijdstip.day}-{tijdstip.month}-{tijdstip.year} "
            f"om {tijdstip:%H:%M:%S}.",
            stijlen["klein"],
        )
    )

    uit = io.BytesIO()
    doc = SimpleDocTemplate(
        uit,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="Projectierapport geldsteek gestratificeerd",
        author="auditstat",
    )
    doc.build(onderdelen, onFirstPage=_paginanummer, onLaterPages=_paginanummer)
    return uit.getvalue()
