"""PDF-rapport van een evaluatie van een gestratificeerde geldsteekproef.

Gebruikt reportlab (optionele dependency, extra ``pdf``) en dezelfde opmaak
als het SSO- en het planningsrapport.
"""

from __future__ import annotations

import datetime
import io
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from auditstat._formatting import nl_getal
from auditstat.sso.rapport_pdf import (
    _LETTER,
    _auditstat_versie,
    _figuur_als_afbeelding,
    _registreer_lettertypen,
    _stijlen,
    _tabel,
)

_STEEKPROEF_KOLOMMEN = [
    "naam",
    "waarde_laag",
    "n_laag",
    "k_laag",
    "ihr",
    "ibr",
    "car",
    "materialiteit",
    "waarde_hoog",
    "fout_hoog",
    "extra_foutloze_posten",
]


def _nl(x: float, decimalen: int = 0) -> str:
    return nl_getal(x, decimalen)


def _paginanummer(canvas, doc) -> None:
    from reportlab.lib import colors

    canvas.saveState()
    canvas.setFont(_LETTER, 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Pagina {doc.page}")
    canvas.drawString(2 * cm, 1.2 * cm, "auditstat \u2014 evaluatierapport")
    canvas.restoreState()


def maak_evaluatie_rapport_pdf(
    res: dict,
    instellingen: dict,
    tijdstip: datetime.datetime | None = None,
) -> bytes:
    """Maak een PDF-rapport van ``evalueer_geldsteek_gestratificeerd``.

    Parameters
    ----------
    res : dict
        Het resultaat van ``evalueer_geldsteek_gestratificeerd``.
    instellingen : dict
        Sleutels ``zekerheid``, ``model`` en ``granulariteit``.
    tijdstip : datetime.datetime, optional
        Datum en tijd van maken (standaard nu).

    Returns
    -------
    bytes
        De inhoud van het PDF-bestand.

    Raises
    ------
    ValueError
        Bij ontbrekende onderdelen of kolommen.
    """
    for sleutel in ("steekproeven", "max_fout_convolutie_geld", "kanskromme"):
        if sleutel not in res:
            raise ValueError(f"Resultaat mist onderdeel: {sleutel}.")
    for sleutel in ("zekerheid", "model", "granulariteit"):
        if sleutel not in instellingen:
            raise ValueError(f"Instelling ontbreekt: {sleutel}.")
    st_ = res["steekproeven"]
    ontbreekt = [k for k in _STEEKPROEF_KOLOMMEN if k not in st_.columns]
    if ontbreekt:
        raise ValueError(f"Ontbrekende kolommen in de invoer: {', '.join(ontbreekt)}.")
    if st_.empty:
        raise ValueError("Er is geen evaluatie om in een rapport op te nemen.")

    _registreer_lettertypen()
    stijlen = _stijlen()
    tijdstip = tijdstip or datetime.datetime.now()
    breedte = A4[0] - 4 * cm - 12  # min de opvulling (2 x 6 pt) van het kader

    populatie = float(res["populatie_totaal"])
    onderdelen: list = [
        Paragraph("Evaluatierapport geldsteek gestratificeerd", stijlen["titel"]),
        Paragraph(
            f"Gemaakt op {tijdstip.day}-{tijdstip.month}-{tijdstip.year}.",
            stijlen["klein"],
        ),
        Paragraph("Instellingen", stijlen["kop1"]),
        _tabel(
            ["Instelling", "Waarde"],
            [
                ["Zekerheid", _nl(float(instellingen["zekerheid"]), 4)],
                ["Model", str(instellingen["model"])],
                ["Granulariteit", _nl(float(instellingen["granulariteit"]), 0)],
                ["Totale waarde populatie (euro)", _nl(populatie, 2)],
            ],
            [breedte * 0.5, breedte * 0.5],
            stijlen,
            rechts={1},
        ),
        Paragraph("Resultaat", stijlen["kop1"]),
        _tabel(
            ["Maat", "Euro", "Fractie van populatie"],
            [
                [
                    naam,
                    _nl(float(res[f"{sleutel}_geld"]), 2),
                    _nl(float(res[sleutel]), 4),
                ]
                for naam, sleutel in (
                    ("Minimale fout", "min_fout_convolutie"),
                    ("Meest waarschijnlijke fout", "modus_fout_convolutie"),
                    ("Gemiddelde fout", "gemiddelde_fout_convolutie"),
                    ("Maximale fout", "max_fout_convolutie"),
                )
            ],
            [breedte * f for f in (0.4, 0.3, 0.3)],
            stijlen,
            rechts={1, 2},
        ),
        Paragraph("Invoer laagstratum", stijlen["kop1"]),
        _tabel(
            [
                "Stratum",
                "Waarde laag (euro)",
                "n",
                "k",
                "IHR",
                "IBR",
                "CAR",
                "Materialiteit",
                "Extra posten (HARo)",
            ],
            [
                [
                    str(r.naam),
                    _nl(r.waarde_laag, 2),
                    _nl(r.n_laag, 0),
                    _nl(r.k_laag, 2),
                    str(r.ihr),
                    str(r.ibr),
                    str(r.car),
                    _nl(r.materialiteit, 4),
                    _nl(r.extra_foutloze_posten, 0),
                ]
                for r in st_.itertuples()
            ],
            [breedte * f for f in (0.14, 0.17, 0.09, 0.09, 0.07, 0.07, 0.07, 0.15, 0.15)],
            stijlen,
            rechts={1, 2, 3, 7, 8},
        ),
        Paragraph("Invoer hoogstratum", stijlen["kop1"]),
        _tabel(
            ["Stratum", "Waarde hoog (euro)", "Fout hoog (euro)"],
            [
                [str(r.naam), _nl(r.waarde_hoog, 2), _nl(r.fout_hoog, 2)]
                for r in st_.itertuples()
            ],
            [breedte * f for f in (0.3, 0.35, 0.35)],
            stijlen,
            rechts={1, 2},
        ),
        KeepTogether([
            Paragraph("Kanskromme", stijlen["kop1"]),
            _figuur_als_afbeelding(res, breedte, toon_waarden=True),
        ]),
        Spacer(1, 12),
        Paragraph(
            f"Dit rapport is gemaakt met auditstat versie {escape(_auditstat_versie())} "
            f"op {tijdstip.day}-{tijdstip.month}-{tijdstip.year} "
            f"om {tijdstip:%H:%M:%S}.",
            stijlen["klein"],
        ),
    ]

    uit = io.BytesIO()
    doc = SimpleDocTemplate(
        uit,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="Evaluatierapport geldsteek gestratificeerd",
        author="auditstat",
    )
    doc.build(onderdelen, onFirstPage=_paginanummer, onLaterPages=_paginanummer)
    return uit.getvalue()
