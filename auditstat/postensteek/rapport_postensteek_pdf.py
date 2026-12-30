"""PDF-rapport van een evaluatie van een postensteekproef.

Gebruikt reportlab (optionele dependency, extra ``pdf``) en dezelfde opmaak
als de andere rapporten.
"""

from __future__ import annotations

import datetime
import io
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from auditstat._formatting import nl_getal
from auditstat.postensteek.evalueer_postensteek import plot_evalueer_postensteek
from auditstat.sso.rapport_pdf import (
    _LETTER,
    _auditstat_versie,
    _registreer_lettertypen,
    _stijlen,
    _tabel,
)

_SLEUTELS = ("n", "k", "verdeling", "zekerheid", "norm", "pmin", "pmax", "phigh")


def _nl(x: float, decimalen: int = 0) -> str:
    return nl_getal(x, decimalen)


def _paginanummer(canvas, doc) -> None:
    from reportlab.lib import colors

    canvas.saveState()
    canvas.setFont(_LETTER, 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Pagina {doc.page}")
    canvas.drawString(2 * cm, 1.2 * cm, "auditstat \u2014 postensteekrapport")
    canvas.restoreState()


def _figuur(res: dict, breedte: float) -> Image:
    fig = plot_evalueer_postensteek(
        res,
        toon_massa=res["verdeling"] == "hypergeometrisch",
        figsize=(8.27, 8.0),
    )
    try:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    buf.seek(0)
    from PIL import Image as PilImage

    with PilImage.open(buf) as im:
        px_b, px_h = im.size
    buf.seek(0)
    return Image(buf, width=breedte, height=breedte * px_h / px_b)


def maak_postensteek_rapport_pdf(
    res: dict,
    overgestapt: bool = False,
    tijdstip: datetime.datetime | None = None,
) -> bytes:
    """Maak een PDF-rapport van het resultaat van ``evalueer_postensteek``.

    Parameters
    ----------
    res : dict
        Het resultaat van ``evalueer_postensteek``.
    overgestapt : bool
        Of de app automatisch van hypergeometrisch naar binomiaal is
        overgestapt vanwege een zeer grote massa (wordt vermeld).
    tijdstip : datetime.datetime, optional
        Datum en tijd van maken (standaard nu).

    Returns
    -------
    bytes
        De inhoud van het PDF-bestand.

    Raises
    ------
    ValueError
        Bij ontbrekende onderdelen in ``res``.
    """
    ontbreekt = [k for k in _SLEUTELS if k not in res]
    if ontbreekt:
        raise ValueError(f"Resultaat mist onderdelen: {', '.join(ontbreekt)}.")

    _registreer_lettertypen()
    stijlen = _stijlen()
    tijdstip = tijdstip or datetime.datetime.now()
    breedte = A4[0] - 4 * cm - 12  # min de opvulling (2 x 6 pt) van het kader
    hyper = res["verdeling"] == "hypergeometrisch"
    massa = res.get("massa") or 0

    instel = [
        ["Aantal beoordeelde posten (n)", _nl(res["n"], 0)],
        ["Aantal fouten (k)", _nl(res["k"], 2)],
        ["Verdeling", str(res["verdeling"])],
        ["Zekerheid", _nl(res["zekerheid"], 4)],
        ["Norm", f"{_nl(res['norm'] * 100, 2)}%" if res["norm"] > 0 else "geen"],
    ]
    if hyper and massa:
        instel.append(["Massa N (posten)", _nl(massa, 0)])
    uitkomst = []
    for naam, sleutel in (
        ("Minimale fout", "pmin"),
        ("Meest waarschijnlijke fout", "phigh"),
        ("Maximale fout", "pmax"),
    ):
        rij = [naam, f"{_nl(res[sleutel] * 100, 2)}%"]
        if hyper and massa:
            rij.append(f"{_nl(res[sleutel] * massa, 0)} posten")
        elif hyper:
            rij.append("")
        uitkomst.append(rij)
    kopjes = ["Maat", "Foutfractie"] + (["Posten"] if hyper and massa else [])

    onderdelen: list = [
        Paragraph("Postensteekrapport", stijlen["titel"]),
        Paragraph(
            f"Gemaakt op {tijdstip.day}-{tijdstip.month}-{tijdstip.year}.",
            stijlen["klein"],
        ),
        Paragraph("Instellingen", stijlen["kop1"]),
        _tabel(
            ["Instelling", "Waarde"],
            instel,
            [breedte * 0.5, breedte * 0.5],
            stijlen,
            rechts={1},
        ),
        Paragraph("Resultaat", stijlen["kop1"]),
        _tabel(
            kopjes,
            uitkomst,
            [breedte / len(kopjes)] * len(kopjes),
            stijlen,
            rechts={1, 2},
        ),
    ]
    if res["norm"] > 0:
        onderdelen.append(Spacer(1, 4))
        onderdelen.append(
            Paragraph(
                f"Kans op een fout boven de norm ({_nl(res['norm'] * 100, 2)}%): "
                f"{_nl(res['kans_boven_norm'] * 100, 2)}%.",
                stijlen["tekst"],
            )
        )
    if overgestapt:
        onderdelen.append(Spacer(1, 4))
        onderdelen.append(
            Paragraph(
                "De massa N is zeer groot. Daarom is automatisch de binomiale "
                "verdeling gebruikt in plaats van de hypergeometrische; bij zo'n "
                "grote massa is het verschil verwaarloosbaar.",
                stijlen["klein"],
            )
        )
    onderdelen.append(
        KeepTogether([Paragraph("Kanskromme", stijlen["kop1"]), _figuur(res, breedte)])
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
        title="Postensteekrapport",
        author="auditstat",
    )
    doc.build(onderdelen, onFirstPage=_paginanummer, onLaterPages=_paginanummer)
    return uit.getvalue()
