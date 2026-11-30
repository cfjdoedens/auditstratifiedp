import io

import pytest

pytest.importorskip("reportlab")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from auditstat.postensteek.evalueer_postensteek import (
    evalueer_postensteek,  # noqa: E402
)
from auditstat.postensteek.rapport_postensteek_pdf import (  # noqa: E402
    maak_postensteek_rapport_pdf,
)


def _tekst(pdf: bytes) -> str:
    pypdf = pytest.importorskip("pypdf")
    return "\n".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)


@pytest.mark.parametrize("verdeling", ["hypergeometrisch", "binomiaal", "poisson"])
def test_rapport_is_een_pdf_met_de_hoofdonderdelen(verdeling):
    res = evalueer_postensteek(n=100, k=2, verdeling=verdeling, zekerheid=0.95, norm=0.05)
    pdf = maak_postensteek_rapport_pdf(res)
    assert pdf.startswith(b"%PDF")
    tekst = _tekst(pdf)
    for deel in ("Postensteekrapport", "Maximale fout", "Kanskromme", "norm"):
        assert deel in tekst


def test_ontbrekend_onderdeel_geeft_value_error():
    with pytest.raises(ValueError, match="pmax"):
        maak_postensteek_rapport_pdf({"n": 1})
