import io

import pandas as pd
import pytest

pytest.importorskip("reportlab")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from auditstat.geldsteek_gestratificeerd import (  # noqa: E402
    evalueer_geldsteek_gestratificeerd,
)
from auditstat.geldsteek_gestratificeerd.rapport_evaluatie_pdf import (  # noqa: E402
    maak_evaluatie_rapport_pdf,
)

INSTELLINGEN = {"zekerheid": 0.95, "model": "binomiaal", "granulariteit": 5_000}


@pytest.fixture(scope="module")
def res():
    d = pd.DataFrame({
        "naam": ["Alfa", "Beta"],
        "waarde_laag": [1_000_000.0, 3_000_000.0],
        "n_laag": [100, 150],
        "k_laag": [1.0, 0.0],
        "ihr": ["H", "M"],
        "ibr": ["H", "M"],
        "car": ["H", "M"],
        "waarde_hoog": [0.0, 50_000.0],
        "fout_hoog": [0.0, 0.0],
        "materialiteit": [0.02, 0.02],
    })
    return evalueer_geldsteek_gestratificeerd(d, granulariteit=5_000)


def test_rapport_is_een_pdf_met_de_hoofdonderdelen(res):
    pdf = maak_evaluatie_rapport_pdf(res, INSTELLINGEN)
    assert pdf.startswith(b"%PDF")
    pypdf = pytest.importorskip("pypdf")
    tekst = "\n".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    for deel in ("Evaluatierapport", "Maximale fout", "Kanskromme", "Alfa", "Beta"):
        assert deel in tekst


def test_ontbrekende_instelling_geeft_value_error(res):
    with pytest.raises(ValueError, match="model"):
        maak_evaluatie_rapport_pdf(res, {"zekerheid": 0.95, "granulariteit": 1})


def test_ontbrekend_onderdeel_geeft_value_error():
    with pytest.raises(ValueError, match="steekproeven"):
        maak_evaluatie_rapport_pdf({}, INSTELLINGEN)
