import io

import pandas as pd
import pytest

pytest.importorskip("reportlab")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from auditstat.geldsteek_gestratificeerd import (  # noqa: E402
    projecteer_geldsteek_gestratificeerd,
)
from auditstat.geldsteek_gestratificeerd.rapport_projectie_pdf import (  # noqa: E402
    maak_projectie_rapport_pdf,
)


def _pdf_tekst(pdf: bytes) -> str:
    pypdf = pytest.importorskip("pypdf")
    lezer = pypdf.PdfReader(io.BytesIO(pdf))
    return "\n".join(p.extract_text() for p in lezer.pages)


@pytest.fixture(scope="module")
def invoer() -> pd.DataFrame:
    return pd.DataFrame({
        "naam": ["Alfa", "Beta"],
        "waarde_laag": [1_000_000.0, 3_000_000.0],
        "n_laag": [200, 300],
        "n_tot_nu": [100, 120],
        "k_tot_nu": [1.0, 0.0],
        "ihr": ["H", "M"],
        "ibr": ["H", "M"],
        "car": ["H", "M"],
        "materialiteit": [0.02, 0.02],
        "waarde_hoog": [0.0, 50_000.0],
        "fout_hoog": [0.0, 0.0],
    })


@pytest.fixture(scope="module")
def res(invoer):
    return projecteer_geldsteek_gestratificeerd(invoer, granulariteit=5_000)


def test_rapport_is_een_pdf_met_de_hoofdonderdelen(res, invoer):
    pdf = maak_projectie_rapport_pdf(res, invoer)
    assert pdf.startswith(b"%PDF")
    tekst = _pdf_tekst(pdf)
    for deel in (
        "Projectierapport",
        "geen evaluatie",
        "Uitkomst per scenario",
        "Kanskrommen per scenario",
        "Alfa",
        "Beta",
        "geen verdere fouten",
        "voorspellend 80%-kwantiel",
    ):
        assert deel in tekst


def test_ontbrekende_kolom_geeft_value_error(res, invoer):
    with pytest.raises(ValueError, match="ihr"):
        maak_projectie_rapport_pdf(res, invoer.drop(columns="ihr"))


def test_leeg_resultaat_geeft_value_error(invoer):
    with pytest.raises(ValueError, match="evaluaties"):
        maak_projectie_rapport_pdf({"strata": 1, "samenvatting": 1, "invoer": 1}, invoer)
