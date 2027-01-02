import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from auditstat.geldsteek_gestratificeerd.evalueer_geldsteek_gestratificeerd import (
    evalueer_geldsteek_gestratificeerd,
)
from auditstat.geldsteek_gestratificeerd.voorbeeld_stapp import (
    genereer_voorbeeld_stapp,
    maak_voorbeeld_zip,
    standaard_aantallen,
    voorbeeld_samenvatting,
)


@pytest.fixture
def invoer():
    return pd.DataFrame({
        "naam": ["A", "B"],
        "waarde_laag": [1_000_000.0, 250_000.55],
        "n_laag": [100, 60],
        "k_laag": [2.0, 0.0],
    })


def test_posten_zijn_gelijk_en_de_taint_is_k_over_n(invoer):
    v = genereer_voorbeeld_stapp(invoer)
    massa = v["massa"]
    for prefix, k, n in (("A", 2.0, 100), ("B", 0.0, 60)):
        deel = massa[massa["id"].str.startswith(prefix + "-")]
        assert deel["bedrag"].nunique() == 1
        assert deel["bedrag_fout"].nunique() == 1
        taint = deel["bedrag_fout"].iloc[0] / deel["bedrag"].iloc[0]
        assert taint == pytest.approx(k / n, abs=0.001)


def test_bedragen_zijn_hele_centen(invoer):
    massa = genereer_voorbeeld_stapp(invoer)["massa"]
    for kolom in ("bedrag", "bedrag_fout"):
        cent = massa[kolom] * 100
        assert np.allclose(cent, np.rint(cent))
    assert massa["id"].is_unique


def test_getrokken_posten_vormen_het_hoogstratum(invoer):
    v = genereer_voorbeeld_stapp(invoer)
    strata = v["strata"].set_index("naam")
    massa = v["massa"]
    for _, rij in v["steekproeven"].iterrows():
        s = strata.loc[rij["naam"]]
        n_massa = int(s["aantal_massa_laag"])
        w = s["bedrag_per_post"]
        n = int(rij["n_laag"])
        assert rij["n_laag"] == n == s["n_laag"]
        assert rij["waarde_laag"] == pytest.approx((n_massa - n) * w, abs=0.005)
        assert rij["waarde_hoog"] == pytest.approx(n * w, abs=0.005)
        assert rij["fout_hoog"] == pytest.approx(n * s["fout_per_post"], abs=0.005)
        assert rij["k_laag"] == pytest.approx(s["k_laag_gerealiseerd"])
        assert rij["waarde_laag"] + rij["waarde_hoog"] == pytest.approx(
            massa.loc[massa["id"].str.startswith(rij["naam"] + "-"), "bedrag"].sum(),
            abs=0.005,
        )


def test_interval_is_groter_dan_elke_post(invoer):
    v = genereer_voorbeeld_stapp(invoer)
    assert (v["strata"]["interval"] > v["strata"]["bedrag_per_post"]).all()


def test_resultaat_hoort_bij_de_omgezette_invoer(invoer):
    v = genereer_voorbeeld_stapp(
        invoer, instellingen={"model": "poisson", "granulariteit": 5_000}
    )
    opnieuw = evalueer_geldsteek_gestratificeerd(
        v["steekproeven"],
        model="poisson",
        zekerheid=0.95,
        methode="FFT samen",
        granulariteit=5_000,
    )
    assert v["resultaat"]["max_fout_convolutie_geld"] == pytest.approx(
        opnieuw["max_fout_convolutie_geld"]
    )


def test_gerealiseerde_k_wijkt_weinig_af(invoer):
    strata = genereer_voorbeeld_stapp(invoer)["strata"].set_index("naam")
    assert strata.loc["A", "k_laag_gerealiseerd"] == pytest.approx(2.0, abs=0.01)
    assert strata.loc["B", "k_laag_gerealiseerd"] == 0.0


def test_standaard_aantallen_voldoen_aan_ondergrenzen(invoer):
    aantallen = standaard_aantallen(invoer.assign(materialiteit=0.01))
    for _, r in aantallen.iterrows():
        n = int(invoer.set_index("naam").loc[r["naam"], "n_laag"])
        assert r["aantal_massa_laag"] >= 200
        assert r["aantal_massa_laag"] > n
    # Het standaardvoorstel moet zonder fout door de generator komen.
    genereer_voorbeeld_stapp(invoer, aantallen=aantallen)


def test_eigen_hoogstratum_geeft_value_error(invoer):
    invoer = invoer.assign(waarde_hoog=[1000.0, 0.0], fout_hoog=[0.0, 0.0])
    with pytest.raises(ValueError, match="hoogstratum"):
        genereer_voorbeeld_stapp(invoer)


def test_niet_gehele_n_geeft_value_error(invoer):
    invoer["n_laag"] = [100.5, 60.0]
    with pytest.raises(ValueError, match="geheel"):
        genereer_voorbeeld_stapp(invoer)


def test_k_groter_dan_n_geeft_value_error(invoer):
    invoer.loc[0, "k_laag"] = 101.0
    with pytest.raises(ValueError, match="k_laag"):
        genereer_voorbeeld_stapp(invoer)


def test_aantal_in_massa_moet_groter_zijn_dan_n(invoer):
    aantallen = pd.DataFrame({"naam": ["A", "B"], "aantal_massa_laag": [100, 500]})
    with pytest.raises(ValueError, match="groter zijn dan n_laag"):
        genereer_voorbeeld_stapp(invoer, aantallen=aantallen)


def test_ontbrekend_aantal_voor_stratum_geeft_value_error(invoer):
    aantallen = pd.DataFrame({"naam": ["A"], "aantal_massa_laag": [1000]})
    with pytest.raises(ValueError, match="Geen aantal posten"):
        genereer_voorbeeld_stapp(invoer, aantallen=aantallen)


def test_foutbedrag_van_getrokken_posten_boven_materialiteit_geeft_value_error():
    invoer = pd.DataFrame({
        "naam": ["A"],
        "waarde_laag": [100_000.0],
        "n_laag": [50],
        "k_laag": [10.0],
        "materialiteit": [0.01],
    })
    aantallen = pd.DataFrame({"naam": ["A"], "aantal_massa_laag": [100]})
    with pytest.raises(ValueError, match="materialiteit"):
        genereer_voorbeeld_stapp(invoer, aantallen=aantallen)


def test_dubbele_voorvoegsels_geven_value_error(invoer):
    invoer["naam"] = ["A b", "A-b"]
    with pytest.raises(ValueError, match="voorvoegsels"):
        genereer_voorbeeld_stapp(invoer)


def test_zip_heeft_per_stratum_een_bestand_en_json(invoer):
    v = genereer_voorbeeld_stapp(invoer)
    with zipfile.ZipFile(io.BytesIO(maak_voorbeeld_zip(v, pdf=b"%PDF"))) as z:
        assert sorted(z.namelist()) == [
            "massa_A.csv",
            "massa_B.csv",
            "rapport.pdf",
            "voorbeeld.json",
        ]
        kop = z.read("massa_A.csv").decode().splitlines()[0]
        assert kop == "id;bedrag;bedrag_fout"
        assert "," in z.read("massa_A.csv").decode().splitlines()[1]
        info = json.loads(z.read("voorbeeld.json"))
    assert info["aantal_posten_te_trekken"] == 160
    assert "uitkomst_auditstat" in info
    assert info["uitkomst_auditstat"]["max_fout_convolutie"]["euro"] == pytest.approx(
        v["resultaat"]["max_fout_convolutie_geld"]
    )


def test_zip_zonder_pdf_heeft_geen_rapport(invoer):
    v = genereer_voorbeeld_stapp(invoer)
    with zipfile.ZipFile(io.BytesIO(maak_voorbeeld_zip(v))) as z:
        assert "rapport.pdf" not in z.namelist()


def test_samenvatting_bevat_gerealiseerde_invoer(invoer):
    v = genereer_voorbeeld_stapp(invoer)
    info = voorbeeld_samenvatting(v)
    assert len(info["invoer_van_de_evaluatie"]) == 2
    assert info["aantal_posten_massa"] == len(v["massa"])
