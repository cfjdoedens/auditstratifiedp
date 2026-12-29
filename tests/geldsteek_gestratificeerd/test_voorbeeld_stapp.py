import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from auditstat.geldsteek_gestratificeerd.voorbeeld_stapp import (
    genereer_voorbeeld_stapp,
    maak_voorbeeld_zip,
    standaard_aantallen,
)


@pytest.fixture
def invoer():
    return pd.DataFrame({
        "naam": ["A", "B"],
        "waarde_laag": [1_000_000.0, 250_000.55],
        "n_laag": [100, 60],
        "k_laag": [2.4, 0.0],
        "waarde_hoog": [200_000.0, 0.0],
        "fout_hoog": [5_000.0, 0.0],
    })


def test_massa_en_getrokken_kloppen_met_invoer(invoer):
    v = genereer_voorbeeld_stapp(invoer, seed=3, variant="gespreid")
    massa, getr = v["massa"], v["getrokken"]
    assert massa["id"].is_unique
    assert set(getr["id"]) <= set(massa["id"])
    assert massa["bedrag"].sum() == pytest.approx(
        1_000_000 + 250_000.55 + 200_000, abs=0.005
    )
    st_ = v["steekproeven"].set_index("naam")
    assert st_.loc["A", "n_laag"] == 100 and st_.loc["B", "n_laag"] == 60
    assert st_.loc["A", "fout_hoog"] == pytest.approx(5_000.0, abs=0.005)
    assert st_.loc["A", "waarde_hoog"] == pytest.approx(200_000.0, abs=0.005)
    # 100 + 60 getrokken laagposten plus 3 hoogposten van A
    assert len(getr) == 163


def test_bedragen_zijn_hele_centen_en_fout_past_in_post(invoer):
    v = genereer_voorbeeld_stapp(invoer, seed=5)
    for kolom in ("bedrag", "bedrag_fout"):
        cent = v["getrokken"][kolom] * 100
        assert np.allclose(cent, np.rint(cent))
    assert (v["getrokken"]["bedrag_fout"] <= v["getrokken"]["bedrag"] + 1e-9).all()
    assert (v["getrokken"]["bedrag_fout"] >= 0).all()


def test_k_gerealiseerd_dicht_bij_gevraagd_en_meeste_posten_foutloos(invoer):
    v = genereer_voorbeeld_stapp(invoer, seed=11, variant="gespreid")
    a = v["strata"].set_index("naam").loc["A"]
    assert a["k_laag_gerealiseerd"] == pytest.approx(2.4, abs=0.01)
    assert 3 <= a["aantal_foute_posten_laag"] <= 6
    b = v["strata"].set_index("naam").loc["B"]
    assert b["aantal_foute_posten_laag"] == 0


def test_taints_hoogstens_een(invoer):
    inv = invoer.assign(k_laag=[9.0, 0.0])
    v = genereer_voorbeeld_stapp(inv, seed=2)
    g = v["getrokken"]
    laag = g[~g["id"].str.contains("-H")]
    assert (laag["bedrag_fout"] / laag["bedrag"]).max() <= 1.0 + 1e-9


def test_reproduceerbaar_en_andere_seed_geeft_ander_voorbeeld(invoer):
    a = genereer_voorbeeld_stapp(invoer, seed=7)
    b = genereer_voorbeeld_stapp(invoer, seed=7)
    c = genereer_voorbeeld_stapp(invoer, seed=8)
    pd.testing.assert_frame_equal(a["getrokken"], b["getrokken"])
    assert not a["getrokken"].equals(c["getrokken"])


def test_resultaat_hoort_bij_gerealiseerde_invoer(invoer):
    from auditstat.geldsteek_gestratificeerd import evalueer_geldsteek_gestratificeerd

    v = genereer_voorbeeld_stapp(invoer, seed=4)
    opnieuw = evalueer_geldsteek_gestratificeerd(
        v["steekproeven"], granulariteit=10_000, vergelijk=True
    )
    assert opnieuw["max_fout_convolutie_geld"] == pytest.approx(
        v["resultaat"]["max_fout_convolutie_geld"]
    )


def test_niet_gehele_n_geeft_value_error(invoer):
    with pytest.raises(ValueError, match="niet geheel"):
        genereer_voorbeeld_stapp(invoer.assign(n_laag=[100.5, 60]))


def test_n_groter_dan_massa_geeft_value_error(invoer):
    aant = standaard_aantallen(invoer).assign(aantal_massa_laag=[50, 500])
    with pytest.raises(ValueError, match="groter dan het aantal"):
        genereer_voorbeeld_stapp(invoer, aantallen=aant)


def test_hoogstratum_zonder_posten_geeft_value_error(invoer):
    aant = standaard_aantallen(invoer, "gespreid").assign(aantal_massa_hoog=[0, 0])
    with pytest.raises(ValueError, match="hoogstratum"):
        genereer_voorbeeld_stapp(invoer, aantallen=aant, variant="gespreid")


def test_zip_bevat_bestanden_met_juiste_kolommen(invoer):
    v = genereer_voorbeeld_stapp(invoer, seed=1)
    data = maak_voorbeeld_zip(v, pdf=b"%PDF-test")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        namen = sorted(z.namelist())
        assert namen == [
            *(f"massa_{n}.csv" for n in sorted(v["strata"]["id_voorvoegsel"])),
            "rapport.pdf",
            "voorbeeld.json",
        ]
        eerste = [n for n in namen if n.startswith("massa_")][0]
        assert z.read(eerste).decode().splitlines()[0] == "id;bedrag;bedrag_fout"
        info = json.loads(z.read("voorbeeld.json"))
    assert info["aantal_posten_getrokken"] == len(v["getrokken"])
    assert info["uitkomst_auditstat"]["max_fout_convolutie"]["euro"] > 0


def test_invoertabel_uit_parameters_en_voorbeeld():
    from auditstat.geldsteek_gestratificeerd.voorbeeld_stapp import (
        maak_invoertabel_uit_parameters,
    )

    t = maak_invoertabel_uit_parameters(
        3, 10_000_000, 80, 0.02, aandeel_hoog=0.1, fout_hoog_aandeel=0.05
    )
    assert list(t["naam"]) == ["A", "B", "C"]
    assert (t["waarde_laag"] + t["waarde_hoog"]).sum() == pytest.approx(10_000_000, abs=3)
    assert (t["k_laag"] == 1.6).all()
    v = genereer_voorbeeld_stapp(t, seed=1)
    assert v["resultaat"]["max_fout_convolutie_geld"] > 0


@pytest.mark.parametrize(
    "kw",
    [
        {"aantal_strata": 0},
        {"waarde_totaal": 0},
        {"n_per_stratum": 2.5},
        {"foutfractie": 1.5},
        {"aandeel_hoog": 1.0},
        {"materialiteit": 0},
        {"ihr": "X"},
        {"aandeel_hoog": 0.2, "fout_hoog_aandeel": 0.9},
    ],
)
def test_invoertabel_uit_parameters_ongeldig(kw):
    from auditstat.geldsteek_gestratificeerd.voorbeeld_stapp import (
        maak_invoertabel_uit_parameters,
    )

    basis = dict(aantal_strata=2, waarde_totaal=1e6, n_per_stratum=50, foutfractie=0.01)
    with pytest.raises(ValueError):
        maak_invoertabel_uit_parameters(**{**basis, **kw})


def test_voorbeeldreeks_zip_met_mappen_en_overzicht():
    from auditstat.geldsteek_gestratificeerd.voorbeeld_stapp import (
        genereer_voorbeeldreeks,
        maak_parametertabel_willekeurig,
    )

    tab = maak_parametertabel_willekeurig(
        3, {"aantal_strata": (1, 2), "n_per_stratum": (30, 50)}, seed=5
    )
    assert len(tab) == 3
    pd.testing.assert_frame_equal(
        tab,
        maak_parametertabel_willekeurig(
            3, {"aantal_strata": (1, 2), "n_per_stratum": (30, 50)}, seed=5
        ),
    )
    data = genereer_voorbeeldreeks(tab, seed=10, maak_pdf=lambda r, i: b"%PDF")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        namen = z.namelist()
        assert "overzicht.csv" in namen
        for i in (1, 2, 3):
            for f in ("voorbeeld.json", "rapport.pdf"):
                assert f"voorbeeld_{i:02d}/{f}" in namen
            assert any(
                n.startswith(f"voorbeeld_{i:02d}/massa_") for n in namen
            )
        assert len(z.read("overzicht.csv").decode().splitlines()) == 4


def test_voorbeeldreeks_fout_noemt_rijnummer():
    from auditstat.geldsteek_gestratificeerd.voorbeeld_stapp import (
        genereer_voorbeeldreeks,
        maak_parametertabel_willekeurig,
    )

    tab = maak_parametertabel_willekeurig(2, {}, seed=1)
    tab.loc[1, "foutfractie"] = 2.0
    with pytest.raises(ValueError, match="Voorbeeld 2"):
        genereer_voorbeeldreeks(tab)


def test_parametertabel_ongeldige_bereiken():
    from auditstat.geldsteek_gestratificeerd.voorbeeld_stapp import (
        maak_parametertabel_willekeurig,
    )

    with pytest.raises(ValueError):
        maak_parametertabel_willekeurig(0, {})
    with pytest.raises(ValueError, match="minimum"):
        maak_parametertabel_willekeurig(2, {"foutfractie": (0.5, 0.1)})


def test_gelijk_alle_laagposten_zelfde_taint_en_een_hoogpost(invoer):
    v = genereer_voorbeeld_stapp(invoer, seed=3)
    g = v["getrokken"]
    hoog = g[g["id"].str.contains("-H")]
    laag = g[~g["id"].str.contains("-H")]
    assert list(hoog["id"]) == ["A-H001"]
    assert hoog["bedrag"].iloc[0] == pytest.approx(200_000.0)
    assert hoog["bedrag_fout"].iloc[0] == pytest.approx(5_000.0)
    a = laag[laag["id"].str.startswith("A-")]
    taints = (a["bedrag_fout"] * 100).round().astype(int) / (a["bedrag"] * 100).round().astype(int)
    assert taints.nunique() == 1
    assert taints.iloc[0] == pytest.approx(0.024)
    # B heeft k = 0: geen fouten
    assert (laag[laag["id"].str.startswith("B-")]["bedrag_fout"] == 0).all()


def test_gelijk_alle_samenvattingen_van_k_vallen_samen(invoer):
    v = genereer_voorbeeld_stapp(invoer, seed=9)
    g = v["getrokken"]
    a = g[g["id"].str.startswith("A-") & ~g["id"].str.contains("-H")]
    som_taints = (a["bedrag_fout"] / a["bedrag"]).sum()
    gemiddelde_maal_n = (a["bedrag_fout"] / a["bedrag"]).mean() * len(a)
    geldgewogen_maal_n = a["bedrag_fout"].sum() / a["bedrag"].sum() * len(a)
    assert som_taints == pytest.approx(2.4, abs=1e-9)
    assert gemiddelde_maal_n == pytest.approx(som_taints, abs=1e-9)
    assert geldgewogen_maal_n == pytest.approx(som_taints, abs=1e-9)
    assert v["steekproeven"].set_index("naam").loc["A", "k_laag"] == pytest.approx(2.4, abs=1e-9)


def test_gelijk_zonder_hoogstratum_geen_hoogpost(invoer):
    v = genereer_voorbeeld_stapp(invoer, seed=1)
    assert not v["getrokken"]["id"].str.startswith("B-H").any()
    assert not v["massa"]["id"].str.startswith("B-H").any()


def test_ongeldige_variant(invoer):
    with pytest.raises(ValueError, match="variant"):
        genereer_voorbeeld_stapp(invoer, variant="x")


@pytest.mark.parametrize("variant", ["gelijk", "gespreid"])
def test_getrokken_posten_zijn_een_systematische_geldsteekproef(variant):
    invoer = pd.DataFrame({
        "naam": ["A"],
        "waarde_laag": [1_000_000.0],
        "n_laag": [50],
        "k_laag": [2.0],
        "waarde_hoog": [100_000.0],
        "fout_hoog": [0.0],
    })
    v = genereer_voorbeeld_stapp(invoer, seed=3, variant=variant)
    rij = v["strata"].iloc[0]
    interval, start = rij["interval_laag"], rij["startpunt_laag"]
    laag = v["massa"][v["massa"]["id"].str.startswith("A-0")].reset_index(drop=True)
    assert (laag["bedrag"] < interval).all()
    eind = laag["bedrag"].cumsum().to_numpy()
    posities = start + interval * np.arange(50)
    verwacht = laag["id"].to_numpy()[np.searchsorted(eind, posities, side="right")]
    getr = v["getrokken"]
    assert list(getr["id"][getr["id"].str.startswith("A-0")]) == list(verwacht)


def test_hoogpost_kleiner_dan_interval_geeft_value_error():
    invoer = pd.DataFrame({
        "naam": ["A"],
        "waarde_laag": [1_000_000.0],
        "n_laag": [50],
        "k_laag": [0.0],
        "waarde_hoog": [1_000.0],
        "fout_hoog": [0.0],
    })
    with pytest.raises(ValueError, match="steekproefinterval"):
        genereer_voorbeeld_stapp(invoer, seed=1)


def test_gelijk_geeft_foutbedrag_per_post_in_massa_en_geen_getrokken_csv(invoer):
    v = genereer_voorbeeld_stapp(invoer, seed=5)
    massa = v["massa"]
    assert "bedrag_fout" in massa.columns
    laag = massa[massa["id"].str.contains("-0")]
    n_a = 100
    t = round(2.4 / n_a, 3)
    a = laag[laag["id"].str.startswith("A-")]
    assert np.allclose(a["bedrag_fout"], a["bedrag"] * t, atol=0.005)
    assert (massa["bedrag_fout"] <= massa["bedrag"]).all()
    namen = zipfile.ZipFile(io.BytesIO(maak_voorbeeld_zip(v))).namelist()
    assert not any(n.startswith("getrokken") for n in namen)
    assert any(n.startswith("massa_") for n in namen)


@pytest.fixture
def invoer_gelijke_posten():
    return pd.DataFrame({
        "naam": ["A", "B"],
        "waarde_laag": [10_000_000.0, 4_000_000.0],
        "n_laag": [100, 60],
        "k_laag": [2.4, 0.0],
        "waarde_hoog": [0.0, 0.0],
        "fout_hoog": [0.0, 0.0],
    })


def test_gelijke_posten_even_grote_posten_en_taint_k_over_n(invoer_gelijke_posten):
    v = genereer_voorbeeld_stapp(
        invoer_gelijke_posten, seed=2, variant="gelijke_posten"
    )
    massa = v["massa"]
    a = massa[massa["id"].str.startswith("A-")]
    assert a["bedrag"].nunique() == 1
    assert a["bedrag"].iloc[0] == int(a["bedrag"].iloc[0])  # hele euro's
    assert np.allclose(a["bedrag_fout"] / a["bedrag"], 2.4 / 100, rtol=1e-12)
    rij = v["steekproeven"].set_index("naam").loc["A"]
    assert rij["n_laag"] == 100
    assert rij["k_laag"] == pytest.approx(2.4)


def test_gelijke_posten_waarde_laag_is_som_van_niet_getrokken_posten(
    invoer_gelijke_posten,
):
    v = genereer_voorbeeld_stapp(
        invoer_gelijke_posten, seed=2, variant="gelijke_posten"
    )
    massa = v["massa"]
    getr = v["getrokken"]
    for naam in ("A", "B"):
        totaal = massa[massa["id"].str.startswith(f"{naam}-")]["bedrag"].sum()
        getrokken = getr[getr["id"].str.startswith(f"{naam}-")]["bedrag"].sum()
        gevraagd = float(
            invoer_gelijke_posten.set_index("naam").loc[naam, "waarde_laag"]
        )
        real = v["steekproeven"].set_index("naam").loc[naam, "waarde_laag"]
        # De massa is wat Stapp krijgt: samen waarde_laag. Stapp geeft zelf
        # de som van de niet-getrokken posten door aan de evaluatie.
        assert totaal == pytest.approx(gevraagd, rel=0.001)
        assert real == pytest.approx(totaal - getrokken)
        assert real < gevraagd


def test_gelijke_posten_csv_rondt_foutbedrag_niet_af(invoer_gelijke_posten):
    invoer = invoer_gelijke_posten.assign(n_laag=[70, 60])
    v = genereer_voorbeeld_stapp(invoer, seed=2, variant="gelijke_posten")
    z = zipfile.ZipFile(io.BytesIO(maak_voorbeeld_zip(v)))
    assert not any(n.startswith("getrokken") for n in z.namelist())
    regels = z.read(
        [n for n in z.namelist() if n.startswith("massa_")][0]
    ).decode().splitlines()
    foutbedrag = regels[1].split(";")[2]
    assert len(foutbedrag.split(",")[1]) > 2


def test_gelijke_posten_hoogpost_en_interval(invoer_gelijke_posten):
    invoer = invoer_gelijke_posten.copy()
    invoer.loc[0, ["waarde_hoog", "fout_hoog"]] = [50_000.0, 100.0]
    with pytest.raises(ValueError, match="steekproefinterval"):
        genereer_voorbeeld_stapp(invoer, seed=1, variant="gelijke_posten")
    invoer.loc[0, "waarde_hoog"] = 500_000.0
    v = genereer_voorbeeld_stapp(invoer, seed=1, variant="gelijke_posten")
    rij = v["steekproeven"].set_index("naam").loc["A"]
    getr = v["getrokken"]
    getr = getr[getr["id"].str.startswith("A-0")]
    assert rij["waarde_hoog"] == pytest.approx(500_000.0 + getr["bedrag"].sum())
    assert rij["fout_hoog"] == pytest.approx(100.0 + getr["bedrag_fout"].sum())
    assert rij["n_laag"] <= 100


def test_gelijke_posten_getrokken_posten_vormen_het_hoogstratum(
    invoer_gelijke_posten,
):
    v = genereer_voorbeeld_stapp(invoer_gelijke_posten, seed=1, variant="gelijke_posten")
    for _, rij in v["steekproeven"].iterrows():
        getr = v["getrokken"]
        getr = getr[getr["id"].str.startswith(rij["naam"] + "-")]
        assert len(getr) == rij["n_laag"]
        assert rij["waarde_hoog"] == pytest.approx(getr["bedrag"].sum())
        assert rij["fout_hoog"] == pytest.approx(getr["bedrag_fout"].sum())


def test_gelijke_posten_aantal_in_massa_moet_groter_zijn_dan_n(
    invoer_gelijke_posten,
):
    aantallen = pd.DataFrame({
        "naam": ["A", "B"],
        "aantal_massa_laag": [100, 600],
        "aantal_massa_hoog": [0, 0],
    })
    with pytest.raises(ValueError, match="groter zijn dan n_laag"):
        genereer_voorbeeld_stapp(
            invoer_gelijke_posten, aantallen, variant="gelijke_posten"
        )


def test_zip_heeft_per_stratum_een_bestand(invoer):
    for variant in ("gespreid", "gelijk"):
        v = genereer_voorbeeld_stapp(invoer, seed=3, variant=variant)
        z = zipfile.ZipFile(io.BytesIO(maak_voorbeeld_zip(v)))
        voorvoegsels = list(v["strata"]["id_voorvoegsel"])
        assert len(voorvoegsels) >= 2
        for vv in voorvoegsels:
            massa = pd.read_csv(io.BytesIO(z.read(f"massa_{vv}.csv")), sep=";")
            assert massa["id"].str.startswith(f"{vv}-").all()
            assert f"getrokken_{vv}.csv" in z.namelist() or variant == "gelijk"
        totaal = sum(
            len(pd.read_csv(io.BytesIO(z.read(f"massa_{vv}.csv")), sep=";"))
            for vv in voorvoegsels
        )
        assert totaal == len(v["massa"])
