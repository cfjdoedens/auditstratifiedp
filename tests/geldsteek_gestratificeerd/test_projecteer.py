import numpy as np
import pandas as pd
import pytest

from auditstat.geldsteek_gestratificeerd import (
    evalueer_geldsteek_gestratificeerd,
    projecteer_geldsteek_gestratificeerd,
)

GRAN = 20_000
MAT = 1.2e6


@pytest.fixture
def df():
    return pd.DataFrame({
        "naam": ["A", "B", "C"],
        "waarde_laag": [4e7, 1.5e7, 5e6],
        "n_laag": [400, 300, 150],
        "n_tot_nu": [100, 100, 50],
        "k_tot_nu": [1, 0, 0],
    })


def _maxfout(df, k_laag):
    t = df[["naam", "waarde_laag", "n_laag"]].copy()
    t["k_laag"] = k_laag
    return evalueer_geldsteek_gestratificeerd(t, granulariteit=GRAN, vergelijk=False)[
        "max_fout_convolutie_geld"
    ]


def _project(df, **kw):
    return projecteer_geldsteek_gestratificeerd(
        df, granulariteit=GRAN, materialiteit_geld=MAT, **kw
    )


def test_scenarios_zijn_geordend_en_verwacht_volgt_de_formule(df):
    res = _project(df)
    s = res["strata"]
    verwacht = df["k_tot_nu"] * df["n_laag"] / df["n_tot_nu"]
    assert np.allclose(s["k_verwacht"], verwacht)
    assert np.allclose(s["k_optimistisch"], df["k_tot_nu"])
    assert (s["k_optimistisch"] <= s["k_verwacht"]).all()
    m = res["samenvatting"]["max_fout_geld"].to_numpy()
    assert m[0] <= m[1] <= m[2]


def test_max_extra_k_komt_overeen_met_brute_force(df):
    res = _project(df)
    verwacht = res["strata"]["k_verwacht"].to_numpy()
    for i in range(len(df)):
        m = int(res["strata"]["n_rest"].iloc[i])
        toelaatbaar = []
        for x in range(m + 1):
            k = verwacht.copy()
            k[i] = df["k_tot_nu"].iloc[i] + x
            toelaatbaar.append(_maxfout(df, k) <= MAT)
        grootste = max(x for x, ok in enumerate(toelaatbaar) if ok)
        assert res["strata"]["max_extra_k"].iloc[i] == grootste


def test_reeds_overschreden_geeft_na(df):
    res = projecteer_geldsteek_gestratificeerd(
        df, granulariteit=GRAN, materialiteit_geld=1.0e5
    )
    assert res["strata"]["max_extra_k"].isna().all()
    assert res["samenvatting"]["overschreden"].all()


def test_niets_meer_te_beoordelen_geeft_alle_scenarios_gelijk(df):
    klaar = df.assign(n_tot_nu=df["n_laag"], k_tot_nu=[2, 1, 0])
    res = _project(klaar)
    assert (res["strata"]["n_rest"] == 0).all()
    assert res["samenvatting"]["max_fout_geld"].nunique() == 1


def test_p_rest_kolom_overschrijft_waargenomen_fractie(df):
    res = _project(df.assign(p_rest=0.05))
    extra = res["strata"]["k_verwacht"] - df["k_tot_nu"]
    assert np.allclose(extra, (df["n_laag"] - df["n_tot_nu"]) * 0.05)


def test_p_rest_kolom_per_stratum_met_terugval_op_waargenomen_fractie(df):
    met_kolom = df.assign(p_rest=[0.0, np.nan, 0.10])
    res = _project(met_kolom)
    s = res["strata"]
    assert np.allclose(s["p_rest"], [0.0, 0.0, 0.10])
    extra = s["k_verwacht"] - df["k_tot_nu"]
    assert np.allclose(extra, s["n_rest"] * s["p_rest"])


def test_p_rest_kolom_lost_nog_niets_beoordeeld_op(df):
    leeg = df.assign(
        n_tot_nu=[0, 100, 50], k_tot_nu=[0, 0, 0], p_rest=[0.01, np.nan, np.nan]
    )
    assert len(_project(leeg)["strata"]) == 3
    with pytest.raises(ValueError, match="p_rest"):
        _project(leeg.assign(p_rest=np.nan))


def test_p_rest_kolom_ongeldig(df):
    with pytest.raises(ValueError, match="p_rest"):
        _project(df.assign(p_rest=[0.1, 1.5, 0.0]))
    with pytest.raises(ValueError, match="p_rest"):
        _project(df.assign(p_rest=["a", "b", "c"]))


def test_p_rest_kolom_met_alleen_none_telt_als_leeg(df):
    met_none = _project(df.assign(p_rest=[None, None, None]))["strata"]
    zonder = _project(df)["strata"]
    assert list(met_none["p_rest"]) == list(zonder["p_rest"])


def test_pessimistisch_hogere_zekerheid_geeft_grotere_grens(df):
    laag = _project(df, pessimistisch_zekerheid=0.5)
    hoog = _project(df, pessimistisch_zekerheid=0.95)
    assert hoog["verschuiving_populatie"] > laag["verschuiving_populatie"]
    sam = lambda r: r["samenvatting"].set_index("scenario")["max_fout_geld"]  # noqa: E731
    assert sam(hoog)["pessimistisch"] > sam(laag)["pessimistisch"]


def test_pessimistisch_is_verschoven_extrapolatie_met_beta_spreiding(df):
    from auditstat.geldsteek_gestratificeerd.evalueer_geldsteek_gestratificeerd import (  # noqa: E501
        evalueer_geldsteek_gestratificeerd as ev,
    )

    res = _project(df, pessimistisch_zekerheid=0.65)
    t = df[["naam", "waarde_laag", "n_tot_nu", "k_tot_nu"]].rename(
        columns={"n_tot_nu": "n_laag", "k_tot_nu": "k_laag"}
    )
    nu = ev(t, model="binomiaal", zekerheid=0.65, granulariteit=GRAN, vergelijk=False)
    delta = (
        nu["max_fout_convolutie_geld"] - nu["gemiddelde_fout_convolutie_geld"]
    )
    assert res["verschuiving_populatie"] == pytest.approx(delta)
    assert 0 < res["aandeel_rest"] < 1
    delta = res["verschuiving_pessimistisch"]
    assert delta == pytest.approx(res["verschuiving_populatie"] * res["aandeel_rest"])
    ext = ev(
        df.assign(k_laag=res["strata"]["k_verwacht"])[
            ["naam", "waarde_laag", "n_laag", "k_laag"]
        ],
        model="binomiaal",
        granulariteit=GRAN,
        vergelijk=False,
    )
    pess = res["evaluaties"]["pessimistisch"]
    assert pess["max_fout_convolutie_geld"] == pytest.approx(
        ext["max_fout_convolutie_geld"] + delta
    )
    assert pess["kanskromme"]["x"][0] == pytest.approx(
        ext["kanskromme"]["x"][0] + delta / ext["populatie_totaal"]
    )


def test_pessimistisch_gebruikt_altijd_de_beta_spreiding(df):
    bin_ = _project(df)["evaluaties"]["pessimistisch"]["max_fout_convolutie_geld"]
    poi = _project(df, model="poisson")["evaluaties"]["pessimistisch"]
    assert poi["max_fout_convolutie_geld"] == pytest.approx(bin_)


def test_poisson_werkt(df):
    res = _project(df, model="poisson")
    assert len(res["samenvatting"]) == 3


def test_nog_niets_beoordeeld_vereist_p_rest(df):
    leeg = df.assign(n_tot_nu=[0, 100, 50], k_tot_nu=[0, 0, 0])
    with pytest.raises(ValueError, match="p_rest"):
        _project(leeg)
    assert len(_project(leeg.assign(p_rest=0.01))["strata"]) == 3


@pytest.mark.parametrize(
    "wijziging, fragment",
    [
        ({"n_tot_nu": [500, 100, 50]}, "groter dan `n_laag`"),
        ({"k_tot_nu": [101, 0, 0]}, "groter dan `n_tot_nu`"),
        ({"n_tot_nu": [100.5, 100, 50]}, "geheel"),
        ({"k_tot_nu": [-1, 0, 0]}, "negatief"),
    ],
)
def test_ongeldige_invoer(df, wijziging, fragment):
    with pytest.raises(ValueError, match=fragment):
        _project(df.assign(**wijziging))


def test_ontbrekende_kolom_en_types(df):
    with pytest.raises(ValueError, match="n_tot_nu"):
        _project(df.drop(columns="n_tot_nu"))
    with pytest.raises(TypeError):
        projecteer_geldsteek_gestratificeerd([1, 2, 3])
    with pytest.raises(ValueError, match="pessimistisch_zekerheid"):
        _project(df, pessimistisch_zekerheid=1.0)


def test_poisson_zonder_beoordeelde_posten_geeft_geen_nan():
    d = pd.DataFrame(
        {
            "naam": ["A"],
            "waarde_laag": [1e6],
            "n_laag": [500],
            "n_tot_nu": [0],
            "k_tot_nu": [0.0],
            "p_rest": [0.01],
        }
    )
    res = projecteer_geldsteek_gestratificeerd(d, model="poisson")
    sam = res["samenvatting"].set_index("scenario")["max_fout_geld"]
    assert sam["pessimistisch"] >= sam["verwacht"] >= sam["optimistisch"]


def test_scenario_label_namen():
    from auditstat.geldsteek_gestratificeerd.projecteer_geldsteek_gestratificeerd import (
        scenario_label,
    )

    assert scenario_label("optimistisch", 0.8).startswith("geen verdere fouten")
    assert scenario_label("verwacht", 0.8).startswith("extrapolatie")
    assert "65%-grens" in scenario_label("pessimistisch", 0.65)
    assert "90%-grens" in scenario_label("pessimistisch", 0.9)
    with pytest.raises(ValueError):
        scenario_label("onbekend", 0.8)


def test_aandeel_rest_is_bij_een_stratum_n_rest_over_n_laag(df):
    een = df.iloc[:1]
    res = _project(een)
    assert res["aandeel_rest"] == pytest.approx(300 / 400)


def test_kanskromme_toont_materialiteitslijn():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from auditstat.geldsteek_gestratificeerd.plot_kanskromme import plot_kanskromme

    steekproeven = pd.DataFrame({
        "naam": ["A"],
        "waarde_laag": [1_000_000.0],
        "n_laag": [100],
        "n_tot_nu": [50],
        "k_tot_nu": [1],
    })
    res = projecteer_geldsteek_gestratificeerd(steekproeven)
    mat = res["materialiteit_geld"]
    zonder = plot_kanskromme(res["evaluaties"]["verwacht"], toon_waarden=True)
    met = plot_kanskromme(
        res["evaluaties"]["verwacht"], toon_waarden=True, materialiteit_geld=mat
    )
    try:
        lijnen_zonder = len(zonder.axes[0].lines)
        lijnen_met = met.axes[0].lines
        assert len(lijnen_met) == lijnen_zonder + 1
        assert any(abs(lijn.get_xdata()[0] - mat) < 1e-6 for lijn in lijnen_met)
        assert any("materialiteit" in t.get_text() for t in met.axes[0].texts)
    finally:
        plt.close(zonder)
        plt.close(met)
