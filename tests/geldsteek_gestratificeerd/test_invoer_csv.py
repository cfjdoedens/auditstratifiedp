import pandas as pd
import pytest

from auditstat.geldsteek_gestratificeerd.invoer_csv import (
    KOLOMMEN,
    lees_strata_invoer_csv,
    maak_strata_invoer_csv,
)


def _eval_df():
    return pd.DataFrame({
        "naam": ["Subsidies", "Inkoop", ""],
        "waarde_laag": ["1.500.000,00", "250.000,50", ""],
        "n_laag": ["60", "30", ""],
        "k_laag": ["1,00", "0,00", ""],
        "ihr": ["H", "M", "H"],
        "ibr": ["H", "L", "H"],
        "car": ["H", "H", "H"],
        "waarde_hoog": ["0", "10.000,00", "0"],
        "fout_hoog": ["0", "500,00", "0"],
        "materialiteit": ["0,01", "\u20ac 75.000,00", "0,01"],
    })


def _proj_df():
    return pd.DataFrame({
        "naam": ["A", "B"],
        "waarde_laag": ["1.000.000,00", "500.000,00"],
        "n_laag": ["100", "50"],
        "n_tot_nu": ["40", "0"],
        "k_tot_nu": ["1,00", "0,00"],
        "p_rest": ["", "0,02"],
        "ihr": ["H", "H"],
        "ibr": ["H", "H"],
        "car": ["H", "H"],
        "waarde_hoog": ["0", "0"],
        "fout_hoog": ["0", "0"],
        "materialiteit": ["0,01", "0,01"],
    })


def test_ronde_evaluatie_is_identiek():
    df = _eval_df().iloc[:2].reset_index(drop=True)
    terug = lees_strata_invoer_csv(maak_strata_invoer_csv(df, "evaluatie"), "evaluatie")
    pd.testing.assert_frame_equal(terug, df)


def test_ronde_projectie_is_identiek():
    df = _proj_df()
    terug = lees_strata_invoer_csv(
        maak_strata_invoer_csv(df, "projectie").encode("utf-8-sig"), "projectie"
    )
    pd.testing.assert_frame_equal(terug, df)


def test_export_slaat_rijen_zonder_naam_over_en_laat_euroteken_weg():
    tekst = maak_strata_invoer_csv(_eval_df(), "evaluatie")
    regels = tekst.strip().split("\n")
    assert regels[0] == ";".join(KOLOMMEN["evaluatie"])
    assert len(regels) == 3
    assert "\u20ac" not in tekst
    assert regels[2].endswith(";75.000,00")


def test_optionele_kolommen_krijgen_standaardwaarden():
    df = lees_strata_invoer_csv(
        "naam;waarde_laag;n_laag;k_laag\nA;1000;50;0\n", "evaluatie"
    )
    rij = df.iloc[0]
    assert (rij["ihr"], rij["ibr"], rij["car"]) == ("H", "H", "H")
    assert rij["waarde_hoog"] == "0" and rij["materialiteit"] == "0,01"
    assert rij["waarde_laag"] == "1.000,00" and rij["n_laag"] == "50"


def test_komma_als_scheidingsteken_en_windows_regeleinden():
    inhoud = "naam,waarde_laag,n_laag,k_laag\r\nA,1000,50,0\r\n"
    assert len(lees_strata_invoer_csv(inhoud, "evaluatie")) == 1


@pytest.mark.parametrize(
    "inhoud, fragment",
    [
        ("naam;waarde_laag;n_laag\nA;1;1\n", "verplichte kolom"),
        ("naam;waarde_laag;n_laag;k_laag;rommel\nA;1;1;0;x\n", "onbekende kolom"),
        ("naam;waarde_laag;n_laag;k_laag\nA;1234.56;10;0\n", "geen geldig getal"),
        ("naam;waarde_laag;n_laag;k_laag\nA;100;10;11\n", "k_laag mag niet groter"),
        ("naam;waarde_laag;n_laag;k_laag\nA;100;10,5;0\n", "geheel getal"),
        ("naam;waarde_laag;n_laag;k_laag\nA;-1;10;0\n", "geen geldig getal"),
        ("naam;waarde_laag;n_laag;k_laag\nA;1;1;0\nA;1;1;0\n", "komt al voor"),
        ("naam;waarde_laag;n_laag;k_laag\n;1;1;0\n", "naam ontbreekt"),
        ("naam;waarde_laag;n_laag;k_laag;ihr\nA;1;1;0;X\n", "ongeldig"),
        (
            "naam;waarde_laag;n_laag;k_laag;materialiteit\nA;1;1;0;0\n",
            "groter zijn dan 0",
        ),
        (
            "naam;waarde_laag;n_laag;k_laag;waarde_hoog;fout_hoog\nA;1;1;0;5;6\n",
            "fout_hoog mag niet",
        ),
        ("naam;waarde_laag;n_laag;k_laag\nA;1;1\n", "velden, verwacht 4"),
        ("naam;waarde_laag;n_laag;k_laag\n", "geen strata"),
        ("", "leeg"),
    ],
)
def test_ongeldige_evaluatie_invoer(inhoud, fragment):
    with pytest.raises(ValueError, match=fragment):
        lees_strata_invoer_csv(inhoud, "evaluatie")


def test_foutmelding_bevat_regelnummer_en_alle_fouten():
    inhoud = "naam;waarde_laag;n_laag;k_laag\nA;x;10;0\nB;1;10;20\n"
    with pytest.raises(ValueError) as e:
        lees_strata_invoer_csv(inhoud, "evaluatie")
    tekst = str(e.value)
    assert "Regel 2" in tekst and "Regel 3" in tekst


@pytest.mark.parametrize(
    "rij, fragment",
    [
        ("A;100;10;11;1", "n_tot_nu mag niet groter"),
        ("A;100;10;5;6", "k_tot_nu mag niet groter"),
        ("A;100;10;0;0", "p_rest is verplicht"),
        ("A;100;10;5;1;2", "tussen 0 en 1"),
    ],
)
def test_ongeldige_projectie_invoer(rij, fragment):
    kop = "naam;waarde_laag;n_laag;n_tot_nu;k_tot_nu;p_rest"
    # Kolomvolgorde: naam;waarde_laag;n_laag;n_tot_nu;k_tot_nu;p_rest
    delen = rij.split(";")
    if len(delen) == 5:
        delen.append("")
    with pytest.raises(ValueError, match=fragment):
        lees_strata_invoer_csv(kop + "\n" + ";".join(delen) + "\n", "projectie")


def test_materialiteit_boven_een_is_een_bedrag():
    df = lees_strata_invoer_csv(
        "naam;waarde_laag;n_laag;k_laag;materialiteit\nA;1000;50;0;75000\n", "evaluatie"
    )
    assert df.iloc[0]["materialiteit"] == "\u20ac 75.000,00"


def test_ingelezen_tabel_is_rekenbaar():
    from auditstat.geldsteek_gestratificeerd import evalueer_geldsteek_gestratificeerd

    df = lees_strata_invoer_csv(
        maak_strata_invoer_csv(_eval_df(), "evaluatie"), "evaluatie"
    )
    num = df.copy()
    for k in ("waarde_laag", "n_laag", "k_laag", "waarde_hoog", "fout_hoog"):
        num[k] = (
            num[k].str.replace(".", "", regex=False).str.replace(",", ".").astype(float)
        )
    num["materialiteit"] = [0.01, 0.01]
    res = evalueer_geldsteek_gestratificeerd(num)
    assert res["max_fout_convolutie_geld"] > 0


def test_ongeldige_modus():
    with pytest.raises(ValueError, match="modus"):
        maak_strata_invoer_csv(_eval_df(), "plan")
