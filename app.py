import contextlib
import inspect
import io
import math
import re
import sys
import threading
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure


# Alle sessies draaien als threads in hetzelfde proces en delen sys.modules.
# Zonder slot kan de ene sessie een module uit sys.modules halen terwijl een
# andere hem laadt (KeyError: 'auditstat...'). Het slot staat in
# st.cache_resource, omdat dit script per sessie opnieuw wordt uitgevoerd.
@st.cache_resource(show_spinner=False)
def _import_slot() -> threading.Lock:
    return threading.Lock()


# De mathtext-parser van matplotlib heeft interne toestand en is niet
# thread-veilig. Sessies draaien als threads in één proces; tekenen twee
# sessies tegelijk een figuur met mathtext (ook tick-labels als 10^3 op een
# log-as), dan geeft dat "ParseException: exception raised in parse action" of
# "pop from empty list". Een slot rond Parser.parse voorkomt dat; het wordt één
# keer per proces aangebracht.
@st.cache_resource(show_spinner=False)
def _maak_mathtext_threadveilig() -> bool:
    try:
        from matplotlib import _mathtext

        parser = _mathtext.Parser
        if getattr(parser.parse, "_auditstat_slot", False):
            return True
        slot = threading.RLock()
        oorspronkelijk = parser.parse

        def parse_met_slot(self, *args, **kwargs):
            with slot:
                return oorspronkelijk(self, *args, **kwargs)

        parse_met_slot._auditstat_slot = True  # type: ignore[attr-defined]
        parser.parse = parse_met_slot
        return True
    except Exception:
        return False


_maak_mathtext_threadveilig()


# Een langlopend proces (bijv. Streamlit Cloud na een nieuwe push) kan oudere
# versies van de auditstat-modules in het geheugen houden dan deze app
# verwacht, wat een ImportError geeft. Bij een eerste mislukking worden de
# auditstat-modules uit het geheugen gehaald en opnieuw geladen; lukt het dan
# nog niet, dan volgt een duidelijke herstartmelding.
with _import_slot():
    for _poging in (1, 2):
        try:
            from auditstat._formatting import (  # pyrefly: ignore[missing-import]
                parse_nl,
            )
            from auditstat.geldsteek_gestratificeerd.evalueer_geldsteek_gestratificeerd import (  # pyrefly: ignore[missing-import]
                evalueer_geldsteek_gestratificeerd,
            )
            from auditstat.geldsteek_gestratificeerd.invoer_csv import (  # pyrefly: ignore[missing-import]
                lees_strata_invoer_csv,
                maak_strata_invoer_csv,
            )
            from auditstat.geldsteek_gestratificeerd.plan_geldsteek_gestratificeerd import (  # pyrefly: ignore[missing-import]
                plan_geldsteek_gestratificeerd_basis,
                vind_beste_strata_groep,
            )
            from auditstat.geldsteek_gestratificeerd.plot_kanskromme import (  # pyrefly: ignore[missing-import]
                plot_kanskromme,
            )
            from auditstat.geldsteek_gestratificeerd.projecteer_geldsteek_gestratificeerd import (  # pyrefly: ignore[missing-import]
                projecteer_geldsteek_gestratificeerd,
                scenario_label,
            )
            from auditstat.geldsteek_gestratificeerd.schema_stapp import (  # pyrefly: ignore[missing-import]
                teken_vergelijking_stapp,
                teken_werkverdeling_stapp,
            )
            from auditstat.geldsteek_gestratificeerd.utils import (  # pyrefly: ignore[missing-import]
                foutloze_posten_equivalent,
                haro_nog_nodige_zekerheid,
            )
            from auditstat.geldsteek_gestratificeerd.voorbeeld_stapp import (  # pyrefly: ignore[missing-import]
                MAX_VOORBEELDEN,
                genereer_voorbeeld_stapp,
                genereer_voorbeeldreeks,
                maak_invoertabel_uit_parameters,
                maak_parametertabel_willekeurig,
                maak_voorbeeld_zip,
                standaard_aantallen,
            )
            from auditstat.lokaal_bestanden import (  # pyrefly: ignore[missing-import]
                dialoog_beschikbaar,
                is_lokaal_verzoek,
                kies_bestand_dialoog,
                kies_opslaan_dialoog,
                lees_lokaal_bestand,
                schrijf_lokaal_bestand,
            )
            from auditstat.postensteek.evalueer_postensteek import (  # pyrefly: ignore[missing-import]
                evalueer_postensteek,
                plot_evalueer_postensteek,
            )
            from auditstat.sso.evalueer_SSO_klant_exact import (  # pyrefly: ignore[missing-import]
                evalueer_SSO_klant_exact,
                schat_rekentijd_exact,
            )
            from auditstat.sso.evalueer_SSO_klant_gestratificeerd import (  # pyrefly: ignore[missing-import]
                evalueer_SSO_klant_gestratificeerd,
            )
            from auditstat.sso.evalueer_SSO_totaal import (  # pyrefly: ignore[missing-import]
                HELE_SSO_NAAM,
                KLANTEN_SAMEN_NAAM,
                evalueer_SSO_totaal,
                is_gereserveerde_klantnaam,
                klanten_samen,
            )
            from auditstat.sso.invoer_csv import (  # pyrefly: ignore[missing-import]
                lees_sso_invoer_csv,
                maak_sso_invoer_csv,
            )
            from auditstat.sso.plot_postgroottes import (  # pyrefly: ignore[missing-import]
                kenmerken_empirisch,
                kenmerken_gamma,
                plot_histogram_postgroottes,
                simuleer_gamma_posten,
            )
            from auditstat.sso.postenbestand import (  # pyrefly: ignore[missing-import]
                MAX_BYTES,
                MAX_BYTES_LOKAAL,
                MAX_BYTES_SSO,
                MAX_POSTEN,
                MAX_POSTEN_LOKAAL,
                MAX_POSTEN_SSO,
                POSTEN_KOLOMMEN,
                lees_postenbestand,
                maak_voorbeeld_postenbestand,
                maak_voorbeeld_sso_postenbestand,
                posten_boven_interval,
                postenbestand_csv,
                postgroottes_per_type_post,
                totalen_per_type_post,
                variatiecoefficient,
            )
            from auditstat.sso.schema_figuren import (  # pyrefly: ignore[missing-import]
                THEORIE_FIGUREN,
            )
            from auditstat.sso.theorie_qmd import (  # pyrefly: ignore[missing-import]
                Rekenblok,
                lees_theorie_qmd,
            )

            try:
                from auditstat.sso.rapport_pdf import (  # pyrefly: ignore[missing-import]
                    maak_sso_rapport_pdf,
                )
            except ImportError as _fout:
                # reportlab is optioneel: pip install auditstat[pdf]. Een andere
                # ImportError (bijv. een verouderde module) mag niet worden
                # verborgen en gaat naar de herstartlogica hieronder.
                if (_fout.name or "").split(".")[0] != "reportlab":
                    raise
                maak_sso_rapport_pdf = None
            try:
                from auditstat.geldsteek_gestratificeerd.rapport_plan_pdf import (  # pyrefly: ignore[missing-import]
                    maak_plan_rapport_pdf,
                )
            except ImportError as _fout:
                if (_fout.name or "").split(".")[0] != "reportlab":
                    raise
                maak_plan_rapport_pdf = None
            try:
                from auditstat.geldsteek_gestratificeerd.rapport_projectie_pdf import (  # pyrefly: ignore[missing-import]
                    maak_projectie_rapport_pdf,
                )
            except ImportError as _fout:
                if (_fout.name or "").split(".")[0] != "reportlab":
                    raise
                maak_projectie_rapport_pdf = None
            try:
                from auditstat.geldsteek_gestratificeerd.rapport_evaluatie_pdf import (  # pyrefly: ignore[missing-import]
                    maak_evaluatie_rapport_pdf,
                )
            except ImportError as _fout:
                if (_fout.name or "").split(".")[0] != "reportlab":
                    raise
                maak_evaluatie_rapport_pdf = None
            try:
                from auditstat.postensteek.rapport_postensteek_pdf import (  # pyrefly: ignore[missing-import]
                    maak_postensteek_rapport_pdf,
                )
            except ImportError as _fout:
                if (_fout.name or "").split(".")[0] != "reportlab":
                    raise
                maak_postensteek_rapport_pdf = None
            break
        except ImportError as _fout:
            if _poging == 2:
                st.set_page_config(page_title="auditstat", layout="wide")
                st.error(
                    "De app kan een deel van het auditstat-pakket niet laden, "
                    "waarschijnlijk omdat het draaiende proces nog een oudere "
                    "versie van het pakket in het geheugen heeft. Herstart de "
                    "app (lokaal: stop en start Streamlit opnieuw; op Streamlit "
                    "Cloud: Manage app \u2192 Reboot app) en probeer het opnieuw."
                )
                st.caption(f"Technische melding: {_fout}")
                st.stop()
            for _naam in [
                m for m in sys.modules if m == "auditstat" or m.startswith("auditstat.")
            ]:
                del sys.modules[_naam]

# Configureer de pagina lay-out en titel van de Streamlit webapplicatie.
st.set_page_config(page_title="auditstat", layout="wide")

# Definieer de risicocategorieën en de bijbehorende gebruikerslabels voor de selectievelden.
RISK_OPTIES = ["H", "M", "L"]

# Maximale massa bij de hypergeometrische verdeling (aantal roosterpunten = massa + 1).
ENKEL_OVERSTAP_MASSA = 100_000
RISK_LABELS = {"H": "hoog (H)", "M": "midden (M)", "L": "laag (L)"}

# Bereid een leeg sjabloon-dataframe voor om de invoertabel voor de evaluatie te initialiseren.
LEGE_EVAL_DF = pd.DataFrame({
    "naam": [""] * 8,
    "waarde_laag": [""] * 8,
    "n_laag": [""] * 8,
    "k_laag": [""] * 8,
    "ihr": ["H"] * 8,
    "ibr": ["H"] * 8,
    "car": ["H"] * 8,
    "waarde_hoog": ["0"] * 8,
    "fout_hoog": ["0"] * 8,
    "materialiteit": ["0,01"] * 8,
})

# Leeg sjabloon voor de invoertabel van de geprojecteerde eindevaluatie.
LEGE_PROJ_DF = pd.DataFrame({
    "naam": [""] * 8,
    "waarde_laag": [""] * 8,
    "n_laag": [""] * 8,
    "n_tot_nu": [""] * 8,
    "k_tot_nu": [""] * 8,
    "p_rest": [""] * 8,
    "ihr": ["H"] * 8,
    "ibr": ["H"] * 8,
    "car": ["H"] * 8,
    "waarde_hoog": ["0"] * 8,
    "fout_hoog": ["0"] * 8,
    "materialiteit": ["0,01"] * 8,
})

# Bereid een leeg sjabloon-dataframe voor om de invoertabel voor de planning te initialiseren.
LEGE_PLAN_DF = pd.DataFrame({
    "naam": [""] * 8,
    "waarde_laag": [""] * 8,
    "verwachte_foutfractie": ["0,001"] * 8,
    "ihr": ["H"] * 8,
    "ibr": ["H"] * 8,
    "car": ["H"] * 8,
    "kosten": ["1,0"] * 8,
    "waarde_hoog": ["0"] * 8,
    "fout_hoog": ["0"] * 8,
    "materialiteit": ["0,01"] * 8,
    "n_laag": [None] * 8,
    "n_laag_extra": [None] * 8,
    "n_laag_tot": [None] * 8,
})

# Bereid lege sjabloon-dataframes voor om de invoertabellen voor de
# gestratificeerde SSO-evaluatie te initialiseren. De SSO-brede typen posten
# (n, k, risico-inschatting, materialiteit) worden één keer ingevuld en
# gelden voor alle klanten; de klantentabel koppelt daar per klant alleen
# nog N_klant en waarde_laag aan (lang/tidy-formaat: één rij per
# klant×type-post-combinatie).
LEGE_SSO_TYPEN_POSTEN_DF = pd.DataFrame({
    "naam": ["Emolumenten", "Inkoopfacturen"],
    "n": ["120", "80"],
    "k": ["1", "3"],
    "ihr": ["H", "H"],
    "ibr": ["H", "H"],
    "car": ["H", "H"],
    "materialiteit": ["0,01", "0,01"],
    "cv": ["0,00", "0,00"],
})

LEGE_SSO_KLANTEN_DF = pd.DataFrame({
    "klant": ["Klant A", "Klant A", "Klant B", "Klant B"],
    "type_post": ["Emolumenten", "Inkoopfacturen", "Emolumenten", "Inkoopfacturen"],
    "N_klant": ["1.800", "1.200", "1.200", "800"],
    "waarde_laag": ["900.000,00", "600.000,00", "600.000,00", "400.000,00"],
})

# Vereenvoudigde klantentabel (stap 5.2 in de geleide flow): alleen gebruikt
# als de gebruiker ervoor kiest om géén onderscheid te maken naar typen
# posten. De voorbeeldcijfers tellen bewust op tot de voorbeeldtotalen van
# LEGE_SSO_TOTALEN hieronder, én tot de som van LEGE_SSO_KLANTEN_DF per
# klant, zodat de consistentiechecks bij de voorbeelddata al kloppen.
LEGE_SSO_KLANTEN_TOTAAL_DF = pd.DataFrame({
    "klant": ["Klant A", "Klant B"],
    "N_klant": ["3.000", "2.000"],
    "waarde_laag": ["1.500.000,00", "1.000.000,00"],
})

# Voorbeeldwaarden voor de SSO-brede totalen (stap 5.1). Som van n/k over de
# typen posten in LEGE_SSO_TYPEN_POSTEN_DF komt hiermee overeen (120+80=200,
# 1+3=4), evenals de som van N_klant/waarde_laag in LEGE_SSO_KLANTEN_TOTAAL_DF
# (3.000+2.000=5.000, 1.500.000+1.000.000=2.500.000).
SSO_TOTAAL_VOORBEELD = {
    "n": "200",
    "k": "4",
    "N_totaal": "5.000",
    "massa": "2.500.000,00",
    "materialiteit": "0,01",
    "cv": "0,00",
}

# Initialiseer de sessiestatus met standaardwaarden voor de plannings- en evaluatieberekening.
for key, standaard in {
    "plan_tabel": LEGE_PLAN_DF.copy(),
    "plan_berekening_actief": False,
    "plan_strata": None,
    "plan_iteratie": 0,
    "plan_huidige_fout": 1.0,
    "plan_reken_mat": 0.0,
    "plan_status": "Systeem is gereed voor berekening.",
    "plan_conf": 0.95,
    "plan_model": "binomiaal",
    "plan_granulariteit": 10000,
    "plan_vertraging": 0.3,
    "eval_df_saved": LEGE_EVAL_DF.copy(),
    "eval_subtab_index": 0,
    "eval_res": None,
    "eval_error": None,
    "eval_rapport_instellingen": None,
    "eval_rapport_pdf": None,
    "eval_tabel_key": 0,
    "eval_csv_upload_key": 0,
    "stapp_voorbeeld": None,
    "stapp3_tabel": None,
    "stapp3_zip": None,
    "proj_csv_upload_key": 0,
    "proj_df_saved": LEGE_PROJ_DF.copy(),
    "proj_subtab_index": 0,
    "proj_res": None,
    "proj_rapport_invoer": None,
    "proj_rapport_pdf": None,
    "proj_error": None,
    "proj_tabel_key": 0,
    "plan_error": None,
    "plan_tabel_key": 0,
    "plan_rapport": None,
    "plan_rapport_pdf": None,
    "sso_typen_posten_tabel": LEGE_SSO_TYPEN_POSTEN_DF.copy(),
    "sso_typen_posten_tabel_key": 0,
    "sso_voorbeeld_status": {
        blok: "voorbeeld" for blok in ("totalen", "klanten", "typen", "klantentypen")
    },
    "sso_klanten_tabel": LEGE_SSO_KLANTEN_DF.copy(),
    "sso_klanten_tabel_key": 0,
    "sso_klanten_totaal_tabel": LEGE_SSO_KLANTEN_TOTAAL_DF.copy(),
    "sso_klanten_totaal_tabel_key": 0,
    "sso_csv_upload_key": 0,
    "sso_niveau3_posten": None,
    "sso_niveau3_naam": None,
    "sso_niveau3_fout": None,
    "sso_postgroottes": "variabel",
    "sso_totaal_cv_text": SSO_TOTAAL_VOORBEELD["cv"],
    "sso_postenbestand": None,
    "sso_postenbestand_naam": None,
    "sso_postenbestand_fout": None,
    "sso_rapport_invoer": None,
    "sso_rapport_pdf": None,
    "sso_rapport_methode": False,
    "sso_zekerheid_text": "0,95",
    "sso_totaal_n_text": SSO_TOTAAL_VOORBEELD["n"],
    "sso_totaal_k_text": SSO_TOTAAL_VOORBEELD["k"],
    "sso_totaal_N_text": SSO_TOTAAL_VOORBEELD["N_totaal"],
    "sso_totaal_massa_text": SSO_TOTAAL_VOORBEELD["massa"],
    "sso_totaal_materialiteit_text": SSO_TOTAAL_VOORBEELD["materialiteit"],
    "sso_klanten_res": {},
    "sso_klanten_waarschuwingen": {},
    "sso_totaal_res": None,
    "sso_interval_waarschuwingen": [],
    "sso_error": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = standaard


_GERESERVEERDE_KLANTNAAM_FOUT = (
    f'De naam "{HELE_SSO_NAAM}" is gereserveerd voor de evaluatie van de hele '
    "SSO en mag niet als naam van een klant worden gebruikt."
)


def _nl(getal: float, decimalen: int = 4) -> str:
    """Formatteer een getal met Nederlandse notatie (komma als decimaalteken)."""
    if getal is None or pd.isna(getal):
        return ""
    fmt = f"{getal:,.{decimalen}f}"
    return fmt.replace(",", "X").replace(".", ",").replace("X", ".")


_parse_nl = parse_nl


# Sleutel voor "alle posten samen" in het postenbestand van de hele SSO.
_ALLE_POSTEN = "\x00alle posten"


def _lees_cv(ruw, label: str, fouten: list) -> float:
    """CV-cel als getal >= 0; leeg is 0, een ongeldige waarde geeft een fout."""
    if ruw is None or (not isinstance(ruw, str) and pd.isna(ruw)):
        return 0.0
    tekst = str(ruw).strip()
    if tekst == "":
        return 0.0
    waarde = _parse_nl(tekst)
    if waarde is None or waarde < 0:
        fouten.append(
            f"{label}: veld 'cv' (\"{tekst}\") is geen geldig getal van minstens 0."
        )
        return 0.0
    return waarde


def _voorbeeld_interval():
    """Steekproefinterval J = massa / n uit de SSO-totalen (None als onbekend).

    Voorbeeldposten blijven hieronder, zoals in een geldsteekproef waarin
    grotere posten in het hoogstratum zitten.
    """
    massa = _parse_nl(st.session_state.sso_totaal_massa_text)
    n = _parse_nl(st.session_state.sso_totaal_n_text)
    if massa is None or n is None or massa <= 0 or n <= 0:
        return None
    return massa / n


def _met_interval(maak, *args, **kwargs):
    """Roept een generator van voorbeeldposten aan met maximum J = massa / n.

    Is J zo klein dat dit niet lukt (``ValueError``), dan vervalt het maximum.
    """
    try:
        return maak(*args, maximum=_voorbeeld_interval(), **kwargs)
    except ValueError:
        return maak(*args, **kwargs)


def _toon_postgroottes_weergaven(waarden, gesimuleerd: bool) -> None:
    """Histogram (log-schaal) van de postbedragen."""
    fig = plot_histogram_postgroottes(waarden, compact=True)
    st.pyplot(fig)
    plt.close(fig)
    bron = (
        "gesimuleerde posten (5.000 trekkingen uit het Gamma-model, vaste "
        "seed, afgerond op centen; posten kleiner dan 1,5 cent zijn 1 cent)"
        if gesimuleerd
        else "alle posten in het bestand"
    )
    st.caption(
        f"Histogram van de postbedragen op basis van {bron}: het aandeel "
        "posten per bedragklasse, met een logaritmische bedragenas."
    )


def _toon_postgroottes_per_type(groepen: dict, gesimuleerd: bool) -> None:
    """Histogram (log-schaal) met alle typen posten in één figuur."""
    fig = plot_histogram_postgroottes(groepen, compact=True)
    st.pyplot(fig)
    plt.close(fig)
    bron = (
        "gesimuleerde posten (Gamma-model met de CV per type post en als "
        "gemiddelde de totale waarde / aantal posten van dat type bij de "
        "klanten, of anders het SSO-gemiddelde)"
        if gesimuleerd
        else "de posten uit het bestand per type post"
    )
    st.caption(f"Histogram per type post, op basis van {bron}.")


def _cv_voor_rapport(naam, cv_ruw, postgroottes: str, niveau3_cv: dict) -> str:
    """CV zoals gebruikt in de berekening, als NL-tekst voor het rapport."""
    if postgroottes == "homogeen":
        return "0,00"
    if postgroottes == "postenbestand":
        return _nl(niveau3_cv[naam], 2) if naam in niveau3_cv else ""
    return "" if cv_ruw is None or pd.isna(cv_ruw) else str(cv_ruw)


def _parse_nl_kolom(series: pd.Series) -> pd.Series:
    """Pas de Nederlandstalige parsing toe op een pandas Series kolom."""
    return series.apply(_parse_nl)


def _format_nl_auto(waarde, min_decimalen: int = 0) -> str:
    """Herformatteer een getalswaarde automatisch naar de Nederlandse notatie."""
    getal = _parse_nl(waarde)
    if getal is None:
        return ""
    tekst = str(waarde).strip()
    if "," in tekst:
        decimalen = max(len(tekst.split(",")[1]), min_decimalen)
    else:
        decimalen = 0
    return _nl(getal, decimalen)


def _sso_ongeveer_gelijk(
    a: float | None, b: float | None, rel_tol: float = 1e-6
) -> bool:
    """Vergelijk twee sommen met een kleine tolerantie (afrondingsverschillen)."""
    if a is None or b is None:
        return (
            True  # Onvergelijkbaar (ontbrekende/onparseerbare waarde) -> geen melding.
        )
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-6)


def on_eval_tabel_change():
    """Verwerk wijzigingen in de evaluatietabel, inclusief harde rollback bij foute invoer."""
    state = st.session_state[f"eval_tabel_{st.session_state.eval_tabel_key}"]
    df = st.session_state.eval_df_saved.copy()
    oude_df = (
        st.session_state.eval_df_saved.copy()
    )  # De ongewijzigde staat als veilige haven

    weggepoetste_fouten = []

    # 1. Pas directe bewerkingen op bestaande rijen toe als ruwe tekst.
    for row_idx_raw, changes in state.get("edited_rows", {}).items():
        row_idx = int(row_idx_raw)
        if row_idx < len(df):
            for col, val in changes.items():
                # Vertaal een leeggemaakte cel (None) direct naar een lege string.
                df.at[row_idx, col] = "" if val is None else str(val).strip()

    # 2. Voeg de nieuwe rijen vast onderaan toe (inclusief referentie in oude_df)
    for row in state.get("added_rows", []):
        new_row = {col: "" for col in df.columns}
        new_row.update({
            "ihr": "H",
            "ibr": "H",
            "car": "H",
            "waarde_hoog": "0",
            "fout_hoog": "0",
            "materialiteit": "0,01",
        })
        for col, val in row.items():
            if val is not None:
                new_row[col] = str(val).strip()
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        base_row = {col: "" for col in df.columns}
        base_row.update({
            "ihr": "H",
            "ibr": "H",
            "car": "H",
            "waarde_hoog": "0",
            "fout_hoog": "0",
            "materialiteit": "0,01",
        })
        oude_df = pd.concat([oude_df, pd.DataFrame([base_row])], ignore_index=True)

    # 3. Voer één uniforme, waterdichte validatielus uit over álle rijen
    for idx in range(len(df)):
        rij_data = df.iloc[idx]
        naam_cel = str(rij_data.get("naam", "")).strip()
        rij_naam = naam_cel if naam_cel else f"Stratum {idx + 1}"

        # Helpertje om foute invoer direct terug te draaien naar de oude waarde
        def revert_cel(kolom, foutmelding, current_idx, current_rij_naam):
            weggepoetste_fouten.append(f"{foutmelding} bij {current_rij_naam}.")
            st.session_state.eval_tabel_key += 1
            df.at[current_idx, kolom] = oude_df.at[current_idx, kolom]

        # Veld-voor-veld validatie
        for col in [
            "waarde_laag",
            "n_laag",
            "k_laag",
            "waarde_hoog",
            "fout_hoog",
            "materialiteit",
        ]:
            val_str = str(df.at[idx, col]).strip()
            val_num = _parse_nl(val_str)

            if val_str == "":
                continue

            if val_num is None:
                revert_cel(
                    col, f'"{val_str}" is geen geldig getal voor {col}', idx, rij_naam
                )
                continue

            if col in ["waarde_laag", "n_laag", "k_laag", "waarde_hoog", "fout_hoog"]:
                if val_num < 0:
                    revert_cel(col, f"{col} mag niet negatief zijn", idx, rij_naam)
                else:
                    df.at[idx, col] = _format_nl_auto(
                        val_str, 0 if col == "n_laag" else 2
                    )
            elif col == "materialiteit":
                if val_num <= 0:
                    revert_cel(
                        col, "materialiteit moet groter zijn dan 0", idx, rij_naam
                    )
                elif val_num > 1:
                    df.at[idx, col] = "€ " + _format_nl_auto(val_str, 2)
                else:
                    df.at[idx, col] = _format_nl_auto(val_str, 2)

        # Relatieve controles ná correctie van individuele velden
        n_val = _parse_nl(df.at[idx, "n_laag"])
        k_val = _parse_nl(df.at[idx, "k_laag"])
        if n_val is not None and k_val is not None and k_val > n_val:
            edited_row_cols = state.get("edited_rows", {}).get(
                idx, state.get("edited_rows", {}).get(str(idx), {})
            )
            col_weg = "k_laag" if "k_laag" in edited_row_cols else "n_laag"
            revert_cel(col_weg, "k_laag mag niet groter zijn dan n_laag", idx, rij_naam)

        wh_val = _parse_nl(df.at[idx, "waarde_hoog"])
        fh_val = _parse_nl(df.at[idx, "fout_hoog"])
        if wh_val is not None and fh_val is not None and fh_val > wh_val:
            edited_row_cols = state.get("edited_rows", {}).get(
                idx, state.get("edited_rows", {}).get(str(idx), {})
            )
            col_weg = "fout_hoog" if "fout_hoog" in edited_row_cols else "waarde_hoog"
            revert_cel(
                col_weg, "fout_hoog mag niet groter zijn dan waarde_hoog", idx, rij_naam
            )

    # 4. Verwijder rijen nu de index-afhankelijke lussen klaar zijn
    deleted_indices = state.get("deleted_rows", [])
    if deleted_indices:
        df = df.drop(index=deleted_indices).reset_index(drop=True)

    if weggepoetste_fouten:
        st.session_state.eval_error = "Invoerfout: " + " ".join(weggepoetste_fouten)
    else:
        st.session_state.eval_error = None

    st.session_state.eval_df_saved = df


_PROJ_GETALKOLOMMEN = [
    "waarde_laag",
    "n_laag",
    "n_tot_nu",
    "k_tot_nu",
    "p_rest",
    "waarde_hoog",
    "fout_hoog",
    "materialiteit",
]
_PROJ_STANDAARD_RIJ = {
    "ihr": "H",
    "ibr": "H",
    "car": "H",
    "waarde_hoog": "0",
    "fout_hoog": "0",
    "materialiteit": "0,01",
}


def on_proj_tabel_change():
    """Verwerk wijzigingen in de projectietabel, met harde rollback bij foute invoer."""
    state = st.session_state[f"proj_tabel_{st.session_state.proj_tabel_key}"]
    df = st.session_state.proj_df_saved.copy()
    oude_df = df.copy()
    weggepoetste_fouten = []

    for row_idx_raw, changes in state.get("edited_rows", {}).items():
        row_idx = int(row_idx_raw)
        if row_idx < len(df):
            for col, val in changes.items():
                df.at[row_idx, col] = "" if val is None else str(val).strip()

    for row in state.get("added_rows", []):
        basis_rij = {col: "" for col in df.columns} | _PROJ_STANDAARD_RIJ
        nieuwe_rij = dict(basis_rij)
        for col, val in row.items():
            if val is not None:
                nieuwe_rij[col] = str(val).strip()
        df = pd.concat([df, pd.DataFrame([nieuwe_rij])], ignore_index=True)
        oude_df = pd.concat([oude_df, pd.DataFrame([basis_rij])], ignore_index=True)

    def revert_cel(kolom, foutmelding, idx, rij_naam):
        weggepoetste_fouten.append(f"{foutmelding} bij {rij_naam}.")
        st.session_state.proj_tabel_key += 1
        df.at[idx, kolom] = oude_df.at[idx, kolom]

    for idx in range(len(df)):
        naam_cel = str(df.at[idx, "naam"]).strip()
        rij_naam = naam_cel if naam_cel else f"Stratum {idx + 1}"

        for col in _PROJ_GETALKOLOMMEN:
            val_str = str(df.at[idx, col]).strip()
            if val_str == "":
                continue
            val_num = _parse_nl(val_str)
            if val_num is None:
                revert_cel(
                    col, f'"{val_str}" is geen geldig getal voor {col}', idx, rij_naam
                )
            elif col == "materialiteit":
                if val_num <= 0:
                    revert_cel(col, "materialiteit moet groter zijn dan 0", idx, rij_naam)
                elif val_num > 1:
                    df.at[idx, col] = "\u20ac " + _format_nl_auto(val_str, 2)
                else:
                    df.at[idx, col] = _format_nl_auto(val_str, 2)
            elif col == "p_rest":
                if not 0 <= val_num <= 1:
                    revert_cel(col, "p_rest moet tussen 0 en 1 liggen", idx, rij_naam)
                else:
                    df.at[idx, col] = _format_nl_auto(val_str, 0)
            elif val_num < 0:
                revert_cel(col, f"{col} mag niet negatief zijn", idx, rij_naam)
            elif col in ("n_laag", "n_tot_nu") and not float(val_num).is_integer():
                revert_cel(col, f"{col} moet een geheel getal zijn", idx, rij_naam)
            else:
                df.at[idx, col] = _format_nl_auto(
                    val_str, 0 if col in ("n_laag", "n_tot_nu") else 2
                )

        bewerkt = state.get("edited_rows", {}).get(
            idx, state.get("edited_rows", {}).get(str(idx), {})
        )
        n_laag = _parse_nl(df.at[idx, "n_laag"])
        n_nu = _parse_nl(df.at[idx, "n_tot_nu"])
        k_nu = _parse_nl(df.at[idx, "k_tot_nu"])
        if n_laag is not None and n_nu is not None and n_nu > n_laag:
            col_weg = "n_tot_nu" if "n_tot_nu" in bewerkt else "n_laag"
            revert_cel(col_weg, "n_tot_nu mag niet groter zijn dan n_laag", idx, rij_naam)
        n_nu = _parse_nl(df.at[idx, "n_tot_nu"])
        if n_nu is not None and k_nu is not None and k_nu > n_nu:
            col_weg = "k_tot_nu" if "k_tot_nu" in bewerkt else "n_tot_nu"
            revert_cel(col_weg, "k_tot_nu mag niet groter zijn dan n_tot_nu", idx, rij_naam)

        wh_val = _parse_nl(df.at[idx, "waarde_hoog"])
        fh_val = _parse_nl(df.at[idx, "fout_hoog"])
        if wh_val is not None and fh_val is not None and fh_val > wh_val:
            col_weg = "fout_hoog" if "fout_hoog" in bewerkt else "waarde_hoog"
            revert_cel(
                col_weg, "fout_hoog mag niet groter zijn dan waarde_hoog", idx, rij_naam
            )

    deleted_indices = state.get("deleted_rows", [])
    if deleted_indices:
        df = df.drop(index=deleted_indices).reset_index(drop=True)

    st.session_state.proj_error = (
        "Invoerfout: " + " ".join(weggepoetste_fouten) if weggepoetste_fouten else None
    )
    st.session_state.proj_df_saved = df


def on_plan_tabel_change():
    """Verwerk wijzigingen in de planningstabel, inclusief harde rollback bij foute invoer."""
    state = st.session_state[f"plan_tabel_{st.session_state.plan_tabel_key}"]
    df = st.session_state.plan_tabel.copy()
    oude_df = (
        st.session_state.plan_tabel.copy()
    )  # De ongewijzigde staat als veilige haven

    weggepoetste_fouten = []

    # 1. Pas directe bewerkingen op bestaande rijen toe als ruwe tekst.
    for row_idx_raw, changes in state.get("edited_rows", {}).items():
        row_idx = int(row_idx_raw)
        if row_idx < len(df):
            for col, val in changes.items():
                # Vertaal een leeggemaakte cel (None) direct naar een lege string.
                df.at[row_idx, col] = "" if val is None else str(val).strip()

    # 2. Voeg de nieuwe rijen vast onderaan toe (inclusief referentie in oude_df)
    for row in state.get("added_rows", []):
        new_row = {col: "" for col in df.columns}
        new_row.update({
            "ihr": "H",
            "ibr": "H",
            "car": "H",
            "verwachte_foutfractie": "0,001",
            "kosten": "1,0",
            "waarde_hoog": "0",
            "fout_hoog": "0",
            "materialiteit": "0,01",
        })
        for col, val in row.items():
            if val is not None:
                new_row[col] = str(val).strip()
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        base_row = {col: "" for col in df.columns}
        base_row.update({
            "ihr": "H",
            "ibr": "H",
            "car": "H",
            "verwachte_foutfractie": "0,001",
            "kosten": "1,0",
            "waarde_hoog": "0",
            "fout_hoog": "0",
            "materialiteit": "0,01",
        })
        oude_df = pd.concat([oude_df, pd.DataFrame([base_row])], ignore_index=True)

    # 3. Voer één uniforme, waterdichte validatielus uit over álle rijen
    for idx in range(len(df)):
        rij_data = df.iloc[idx]
        naam_cel = str(rij_data.get("naam", "")).strip()
        rij_naam = naam_cel if naam_cel else f"Stratum {idx + 1}"

        # Helpertje om foute invoer direct terug te draaien naar de oude waarde
        def revert_cel(kolom, foutmelding, current_idx, current_rij_naam):
            weggepoetste_fouten.append(f"{foutmelding} bij {current_rij_naam}.")
            st.session_state.plan_tabel_key += 1
            df.at[current_idx, kolom] = oude_df.at[current_idx, kolom]

        # Veld-voor-veld validatie
        for col in [
            "waarde_laag",
            "verwachte_foutfractie",
            "kosten",
            "waarde_hoog",
            "fout_hoog",
            "materialiteit",
        ]:
            val_str = str(df.at[idx, col]).strip()
            val_num = _parse_nl(val_str)

            if val_str == "":
                continue

            if val_num is None:
                revert_cel(
                    col, f'"{val_str}" is geen geldig getal voor {col}', idx, rij_naam
                )
                continue

            if col in ["waarde_laag", "waarde_hoog", "fout_hoog"]:
                if val_num < 0:
                    revert_cel(col, f"{col} mag niet negatief zijn", idx, rij_naam)
                else:
                    df.at[idx, col] = _format_nl_auto(val_str, 2)
            elif col == "verwachte_foutfractie":
                if not (0 <= val_num < 1):
                    revert_cel(
                        col,
                        "verwachte_foutfractie moet in [0, 1) liggen",
                        idx,
                        rij_naam,
                    )
                else:
                    df.at[idx, col] = _format_nl_auto(val_str, 3)
            elif col == "kosten":
                if val_num <= 0:
                    revert_cel(col, f"{col} moet groter zijn dan 0", idx, rij_naam)
                else:
                    df.at[idx, col] = _format_nl_auto(val_str, 2)
            elif col == "materialiteit":
                if val_num <= 0:
                    revert_cel(col, f"{col} moet groter zijn dan 0", idx, rij_naam)
                elif val_num > 1:
                    df.at[idx, col] = "€ " + _format_nl_auto(val_str, 2)
                else:
                    df.at[idx, col] = _format_nl_auto(val_str, 2)

        # Relatieve controles ná correctie van individuele velden
        wh_val = _parse_nl(df.at[idx, "waarde_hoog"])
        fh_val = _parse_nl(df.at[idx, "fout_hoog"])
        if wh_val is not None and fh_val is not None and fh_val > wh_val:
            edited_row_cols = state.get("edited_rows", {}).get(
                idx, state.get("edited_rows", {}).get(str(idx), {})
            )
            col_weg = "fout_hoog" if "fout_hoog" in edited_row_cols else "waarde_hoog"
            revert_cel(
                col_weg, "fout_hoog mag niet groter zijn dan waarde_hoog", idx, rij_naam
            )

    # 4. Verwijder rijen nu de index-afhankelijke lussen klaar zijn
    deleted_indices = state.get("deleted_rows", [])
    if deleted_indices:
        df = df.drop(index=deleted_indices).reset_index(drop=True)

    if weggepoetste_fouten:
        st.session_state.plan_error = "Invoerfout: " + " ".join(weggepoetste_fouten)
    else:
        st.session_state.plan_error = None

    # Reset de berekende resultaten zodra de invoer wijzigt:
    # Als de gebruiker iets in de tabel verandert, is de vorige berekening ongeldig.
    # We zetten de status terug naar gereed en maken alle uitvoerkolommen (n_laag etc.) leeg,
    # ongeacht of de rij een naam heeft of niet.
    df["n_laag"] = None
    df["n_laag_extra"] = None
    df["n_laag_tot"] = None

    st.session_state.plan_berekening_actief = False
    st.session_state.plan_status = "Systeem is gereed voor berekening."

    st.session_state.plan_tabel = df


def on_sso_typen_posten_tabel_change():
    """Verwerk wijzigingen in de SSO-brede typen-posten-tabel, met harde rollback.

    Zelfde patroon als on_eval_tabel_change/on_plan_tabel_change: een
    ongeldige waarde wordt direct teruggedraaid naar de vorige geldige
    waarde (met een foutmelding), en geldige waarden worden meteen naar
    NL-notatie geherformatteerd. Deze tabel bevat alleen de SSO-brede
    velden (naam, n, k, ihr, ibr, car, materialiteit) — N_klant en
    waarde_laag zijn per-klant en staan in `sso_klanten_tabel`. De
    submit-validatie bij de "evalueer alle klanten"-knop (met specifieke,
    veld-voor-veld foutmeldingen) blijft daarnaast bestaan als vangnet,
    bijv. voor geplakte data.
    """
    state = st.session_state[
        f"sso_typen_posten_tabel_editor_{st.session_state.sso_typen_posten_tabel_key}"
    ]
    df = st.session_state.sso_typen_posten_tabel.copy()
    oude_df = (
        st.session_state.sso_typen_posten_tabel.copy()
    )  # De ongewijzigde staat als veilige haven

    weggepoetste_fouten = []

    # 1. Pas directe bewerkingen op bestaande rijen toe als ruwe tekst.
    for row_idx_raw, changes in state.get("edited_rows", {}).items():
        row_idx = int(row_idx_raw)
        if row_idx < len(df):
            for col, val in changes.items():
                df.at[row_idx, col] = "" if val is None else str(val).strip()

    # 2. Voeg de nieuwe rijen vast onderaan toe (inclusief referentie in oude_df).
    for row in state.get("added_rows", []):
        new_row = {col: "" for col in df.columns}
        new_row.update({
            "ihr": "H",
            "ibr": "H",
            "car": "H",
            "materialiteit": "0,01",
            "cv": "0,00",
        })
        for col, val in row.items():
            if val is not None:
                new_row[col] = str(val).strip()
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        base_row = {col: "" for col in df.columns}
        base_row.update({
            "ihr": "H",
            "ibr": "H",
            "car": "H",
            "materialiteit": "0,01",
            "cv": "0,00",
        })
        oude_df = pd.concat([oude_df, pd.DataFrame([base_row])], ignore_index=True)

    # 3. Voer één uniforme, waterdichte validatielus uit over álle rijen.
    for idx in range(len(df)):
        rij_data = df.iloc[idx]
        naam_cel = str(rij_data.get("naam", "")).strip()
        rij_naam = naam_cel if naam_cel else f"Type post {idx + 1}"

        # Helpertje om foute invoer direct terug te draaien naar de oude waarde.
        def revert_cel(kolom, foutmelding, current_idx=idx, current_rij_naam=rij_naam):
            weggepoetste_fouten.append(f"{foutmelding} bij {current_rij_naam}.")
            df.at[current_idx, kolom] = oude_df.at[current_idx, kolom]

        # Veld-voor-veld validatie van de verplichte numerieke velden.
        for col in ("n", "k"):
            val_str = str(df.at[idx, col]).strip()
            if val_str == "":
                continue

            val_num = _parse_nl(val_str)
            if val_num is None:
                revert_cel(col, f'"{val_str}" is geen geldig getal voor {col}')
                continue

            if col == "n" and val_num <= 0:
                revert_cel(col, f"{col} moet groter zijn dan 0")
            elif col == "k" and val_num < 0:
                revert_cel(col, "k mag niet negatief zijn")
            else:
                df.at[idx, col] = _format_nl_auto(val_str, 0)

        # materialiteit is optioneel: een lege waarde is geldig (gebruikt het
        # standaardtarief bij submit), maar een ingevulde, onparseerbare of
        # niet-positieve waarde wordt weggepoetst.
        mat_str = str(df.at[idx, "materialiteit"]).strip()
        if mat_str != "":
            mat_num = _parse_nl(mat_str)
            if mat_num is None:
                revert_cel(
                    "materialiteit",
                    f'"{mat_str}" is geen geldig getal voor materialiteit',
                )
            elif mat_num <= 0:
                revert_cel("materialiteit", "materialiteit moet groter zijn dan 0")
            else:
                df.at[idx, "materialiteit"] = _format_nl_auto(mat_str, 2)

        # cv (variatiecoëfficiënt van de postgroottes, niveau 2) is optioneel
        # (leeg = 0), maar moet, als ingevuld, een getal >= 0 zijn.
        cv_str = str(df.at[idx, "cv"]).strip()
        if cv_str != "":
            cv_num = _parse_nl(cv_str)
            if cv_num is None:
                revert_cel("cv", f'"{cv_str}" is geen geldig getal voor cv')
            elif cv_num < 0:
                revert_cel("cv", "cv mag niet negatief zijn")
            else:
                df.at[idx, "cv"] = _format_nl_auto(cv_str, 2)

        # Relatieve controle ná correctie van de individuele velden.
        n_val = _parse_nl(df.at[idx, "n"])
        k_val = _parse_nl(df.at[idx, "k"])
        if n_val is not None and k_val is not None and k_val > n_val:
            edited_row_cols = state.get("edited_rows", {}).get(
                idx, state.get("edited_rows", {}).get(str(idx), {})
            )
            col_weg = "k" if "k" in edited_row_cols else "n"
            revert_cel(col_weg, "k mag niet groter zijn dan n")

    # 4. Verwijder rijen nu de index-afhankelijke lussen klaar zijn.
    deleted_indices = state.get("deleted_rows", [])
    if deleted_indices:
        df = df.drop(index=deleted_indices).reset_index(drop=True)

    if weggepoetste_fouten:
        st.session_state.sso_error = "Invoerfout: " + " ".join(weggepoetste_fouten)
    else:
        st.session_state.sso_error = None

    st.session_state.sso_typen_posten_tabel = df
    st.session_state.sso_typen_posten_tabel_key += 1


def on_sso_klanten_tabel_change():
    """Verwerk wijzigingen in de klantentabel, met dezelfde harde-rollback-stijl.

    Deze tabel koppelt per klant × type post alleen nog N_klant en
    waarde_laag (lang/tidy-formaat: één rij per combinatie). `type_post`
    wordt hier alleen op "niet leeg" gecontroleerd — of de waarde ook
    daadwerkelijk overeenkomt met een naam uit `sso_typen_posten_tabel`
    wordt pas bij de submit-validatie gecontroleerd, omdat die tabel kan
    wijzigen nadat een rij hier al is ingevuld.
    """
    state = st.session_state[
        f"sso_klanten_tabel_editor_{st.session_state.sso_klanten_tabel_key}"
    ]
    df = st.session_state.sso_klanten_tabel.copy()
    oude_df = st.session_state.sso_klanten_tabel.copy()

    weggepoetste_fouten = []

    # 1. Pas directe bewerkingen op bestaande rijen toe als ruwe tekst.
    for row_idx_raw, changes in state.get("edited_rows", {}).items():
        row_idx = int(row_idx_raw)
        if row_idx < len(df):
            for col, val in changes.items():
                df.at[row_idx, col] = "" if val is None else str(val).strip()

    # 2. Voeg de nieuwe rijen vast onderaan toe (inclusief referentie in oude_df).
    for row in state.get("added_rows", []):
        new_row = {col: "" for col in df.columns}
        for col, val in row.items():
            if val is not None:
                new_row[col] = str(val).strip()
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        base_row = {col: "" for col in df.columns}
        oude_df = pd.concat([oude_df, pd.DataFrame([base_row])], ignore_index=True)

    # 3. Voer één uniforme, waterdichte validatielus uit over álle rijen.
    for idx in range(len(df)):
        rij_data = df.iloc[idx]
        klant_cel = str(rij_data.get("klant", "")).strip()
        type_post_cel = str(rij_data.get("type_post", "")).strip()
        rij_naam = (
            f"klant '{klant_cel}', type post '{type_post_cel}'"
            if klant_cel or type_post_cel
            else f"rij {idx + 1}"
        )

        def revert_cel(kolom, foutmelding, current_idx=idx, current_rij_naam=rij_naam):
            weggepoetste_fouten.append(f"{foutmelding} bij {current_rij_naam}.")
            df.at[current_idx, kolom] = oude_df.at[current_idx, kolom]

        if klant_cel and is_gereserveerde_klantnaam(klant_cel):
            revert_cel(
                "klant",
                f'De naam "{HELE_SSO_NAAM}" is gereserveerd voor de hele SSO '
                "en mag niet als klantnaam worden gebruikt",
            )

        for col in ("N_klant", "waarde_laag"):
            val_str = str(df.at[idx, col]).strip()
            if val_str == "":
                continue

            val_num = _parse_nl(val_str)
            if val_num is None:
                revert_cel(col, f'"{val_str}" is geen geldig getal voor {col}')
                continue

            if col == "N_klant" and val_num <= 0:
                revert_cel(col, "N_klant moet groter zijn dan 0")
            elif col == "waarde_laag" and val_num < 0:
                revert_cel(col, "waarde_laag mag niet negatief zijn")
            else:
                df.at[idx, col] = _format_nl_auto(val_str, 0 if col == "N_klant" else 2)

    # 4. Verwijder rijen nu de index-afhankelijke lussen klaar zijn.
    deleted_indices = state.get("deleted_rows", [])
    if deleted_indices:
        df = df.drop(index=deleted_indices).reset_index(drop=True)

    if weggepoetste_fouten:
        st.session_state.sso_error = "Invoerfout: " + " ".join(weggepoetste_fouten)
    else:
        st.session_state.sso_error = None

    st.session_state.sso_klanten_tabel = df
    st.session_state.sso_klanten_tabel_key += 1


def on_sso_klanten_totaal_tabel_change():
    """Verwerk wijzigingen in de vereenvoudigde klantentabel (stap 5.2).

    Zelfde harde-rollback-patroon als de andere SSO-tabellen, maar dan
    voor de vereenvoudigde tabel zonder `type_post`-kolom (klant, N_klant,
    waarde_laag) — gebruikt wanneer de gebruiker geen onderscheid naar
    typen posten maakt.
    """
    state = st.session_state[
        "sso_klanten_totaal_tabel_editor_"
        f"{st.session_state.sso_klanten_totaal_tabel_key}"
    ]
    df = st.session_state.sso_klanten_totaal_tabel.copy()
    oude_df = st.session_state.sso_klanten_totaal_tabel.copy()

    weggepoetste_fouten = []

    for row_idx_raw, changes in state.get("edited_rows", {}).items():
        row_idx = int(row_idx_raw)
        if row_idx < len(df):
            for col, val in changes.items():
                df.at[row_idx, col] = "" if val is None else str(val).strip()

    for row in state.get("added_rows", []):
        new_row = {col: "" for col in df.columns}
        for col, val in row.items():
            if val is not None:
                new_row[col] = str(val).strip()
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        base_row = {col: "" for col in df.columns}
        oude_df = pd.concat([oude_df, pd.DataFrame([base_row])], ignore_index=True)

    for idx in range(len(df)):
        rij_data = df.iloc[idx]
        klant_cel = str(rij_data.get("klant", "")).strip()
        rij_naam = f"klant '{klant_cel}'" if klant_cel else f"rij {idx + 1}"

        def revert_cel(kolom, foutmelding, current_idx=idx, current_rij_naam=rij_naam):
            weggepoetste_fouten.append(f"{foutmelding} bij {current_rij_naam}.")
            df.at[current_idx, kolom] = oude_df.at[current_idx, kolom]

        if klant_cel and is_gereserveerde_klantnaam(klant_cel):
            revert_cel(
                "klant",
                f'De naam "{HELE_SSO_NAAM}" is gereserveerd voor de hele SSO '
                "en mag niet als klantnaam worden gebruikt",
            )

        for col in ("N_klant", "waarde_laag"):
            val_str = str(df.at[idx, col]).strip()
            if val_str == "":
                continue

            val_num = _parse_nl(val_str)
            if val_num is None:
                revert_cel(col, f'"{val_str}" is geen geldig getal voor {col}')
                continue

            if col == "N_klant" and val_num <= 0:
                revert_cel(col, "N_klant moet groter zijn dan 0")
            elif col == "waarde_laag" and val_num < 0:
                revert_cel(col, "waarde_laag mag niet negatief zijn")
            else:
                df.at[idx, col] = _format_nl_auto(val_str, 0 if col == "N_klant" else 2)

    deleted_indices = state.get("deleted_rows", [])
    if deleted_indices:
        df = df.drop(index=deleted_indices).reset_index(drop=True)

    if weggepoetste_fouten:
        st.session_state.sso_error = "Invoerfout: " + " ".join(weggepoetste_fouten)
    else:
        st.session_state.sso_error = None

    st.session_state.sso_klanten_totaal_tabel = df
    st.session_state.sso_klanten_totaal_tabel_key += 1


# Koppeling tussen de widget-sleutels van de SSO-tab en de sleutels in een
# SSO-invoer-CSV (zie auditstat.sso.invoer_csv).
SSO_CSV_INSTELLING_SLEUTELS = {
    "model": "sso_model",
    "zekerheid": "sso_zekerheid_text",
    "berekeningsmethode": "sso_kalibratiemethode",
    "onderscheid": "sso_onderscheid",
    "postgroottes": "sso_postgroottes",
}
SSO_CSV_TOTAAL_SLEUTELS = {
    "n": "sso_totaal_n_text",
    "k": "sso_totaal_k_text",
    "N_totaal": "sso_totaal_N_text",
    "massa": "sso_totaal_massa_text",
    "ihr": "sso_totaal_ihr",
    "ibr": "sso_totaal_ibr",
    "car": "sso_totaal_car",
    "materialiteit": "sso_totaal_materialiteit_text",
    "cv": "sso_totaal_cv_text",
}


def _formatteer_nl_kolommen(df: pd.DataFrame, min_decimalen: dict) -> pd.DataFrame:
    """Herformatteer getalkolommen naar NL-notatie, zoals de tabelcallbacks."""
    df = df.copy()
    for kolom, minimaal in min_decimalen.items():
        df[kolom] = df[kolom].apply(lambda w, m=minimaal: _format_nl_auto(w, m))
    return df


def _sso_cel(waarde):
    """Cel als vergelijkbare tekst: lege/ontbrekende cellen worden ''."""
    if waarde is None or (not isinstance(waarde, str) and pd.isna(waarde)):
        return ""
    return str(waarde).strip()


def _sso_tabel_status(huidig, voorbeeld):
    """'voorbeeld' (identiek aan het voorbeeld), 'eigen' (geen enkele rij is
    nog een voorbeeldrij) of 'deels' voor een invoertabel."""
    try:
        kolommen = list(voorbeeld.columns)
        rijen = [
            tuple(_sso_cel(v) for v in r)
            for r in huidig[kolommen].itertuples(index=False, name=None)
        ]
    except (KeyError, AttributeError, TypeError):
        return "eigen"
    rijen = [r for r in rijen if any(r)]
    voorbeeldrijen = {
        tuple(_sso_cel(v) for v in r)
        for r in voorbeeld.itertuples(index=False, name=None)
    }
    if not rijen:
        return "eigen"
    if set(rijen) == voorbeeldrijen and len(rijen) == len(voorbeeldrijen):
        return "voorbeeld"
    if not any(r in voorbeeldrijen for r in rijen):
        return "eigen"
    return "deels"


def _sso_totalen_status():
    """Idem voor de SSO-totalen (n, k, N totaal, massa, materialiteit; de
    risicovelden tellen niet mee, want H/H/H is ook een gewone keuze)."""
    velden = {
        "sso_totaal_n_text": "n",
        "sso_totaal_k_text": "k",
        "sso_totaal_N_text": "N_totaal",
        "sso_totaal_massa_text": "massa",
        "sso_totaal_materialiteit_text": "materialiteit",
        "sso_totaal_cv_text": "cv",
    }
    gelijk = [
        _sso_cel(st.session_state.get(sleutel)) == SSO_TOTAAL_VOORBEELD[veld]
        for sleutel, veld in velden.items()
    ]
    if all(gelijk):
        return "voorbeeld"
    return "deels" if any(gelijk) else "eigen"


def _werk_sso_voorbeeld_status_bij():
    """Bepaal per invoerblok of het nog het voorbeeld is, deels of geheel
    door de gebruiker is ingevuld. Wordt aangeroepen na een evaluatie en na
    het inlezen van een CSV."""
    st.session_state.sso_voorbeeld_status = {
        "totalen": _sso_totalen_status(),
        "klanten": _sso_tabel_status(
            st.session_state.sso_klanten_totaal_tabel, LEGE_SSO_KLANTEN_TOTAAL_DF
        ),
        "typen": _sso_tabel_status(
            st.session_state.sso_typen_posten_tabel, LEGE_SSO_TYPEN_POSTEN_DF
        ),
        "klantentypen": _sso_tabel_status(
            st.session_state.sso_klanten_tabel, LEGE_SSO_KLANTEN_DF
        ),
    }


def _sso_voorbeeld_tekst(status, voorbeeldzin, uitleg=""):
    """Caption bij een invoerblok, afhankelijk van de herkomst van de data."""
    if status == "voorbeeld":
        voorbeeld = voorbeeldzin
    elif status == "deels":
        voorbeeld = (
            "Onderstaande gegevens zijn deels door u ingevuld, deels staan "
            "er nog voorbeeldwaarden."
        )
    else:
        voorbeeld = ""
    return " ".join(t for t in (voorbeeld, uitleg) if t)


class _LokaalBestand:
    """Een lokaal gelezen bestand met dezelfde interface als een upload."""

    def __init__(self, name, inhoud):
        self.name = name
        self._inhoud = inhoud

    def getvalue(self):
        return self._inhoud


def _is_lokaal():
    """Draait de app lokaal en komt dit verzoek van de eigen computer?"""
    try:
        return is_lokaal_verzoek(st.context.ip_address, st.context.headers.get("Host"))
    except Exception:  # noqa: BLE001 - bij twijfel: niet lokaal
        return False


def _posten_limieten():
    """Limieten voor een postenbestand: ruimer als de app lokaal draait."""
    if _is_lokaal():
        return {"max_bytes": MAX_BYTES_LOKAAL, "max_posten": MAX_POSTEN_LOKAAL}
    return {}


def _limiet_tekst(max_bytes, max_posten):
    """'50 MB en 1.000.000 posten', afgeleid uit de MAX-constanten."""
    return f"{max_bytes // 1_000_000:,} MB en {max_posten:,} posten".replace(",", ".")


_LIMIET_LOKAAL_TEKST = (
    f" (lokaal: maximaal {_limiet_tekst(MAX_BYTES_LOKAAL, MAX_POSTEN_LOKAAL)})"
)


def _lees_lokaal_pad(pad_sleutel, verwerk, meld_fout, bladeren):
    """Lees een lokaal bestand (via het pad in het tekstveld of via een
    bestandsvenster) en geef het aan `verwerk`; fouten gaan naar `meld_fout`."""
    if bladeren:
        try:
            pad = kies_bestand_dialoog()
        except RuntimeError as fout:
            meld_fout(str(fout))
            return
        if pad is None:
            return
        st.session_state[pad_sleutel] = pad
    else:
        pad = st.session_state.get(pad_sleutel, "")
    try:
        naam, inhoud = lees_lokaal_bestand(pad)
    except ValueError as fout:
        meld_fout(str(fout))
        return
    verwerk(_LokaalBestand(naam, inhoud))


def _toon_lokaal_inlezen(sleutel, verwerk, meld_fout):
    """Toon (alleen lokaal) de keuze van een bestand op deze computer."""
    if not _is_lokaal():
        return
    pad_sleutel = f"{sleutel}_pad"
    st.text_input(
        "Of lees een bestand van deze computer in (pad)",
        key=pad_sleutel,
        help=(
            "Alleen beschikbaar als de app lokaal draait. Plak een pad of "
            "kies met Bladeren\u2026 een bestand."
        ),
    )
    kolommen = st.columns(2)
    kolommen[0].button(
        "Inlezen",
        key=f"{sleutel}_inlezen",
        on_click=_lees_lokaal_pad,
        args=(pad_sleutel, verwerk, meld_fout, False),
    )
    if dialoog_beschikbaar():
        kolommen[1].button(
            "Bladeren\u2026",
            key=f"{sleutel}_bladeren",
            on_click=_lees_lokaal_pad,
            args=(pad_sleutel, verwerk, meld_fout, True),
        )


def _opslaan_lokaal(sleutel, data, standaardnaam, bladeren):
    pad_sleutel = f"{sleutel}_pad"
    try:
        if bladeren:
            pad = kies_opslaan_dialoog(standaardnaam=standaardnaam)
            if pad is None:
                return
            st.session_state[pad_sleutel] = pad
            # Het systeemvenster heeft al om bevestiging gevraagd.
            bestand = schrijf_lokaal_bestand(pad, data, overschrijven=True)
        else:
            bestand = schrijf_lokaal_bestand(
                st.session_state.get(pad_sleutel, ""), data
            )
    except (RuntimeError, ValueError) as fout:
        st.session_state[f"{sleutel}_melding"] = ("error", str(fout))
        return
    st.session_state[f"{sleutel}_melding"] = ("success", f"Opgeslagen: {bestand}")


def _toon_lokaal_opslaan(sleutel, data, standaardnaam):
    """Toon (alleen lokaal) het opslaan van `data` op deze computer."""
    if not _is_lokaal():
        return
    if isinstance(data, str):
        data = data.encode("utf-8")
    pad_sleutel = f"{sleutel}_pad"
    if pad_sleutel not in st.session_state:
        st.session_state[pad_sleutel] = str(Path.home() / standaardnaam)
    with st.expander("Opslaan op deze computer"):
        st.text_input(
            "Pad",
            key=pad_sleutel,
            help=(
                "Alleen beschikbaar als de app lokaal draait. Een bestaand "
                "bestand wordt niet overschreven; kies dan een andere naam "
                "of gebruik Bladeren\u2026."
            ),
        )
        kolommen = st.columns(2)
        kolommen[0].button(
            "Opslaan",
            key=f"{sleutel}_opslaan",
            on_click=_opslaan_lokaal,
            args=(sleutel, data, standaardnaam, False),
        )
        if dialoog_beschikbaar():
            kolommen[1].button(
                "Bladeren\u2026",
                key=f"{sleutel}_bladeren",
                on_click=_opslaan_lokaal,
                args=(sleutel, data, standaardnaam, True),
            )
    melding = st.session_state.pop(f"{sleutel}_melding", None)
    if melding is not None:
        (st.success if melding[0] == "success" else st.error)(melding[1])


def on_sso_csv_upload(lokaal_bestand=None):
    """Lees een geüploade SSO-invoer-CSV in en zet de invoer van de SSO-tab.

    Draait als `on_change`-callback, dus vóór de rerun: widget-sleutels
    mogen hier nog worden gezet. Alles-of-niets: bij een ongeldig bestand
    blijft de huidige invoer volledig ongewijzigd en krijgt de gebruiker de
    foutmeldingen te zien. De uploader krijgt een nieuwe sleutel, zodat
    hetzelfde bestand na een wijziging opnieuw kan worden geüpload.
    `lokaal_bestand` is een bestand van het lokale bestandssysteem
    (alleen bij lokaal draaien) in plaats van een upload.
    """
    sleutel = f"sso_csv_upload_{st.session_state.sso_csv_upload_key}"
    bestand = lokaal_bestand or st.session_state.get(sleutel)
    st.session_state.sso_csv_upload_key += 1
    if bestand is None:
        return

    try:
        invoer = lees_sso_invoer_csv(bestand.getvalue())
    except ValueError as fout:
        st.session_state.sso_csv_melding = (
            "error",
            f"CSV niet ingelezen; de huidige invoer is ongewijzigd.\n\n{fout}",
        )
        return

    for csv_veld, widget_sleutel in SSO_CSV_INSTELLING_SLEUTELS.items():
        if csv_veld in invoer["instellingen"]:
            st.session_state[widget_sleutel] = invoer["instellingen"][csv_veld]
    for csv_veld, widget_sleutel in SSO_CSV_TOTAAL_SLEUTELS.items():
        if csv_veld in invoer["totaal"]:
            st.session_state[widget_sleutel] = invoer["totaal"][csv_veld]

    tabellen = [
        (
            "klanten",
            "sso_klanten_totaal_tabel",
            {"N_klant": 0, "waarde_laag": 2},
        ),
        (
            "typen_posten",
            "sso_typen_posten_tabel",
            {"n": 0, "k": 0, "materialiteit": 2, "cv": 2},
        ),
        (
            "klanten_typen",
            "sso_klanten_tabel",
            {"N_klant": 0, "waarde_laag": 2},
        ),
    ]
    ingelezen = []
    for csv_naam, state_naam, decimalen in tabellen:
        df = invoer[csv_naam]
        if df is None:
            continue
        st.session_state[state_naam] = _formatteer_nl_kolommen(df, decimalen)
        st.session_state[f"{state_naam}_key"] += 1
        ingelezen.append(f"{len(df)} rijen {csv_naam.replace('_', ' ')}")

    # Wat uit het bestand komt is invoer van de gebruiker, ook als het
    # toevallig gelijk is aan het voorbeeld; blokken die niet in het bestand
    # staan houden hun huidige status.
    status = dict(st.session_state.sso_voorbeeld_status)
    if invoer["totaal"]:
        status["totalen"] = "eigen"
    for csv_naam, blok in (
        ("klanten", "klanten"),
        ("typen_posten", "typen"),
        ("klanten_typen", "klantentypen"),
    ):
        if invoer[csv_naam] is not None:
            status[blok] = "eigen"
    st.session_state.sso_voorbeeld_status = status

    # Oude resultaten horen niet meer bij de nieuwe invoer.
    st.session_state.sso_klanten_res = {}
    st.session_state.sso_klanten_waarschuwingen = {}
    st.session_state.sso_interval_waarschuwingen = []
    st.session_state.sso_totaal_res = None
    st.session_state.sso_error = None
    st.session_state.sso_csv_melding = (
        "success",
        "CSV ingelezen: "
        f"{len(invoer['instellingen'])} instellingen, "
        f"{len(invoer['totaal'])} totaalvelden"
        + "".join(f", {tekst}" for tekst in ingelezen)
        + ". Klik op \u2018evalueer alle klanten\u2019 om te rekenen.",
    )


def on_sso_niveau3_upload(lokaal_bestand=None):
    """Lees het postenbestand van de hele SSO in (niveau 3)."""
    bestand = lokaal_bestand or st.session_state.get("sso_niveau3_upload")
    if bestand is None:
        st.session_state.sso_niveau3_posten = None
        st.session_state.sso_niveau3_naam = None
        st.session_state.sso_niveau3_fout = None
        return
    try:
        gelezen = lees_postenbestand(
            bestand.getvalue(),
            meerdere_klanten=True,
            **_posten_limieten(),
        )
    except ValueError as exc:
        st.session_state.sso_niveau3_fout = str(exc)
        return  # Bij fout blijft een eerder geldig bestand bewaard.
    st.session_state.sso_niveau3_posten = gelezen
    st.session_state.sso_niveau3_naam = bestand.name
    st.session_state.sso_niveau3_fout = None
    st.session_state.sso_klanten_res = {}
    st.session_state.sso_klanten_waarschuwingen = {}
    st.session_state.sso_interval_waarschuwingen = []
    st.session_state.sso_totaal_res = None


def on_sso_postenbestand_upload(lokaal_bestand=None):
    bestand = lokaal_bestand or st.session_state.get("sso_posten_upload")
    if bestand is None:
        st.session_state.sso_postenbestand = None
        st.session_state.sso_postenbestand_naam = None
        st.session_state.sso_postenbestand_fout = None
        return
    try:
        gelezen = lees_postenbestand(bestand.getvalue(), **_posten_limieten())
    except ValueError as exc:
        st.session_state.sso_postenbestand_fout = str(exc)
        return  # Bij fout blijft een eerder geldig postenbestand bewaard.
    st.session_state.sso_postenbestand = gelezen
    st.session_state.sso_postenbestand_naam = bestand.name
    st.session_state.sso_postenbestand_fout = None


# Vanaf deze geschatte rekentijd (seconden) waarschuwt de SSO-tab vooraf.
SSO_LANG_REKENEN_SECONDEN = 10.0


def _nl_tijd(seconden):
    """Een tijdsduur in gewone woorden, op ruwe schaal."""
    if seconden < 90:
        return f"{int(round(seconden))} seconden"
    if seconden < 5400:
        return f"{int(round(seconden / 60))} minuten"
    return f"{seconden / 3600:.1f}".replace(".", ",") + " uur"


def _meld_csv_fout(tekst):
    st.session_state.sso_csv_melding = (
        "error",
        f"CSV niet ingelezen; de huidige invoer is ongewijzigd.\n\n{tekst}",
    )


def _verwerk_strata_csv(modus, lokaal_bestand=None):
    """Lees een geüploade invoer-CSV in als invoertabel van de evaluatie
    (`modus` "evaluatie") of van de projectie ("projectie").

    Draait als `on_change`-callback. Alles-of-niets: bij een ongeldig
    bestand blijft de huidige tabel ongewijzigd. De uploader krijgt een
    nieuwe sleutel, zodat hetzelfde bestand opnieuw kan worden geüpload.
    """
    p = "eval" if modus == "evaluatie" else "proj"
    sleutel = f"{p}_csv_upload_{st.session_state[f'{p}_csv_upload_key']}"
    bestand = lokaal_bestand or st.session_state.get(sleutel)
    st.session_state[f"{p}_csv_upload_key"] += 1
    if bestand is None:
        return
    try:
        df = lees_strata_invoer_csv(bestand.getvalue(), modus)
    except ValueError as fout:
        st.session_state[f"{p}_csv_melding"] = (
            "error",
            f"CSV niet ingelezen; de huidige invoer is ongewijzigd.\n\n{fout}",
        )
        return

    st.session_state[f"{p}_df_saved"] = df
    st.session_state[f"{p}_tabel_key"] += 1
    st.session_state[f"{p}_res"] = None
    st.session_state[f"{p}_error"] = None
    st.session_state[f"{p}_subtab_index"] = 0
    if p == "eval":
        st.session_state.eval_rapport_instellingen = None
        st.session_state.eval_rapport_pdf = None
    else:
        st.session_state.proj_rapport_invoer = None
        st.session_state.proj_rapport_pdf = None
    st.session_state[f"{p}_csv_melding"] = (
        "success",
        f"CSV ingelezen: {len(df)} strata. Klik op \u2018bereken\u2019 om te rekenen.",
    )


def on_eval_csv_upload(lokaal_bestand=None):
    _verwerk_strata_csv("evaluatie", lokaal_bestand)


def on_proj_csv_upload(lokaal_bestand=None):
    _verwerk_strata_csv("projectie", lokaal_bestand)


def _meld_eval_csv_fout(tekst):
    st.session_state.eval_csv_melding = (
        "error",
        f"CSV niet ingelezen; de huidige invoer is ongewijzigd.\n\n{tekst}",
    )


def _meld_proj_csv_fout(tekst):
    st.session_state.proj_csv_melding = (
        "error",
        f"CSV niet ingelezen; de huidige invoer is ongewijzigd.\n\n{tekst}",
    )


def _toon_strata_csv(modus):
    """Invoertabel als CSV: inlezen (upload of lokaal) en downloaden/opslaan."""
    p = "eval" if modus == "evaluatie" else "proj"
    verwerk = on_eval_csv_upload if p == "eval" else on_proj_csv_upload
    meld = _meld_eval_csv_fout if p == "eval" else _meld_proj_csv_fout
    verplicht = (
        "naam, waarde_laag, n_laag, k_laag"
        if p == "eval"
        else "naam, waarde_laag, n_laag, n_tot_nu, k_tot_nu"
    )
    st.divider()
    st.subheader("invoer als CSV")
    csv_melding = st.session_state.pop(f"{p}_csv_melding", None)
    if csv_melding is not None:
        (st.success if csv_melding[0] == "success" else st.error)(csv_melding[1])
    st.file_uploader(
        "CSV met de invoertabel inlezen",
        type=["csv"],
        key=f"{p}_csv_upload_{st.session_state[f'{p}_csv_upload_key']}",
        on_change=verwerk,
        help=(
            "Een regel per stratum, met een kop met de kolomnamen van de "
            f"tabel. Verplicht: {verplicht}; de andere kolommen zijn optioneel "
            "(standaardwaarden als ze ontbreken). Scheidingsteken ';', getallen "
            "in Nederlandse notatie. Vervangt de huidige tabel; bij een fout "
            "blijft de tabel ongewijzigd."
        ),
    )
    _toon_lokaal_inlezen(f"lok_{p}_csv", verwerk, meld)
    data = maak_strata_invoer_csv(st.session_state[f"{p}_df_saved"], modus).encode(
        "utf-8-sig"
    )
    bestandsnaam = f"{modus}_invoer.csv"
    st.download_button(
        "Invoertabel downloaden (CSV)",
        data=data,
        file_name=bestandsnaam,
        mime="text/csv",
        key=f"{p}_csv_download",
        help="Bevat de huidige tabel; rijen zonder naam worden overgeslagen.",
    )
    _toon_lokaal_opslaan(f"lok_dl_{p}_csv", data, bestandsnaam)


def _meld_niveau3_fout(tekst):
    st.session_state.sso_niveau3_fout = tekst


def _meld_postenbestand_fout(tekst):
    st.session_state.sso_postenbestand_fout = tekst


# Bouw de hoofdnavigatie van de applicatie op met vier functionele tabbladen.
_kol_titel, _kol_verantwoording, _ = st.columns([1, 1, 6], vertical_alignment="bottom")
_kol_titel.title("auditstat")
# De tekst staat in verantwoording_auditstat.qmd, zodat die als gewoon
# Quarto-document te bewerken is.
with _kol_verantwoording.popover("verantwoording"):
    try:
        st.markdown(
            (Path(__file__).parent / "verantwoording_auditstat.qmd").read_text(
                encoding="utf-8"
            )
        )
    except OSError:
        st.warning("Het bestand verantwoording_auditstat.qmd is niet gevonden.")

(
    tab_nnz,
    tab_fpe,
    tab_enkel,
    tab_eval,
    tab_plan,
    tab_sso,
    tab_theorie,
) = st.tabs([
    "nog nodige zekerheid",
    "foutlozepostenequivalent",
    "evaluatie postensteek",
    "evaluatie geldsteek gestratificeerd",
    "planning geldsteek gestratificeerd",
    "evaluatie SSO",
    "theorie SSO",
])

# Configureer het eerste tabblad voor de berekening van de nog nodige zekerheid.
with tab_nnz:
    col_links, col_rechts = st.columns([1, 3])

    with col_links:
        st.subheader("risico-inschatting")
        haro_ihr = st.selectbox(
            "IHR (InHerent Risico)",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="haro_ihr",
        )
        haro_ibr = st.selectbox(
            "IBR (Interne BeheersingsRisico)",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="haro_ibr",
        )
        haro_car = st.selectbox(
            "CAR (CijferAnalyseRisico)",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="haro_car",
        )

    with col_rechts:
        st.subheader("Resultaat")
        val = haro_nog_nodige_zekerheid(haro_ihr, haro_ibr, haro_car)
        st.metric("nog nodige zekerheid", f"{_nl(val, 4)}")

# Configureer het tweede tabblad voor de berekening van het foutlozepostenequivalent.
with tab_fpe:
    col_links, col_rechts = st.columns([1, 3])

    with col_links:
        st.subheader("risico-inschatting")
        fpe_ihr = st.selectbox(
            "IHR (InHerent Risico)",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="fpe_ihr",
        )
        fpe_ibr = st.selectbox(
            "IBR (Interne BeheersingsRisico)",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="fpe_ibr",
        )
        fpe_car = st.selectbox(
            "CAR (CijferAnalyseRisico)",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="fpe_car",
        )

        # Gebruik een tekstveld om de materialiteit in Europese notatie in te voeren.
        fpe_mat_text = st.text_input(
            "Materialiteit",
            value="0,01",
            help="De materialiteitsgrens als fractie (bijv. 0,01).",
            key="fpe_mat_text",
        )
        fpe_mat = _parse_nl(fpe_mat_text)

    with col_rechts:
        st.subheader("Resultaat")

        # Controleer of de materialiteit wiskundig valide is alvorens te berekenen.
        if fpe_mat is None or fpe_mat <= 0.0 or fpe_mat > 1.0:
            st.error("Voer een geldige materialiteit in tussen 0 en 1 (bijv. 0,01).")
        else:
            fpe_val = foutloze_posten_equivalent(fpe_ihr, fpe_ibr, fpe_car, fpe_mat)
            st.metric("foutlozepostenequivalent", _nl(fpe_val, 0))
            st.caption("Aantal posten dat overeenkomt met de verlaagde risico\u2019s.")

# Tabblad voor de evaluatie van één enkele steekproef (n, k, optioneel massa).
with tab_enkel:
    col_links, col_rechts = st.columns([1, 3])

    with col_links:
        st.subheader("steekproef")
        enkel_n = st.number_input(
            "n (aantal getrokken posten)",
            min_value=0,
            value=100,
            step=1,
            key="enkel_n",
        )
        enkel_k = st.number_input(
            "k (aantal foute posten)",
            min_value=0,
            value=3,
            step=1,
            key="enkel_k",
        )
        enkel_verdeling = st.radio(
            "verdeling",
            ["binomiaal", "hypergeometrisch", "poisson", "normaal"],
            index=1,
            key="enkel_verdeling",
            help=(
                "Binomiaal: de populatie is groot ten opzichte van de steekproef. "
                "Hypergeometrisch: trekking zonder teruglegging uit een populatie "
                "van N posten. "
                "Poisson: het aantal fouten wordt gemodelleerd als Poisson-verdeeld; "
                "net als bij binomiaal is er geen massa N. "
                "Normaal: normale benadering van de foutfractie (f\u2019 \u00b1 z \u00d7 "
                "standaardafwijking), bedoeld voor een groter aantal fouten; vraagt "
                "0 < k < n."
            ),
        )
        enkel_massa = 0
        if enkel_verdeling == "hypergeometrisch":
            # Streamlit wist de widgetstatus als het veld een run niet getoond
            # wordt; daarom bewaren we de massa apart en zetten die terug.
            if "enkel_massa_text" not in st.session_state:
                st.session_state.enkel_massa_text = st.session_state.get(
                    "enkel_massa_bewaard", "300"
                )
            enkel_massa_text = st.text_input(
                "massa N (totaal aantal posten)",
                key="enkel_massa_text",
                help="Aantal posten in de populatie, bijvoorbeeld 300.",
            )
            st.session_state.enkel_massa_bewaard = enkel_massa_text
            if enkel_massa_text.strip() == "":
                enkel_massa = 0
            else:
                _massa = _parse_nl(enkel_massa_text)
                if _massa is None or _massa != int(_massa) or _massa < 1:
                    enkel_massa = None
                else:
                    enkel_massa = int(_massa)
        enkel_zekerheid_text = st.text_input(
            "zekerheid",
            value="0,95",
            key="enkel_zekerheid_text",
            help="Eenzijdige zekerheid voor de minimale en maximale fout, bijvoorbeeld 0,95.",
        )
        enkel_norm_text = st.text_input(
            "norm (fractie, 0 = geen norm)",
            value="0",
            key="enkel_norm_text",
            help="Norm voor de fout als fractie, bijvoorbeeld 0,02.",
        )

    with col_rechts:
        st.subheader("Resultaat")
        enkel_zekerheid = _parse_nl(enkel_zekerheid_text)
        enkel_norm = _parse_nl(enkel_norm_text)
        enkel_fouten = []
        if enkel_zekerheid is None:
            enkel_fouten.append("zekerheid is geen geldig getal.")
        if enkel_norm is None:
            enkel_fouten.append("norm is geen geldig getal.")
        if enkel_massa is None:
            enkel_fouten.append("massa N moet een geheel getal van minstens 1 zijn.")
            enkel_massa = 0
        enkel_verdeling_gebruikt = enkel_verdeling
        enkel_overgestapt = False
        if (
            enkel_verdeling == "hypergeometrisch"
            and (enkel_massa or 3 * enkel_n or 100) > ENKEL_OVERSTAP_MASSA
        ):
            enkel_verdeling_gebruikt = "binomiaal"
            enkel_overgestapt = True
        if enkel_fouten:
            st.error("\n".join(enkel_fouten))
        else:
            try:
                enkel_res = evalueer_postensteek(
                    n=enkel_n,
                    k=enkel_k,
                    verdeling=enkel_verdeling_gebruikt,
                    massa=enkel_massa,
                    zekerheid=enkel_zekerheid,
                    norm=enkel_norm,
                )
            except ValueError as _fout:
                st.error(str(_fout))
            else:
                if enkel_overgestapt:
                    st.info(
                        "De massa N is groter dan "
                        f"{_nl(ENKEL_OVERSTAP_MASSA, 0)} posten. Daarom is automatisch "
                        "de binomiale verdeling gebruikt in plaats van de "
                        "hypergeometrische; bij zo'n grote massa is het verschil "
                        "verwaarloosbaar."
                    )
                _kolommen = st.columns(3)
                for _kolom, _naam, _sleutel in zip(
                    _kolommen,
                    ("minimale fout", "meest waarschijnlijke fout", "maximale fout"),
                    ("pmin", "phigh", "pmax"),
                    strict=True,
                ):
                    _kolom.metric(_naam, f"{_nl(enkel_res[_sleutel] * 100, 2)}%")
                    if enkel_res["verdeling"] == "hypergeometrisch":
                        _kolom.caption(
                            f"{_nl(enkel_res[_sleutel] * enkel_res['massa'], 0)} posten"
                        )
                if enkel_norm > 0:
                    st.metric(
                        f"kans op een fout boven de norm ({_nl(enkel_norm * 100, 2)}%)",
                        f"{_nl(enkel_res['kans_boven_norm'] * 100, 2)}%",
                    )
                _fig_enkel = plot_evalueer_postensteek(
                    enkel_res,
                    toon_massa=enkel_res["verdeling"] == "hypergeometrisch",
                    figsize=(8.27, 9.5),
                )
                st.pyplot(_fig_enkel)
                plt.close(_fig_enkel)
                if maak_postensteek_rapport_pdf is None:
                    st.caption(
                        "Voor een PDF-rapport is het pakket \u2018reportlab\u2019 "
                        "nodig (`pip install auditstat[pdf]`)."
                    )
                else:
                    # Het rapport wordt per run opgebouwd uit de actuele invoer;
                    # pas bij een klik, omdat het tekenen enkele seconden kost.
                    _rapport_sleutel = (
                        enkel_n,
                        enkel_k,
                        enkel_verdeling_gebruikt,
                        enkel_massa,
                        enkel_zekerheid,
                        enkel_norm,
                    )
                    if st.button("PDF-rapport maken", key="enkel_rapport_maken"):
                        try:
                            with st.spinner("Rapport wordt opgebouwd\u2026"):
                                st.session_state.enkel_rapport_pdf = (
                                    maak_postensteek_rapport_pdf(
                                        enkel_res, overgestapt=enkel_overgestapt
                                    )
                                )
                                st.session_state.enkel_rapport_sleutel = _rapport_sleutel
                        except Exception as _fout:  # noqa: BLE001 - toon elke fout
                            st.session_state.enkel_rapport_pdf = None
                            st.error(f"Het rapport kon niet worden gemaakt: {_fout}")
                    if (
                        st.session_state.get("enkel_rapport_pdf") is not None
                        and st.session_state.get("enkel_rapport_sleutel")
                        == _rapport_sleutel
                    ):
                        st.download_button(
                            "PDF-rapport downloaden",
                            data=st.session_state.enkel_rapport_pdf,
                            file_name="postensteek_rapport.pdf",
                            mime="application/pdf",
                            key="enkel_rapport_download",
                        )
                        _toon_lokaal_opslaan(
                            "lok_dl_enkel_pdf",
                            st.session_state.enkel_rapport_pdf,
                            "postensteek_rapport.pdf",
                        )

# Configureer het tredje tabblad voor de evaluatie van getrokken gestratificeerde steekproeven.
def _toon_kanskromme_eval(
    res: dict,
    toon_waarden: bool = False,
    materialiteit_geld: float | None = None,
) -> None:
    """Toon de kanskromme van een evaluatieresultaat met gecentreerde titel."""
    fig = plot_kanskromme(
        res, toon_waarden=toon_waarden, materialiteit_geld=materialiteit_geld
    )

    # Haal de weergavetitel op uit de figuur als deze bestaat, en wis deze daarna uit de figuur om overlapping te voorkomen.
    plot_titel = "Kanskromme van de geprojecteerde fout"
    if fig._suptitle is not None and fig._suptitle.get_text():
        plot_titel = fig._suptitle.get_text()
        fig.suptitle("")

    for ax in fig.axes:
        if ax.get_title():
            plot_titel = ax.get_title()
            ax.set_title("")

        # Zorg dat de legenda netjes binnen de grafiekranden valt zonder de curves te snijden.
        legend = ax.get_legend()
        if legend is not None:
            legend.set_bbox_to_anchor((1.0, 1.0))

        # Geef de y-as iets meer ruimte aan de bovenkant zodat interne annotatieteksten niet buiten de grafiek vallen.
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max * 1.15)

    # Pas de lay-out van de overgebleven elementen in de figuur aan.
    fig.tight_layout()

    # Toon de titel keurig gecentreerd boven de grafiek via Streamlit.
    st.markdown(
        f"<h3 style='text-align: center; margin-bottom: 15px;'>{plot_titel}</h3>",
        unsafe_allow_html=True,
    )
    st.pyplot(fig)
    plt.close(fig)


_PROJ_SCENARIOS = ("optimistisch", "verwacht", "pessimistisch")


def _proj_samenvatting_tabel(res: dict) -> pd.DataFrame:
    """Samenvatting per scenario, in NL-notatie."""
    sam = res["samenvatting"]
    return pd.DataFrame({
        "scenario": [
            scenario_label(s, res["invoer"]["pessimistisch_zekerheid"])
            for s in sam["scenario"]
        ],
        "max fout (\u20ac)": [_nl(x, 2) for x in sam["max_fout_geld"]],
        "materialiteit (\u20ac)": [_nl(x, 2) for x in sam["materialiteit_geld"]],
        "onder materialiteit": ["nee" if x else "ja" for x in sam["overschreden"]],
    })


def _proj_strata_tabel(res: dict) -> pd.DataFrame:
    """Tabel per stratum met de scenario's en de marge, in NL-notatie."""
    st_ = res["strata"]
    optimistisch = res["samenvatting"].set_index("scenario").loc["optimistisch"]
    tekst_overschreden = (
        "al overschreden, ook zonder extra fouten"
        if optimistisch["overschreden"]
        else "overschreden door verwachte fouten in andere strata"
    )
    return pd.DataFrame({
        "naam": st_["naam"],
        "n gepland": [_nl(x, 0) for x in st_["n_laag"]],
        "n tot nu": [_nl(x, 0) for x in st_["n_tot_nu"]],
        "k tot nu": [_nl(x, 2) for x in st_["k_tot_nu"]],
        "p rest": [_nl(x, 4) for x in st_["p_rest"]],
        "k geen verdere fouten": [_nl(x, 2) for x in st_["k_optimistisch"]],
        "k extrapolatie": [_nl(x, 2) for x in st_["k_verwacht"]],
        "extra foutloze posten (HARo)": [
            _nl(x, 0) for x in st_["extra_foutloze_posten"]
        ],
        "max extra fouten in de rest": [
            _nl(x, 0) if not pd.isna(x) else tekst_overschreden
            for x in st_["max_extra_k"]
        ],
        "marge t.o.v. extrapolatie": [
            "" if pd.isna(x) else _nl(x, 1) for x in st_["marge_boven_verwacht"]
        ],
    })


def _bereken_projectie(zekerheid, model, granulariteit, kwantiel, totaal_mat) -> None:
    """Lees de projectietabel, rekent door en zet het resultaat in de sessiestatus."""
    num = st.session_state.proj_df_saved.copy()
    ongeldig = []
    for kol in _PROJ_GETALKOLOMMEN:
        ruw = num[kol]
        geparsed = pd.to_numeric(_parse_nl_kolom(ruw), errors="coerce").astype(float)
        gevuld = ruw.notna() & (ruw.astype(str).str.strip() != "")
        fout = gevuld & geparsed.isna()
        for naam, w in zip(num["naam"][fout], ruw[fout], strict=True):
            ongeldig.append(f"stratum '{naam}', veld '{kol}' (\"{w}\")")
        num[kol] = geparsed
    if ongeldig:
        st.session_state.proj_error = "Geen geldig getal: " + "; ".join(ongeldig) + "."
        return
    df_naam = num.dropna(subset=["naam"]).loc[lambda d: d["naam"].str.strip() != ""]
    verplicht = ["waarde_laag", "n_laag", "n_tot_nu", "k_tot_nu"]
    if df_naam.empty:
        st.session_state.proj_error = (
            "Vul minimaal \u00e9\u00e9n stratum in met een naam en de bijbehorende waarden."
        )
        return
    ontbreekt = df_naam[verplicht].isna().any(axis=1)
    if ontbreekt.any():
        namen = ", ".join(df_naam.loc[ontbreekt, "naam"])
        st.session_state.proj_error = (
            "Ontbrekende waarden (waarde laag, n_laag, n_tot_nu of k_tot_nu) "
            f"bij stratum: {namen}."
        )
        return
    schoon = df_naam.reset_index(drop=True).assign(
        waarde_hoog=lambda d: d["waarde_hoog"].fillna(0),
        fout_hoog=lambda d: d["fout_hoog"].fillna(0),
        ihr=lambda d: d["ihr"].str.upper(),
        ibr=lambda d: d["ibr"].str.upper(),
        car=lambda d: d["car"].str.upper(),
    )
    populatie = schoon["waarde_laag"] + schoon["waarde_hoog"]
    schoon["materialiteit"] = [
        0.01
        if pd.isna(m)
        else (m / pop if m > 1 and pop > 0 else m)
        for m, pop in zip(schoon["materialiteit"], populatie, strict=True)
    ]
    if totaal_mat is None:
        materialiteit_geld = None
    elif totaal_mat > 1:
        materialiteit_geld = totaal_mat
    else:
        materialiteit_geld = totaal_mat * float(populatie.sum())
    try:
        with st.spinner("Projectie wordt berekend..."):
            res = projecteer_geldsteek_gestratificeerd(
                schoon,
                model=model,
                zekerheid=zekerheid,
                granulariteit=granulariteit,
                pessimistisch_zekerheid=kwantiel,
                materialiteit_geld=materialiteit_geld,
            )
    except ValueError as e:
        st.session_state.proj_error = f"Fout bij de berekening: {e}"
        return
    st.session_state.proj_res = res
    st.session_state.proj_rapport_invoer = schoon.copy()
    st.session_state.proj_rapport_pdf = None
    st.session_state.proj_error = None
    st.session_state.proj_subtab_index = 1


def _toon_proj_resultaat(res: dict) -> None:
    """Toon de samenvatting, de tabel per stratum en de kanskromme van een projectie."""
    kwantiel = res["invoer"]["pessimistisch_zekerheid"]
    st.caption(
        "Dit is een projectie, geen evaluatie van de afgeronde steekproef. De "
        "scenario's zeggen hoe de uitkomst eruit kan zien, niet hoe waarschijnlijk "
        "die is. De extrapolatie neemt aan dat de rest van de posten "
        "dezelfde foutfractie heeft als het al beoordeelde deel; bij een "
        "steekproef per tranche (bijvoorbeeld per maand) is dat een zware aanname."
    )
    st.table(_proj_samenvatting_tabel(res))
    st.caption(
        f"Pessimistisch ({_nl(kwantiel * 100, 0)}%-grens): we nemen aan dat de "
        f"werkelijke fout gelijk is aan de {_nl(kwantiel * 100, 0)}%-grens van de "
        "gezamenlijke verdeling van de huidige stand. De verdeling van de "
        "extrapolatie aan het einde is opgeschoven met het verschil tussen die "
        "grens en het gezamenlijke gemiddelde van de huidige stand "
        f"(\u20ac {_nl(res['verschuiving_populatie'], 2)}), vermenigvuldigd met "
        f"het aandeel van de nog te beoordelen posten ({_nl(res['aandeel_rest'], 2)}); "
        f"de verschuiving is \u20ac {_nl(res['verschuiving_pessimistisch'], 2)}. "
        "De spreiding is altijd die van de Beta-verdeling, ook bij het "
        "Poisson-model. Het is een stresstest (wat als het tegenvalt) en geen "
        "kans. De extra foutloze posten van het HARo tellen mee in de berekening."
    )
    st.markdown("#### per stratum")
    st.dataframe(_proj_strata_tabel(res), hide_index=True, width="stretch")
    st.caption(
        "Max extra fouten in de rest: het grootste aantal extra fouten in de nog te "
        "beoordelen posten van dit stratum waarbij de maximale fout niet boven de "
        "materialiteit komt, terwijl de andere strata hun verwachte aantal fouten "
        "houden. De marges van de strata zijn niet tegelijk beschikbaar: gebruikt "
        "het ene stratum zijn marge, dan krimpt die van de andere."
    )
    scenario = st.radio(
        "kanskromme voor scenario",
        list(_PROJ_SCENARIOS),
        format_func=lambda x: scenario_label(x, kwantiel),
        index=_PROJ_SCENARIOS.index("verwacht"),
        horizontal=True,
        key="proj_scenario",
    )
    try:
        _toon_kanskromme_eval(
            res["evaluaties"][scenario],
            toon_waarden=True,
            materialiteit_geld=float(res["materialiteit_geld"]),
        )
    except Exception as e:
        st.error(f"Fout bij het weergeven van de resultaten: {e}")
    _toon_proj_rapport(res)


def _toon_proj_rapport(res: dict) -> None:
    """Knoppen voor het PDF-rapport van de projectie (momentopname van de invoer)."""
    invoer = st.session_state.proj_rapport_invoer
    if invoer is None:
        return
    st.markdown("#### PDF-rapport")
    if maak_projectie_rapport_pdf is None:
        st.caption(
            "Voor een PDF-rapport is het pakket \u2018reportlab\u2019 "
            "nodig (`pip install auditstat[pdf]`)."
        )
        return
    if st.button("PDF-rapport maken", key="proj_rapport_maken"):
        try:
            with st.spinner("Rapport wordt opgebouwd\u2026"):
                st.session_state.proj_rapport_pdf = maak_projectie_rapport_pdf(
                    res, invoer
                )
        except Exception as e:  # noqa: BLE001 - toon elke fout aan de gebruiker
            st.session_state.proj_rapport_pdf = None
            st.error(f"Het rapport kon niet worden gemaakt: {e}")
    if st.session_state.proj_rapport_pdf is not None:
        st.download_button(
            "PDF-rapport downloaden",
            data=st.session_state.proj_rapport_pdf,
            file_name="projectie_rapport.pdf",
            mime="application/pdf",
            key="proj_rapport_download",
            help=(
                "Bevat de instellingen, de invoer, de scenario's, de marge per "
                "stratum en de kanskromme van alle drie de scenario's."
            ),
        )
        _toon_lokaal_opslaan(
            "lok_dl_proj_pdf",
            st.session_state.proj_rapport_pdf,
            "projectie_rapport.pdf",
        )


def _toon_eval_rapport(res: dict) -> None:
    """Knoppen voor het PDF-rapport van de evaluatie (momentopname van de instellingen)."""
    instellingen = st.session_state.eval_rapport_instellingen
    if instellingen is None:
        return
    st.markdown("#### PDF-rapport")
    if maak_evaluatie_rapport_pdf is None:
        st.caption(
            "Voor een PDF-rapport is het pakket \u2018reportlab\u2019 "
            "nodig (`pip install auditstat[pdf]`)."
        )
        return
    if st.button("PDF-rapport maken", key="eval_rapport_maken"):
        try:
            with st.spinner("Rapport wordt opgebouwd\u2026"):
                st.session_state.eval_rapport_pdf = maak_evaluatie_rapport_pdf(
                    res, instellingen
                )
        except Exception as e:  # noqa: BLE001 - toon elke fout aan de gebruiker
            st.session_state.eval_rapport_pdf = None
            st.error(f"Het rapport kon niet worden gemaakt: {e}")
    if st.session_state.eval_rapport_pdf is not None:
        st.download_button(
            "PDF-rapport downloaden",
            data=st.session_state.eval_rapport_pdf,
            file_name="evaluatie_rapport.pdf",
            mime="application/pdf",
            key="eval_rapport_download",
            help="Bevat de instellingen, de invoer, de uitkomsten en de kanskromme.",
        )
        _toon_lokaal_opslaan(
            "lok_dl_eval_pdf",
            st.session_state.eval_rapport_pdf,
            "evaluatie_rapport.pdf",
        )


STAPP_VARIANTEN = {
    "even grote posten, dezelfde taint k/n, eventueel \u00e9\u00e9n hoogpost (zoals in de uitleg)": "gelijke_posten",
    "gelijke taints, \u00e9\u00e9n hoogpost (voor vergelijking met Stapp)": "gelijk",
    "enkele foute posten, meerdere hoogposten (realistischer)": "gespreid",
}


def _kies_stapp_variant(sleutel: str) -> str:
    """Keuze van de variant; geeft 'gelijke_posten', 'gelijk' of 'gespreid'."""
    label = st.radio(
        "variant",
        list(STAPP_VARIANTEN),
        key=sleutel,
        help="Even grote posten: zoals beschreven in de uitleg; alle posten van "
        "het laagstratum zijn even groot (hele euro's) en hebben dezelfde "
        "taint k/n, niet afgerond. Gelijke taints: elke getrokken laagpost krijgt dezelfde taint "
        "(k/n) en het hoogstratum is \u00e9\u00e9n post, zodat elke manier "
        "waarop Stapp de taints samenvat dezelfde k geeft. Gespreid: enkele "
        "foute posten met verschillende taints en meerdere hoogposten.",
    )
    return STAPP_VARIANTEN[label]


def _stapp_maak_en_toon(invoer, instellingen, referentie, p) -> None:
    """Aantallen, seed, knop en resultaat van een Stapp-voorbeeld."""
    variant = _kies_stapp_variant(f"{p}_variant")
    sleutel = abs(hash((tuple(invoer["naam"]), tuple(invoer["n_laag"]), variant)))
    voorstel = standaard_aantallen(invoer, variant)
    st.markdown("#### aantal posten in de massa")
    st.caption(
        "Het aantal posten waaruit wordt getrokken. Bij de variant even grote "
        "posten is elke laagpost even groot (hele euro's) en moet het aantal "
        "groter zijn dan n_laag; de niet-getrokken posten tellen op tot "
        "waarde_laag. Anders zijn de bedragen fictief (lognormaal, in hele "
        "centen) en tellen ze op tot de waarde van het stratum. Het "
        "hoogstratum wordt volledig beoordeeld."
    )
    aantallen = st.data_editor(
        voorstel,
        key=f"{p}_aantallen_{sleutel}",
        hide_index=True,
        width="stretch",
        disabled=["naam"] + (["aantal_massa_hoog"] if variant in ("gelijk", "gelijke_posten") else []),
        column_config={
            "naam": "stratum",
            "aantal_massa_laag": st.column_config.NumberColumn(
                "posten in massa (laag)", min_value=1, step=1,
                help="Moet minstens n_laag zijn.",
            ),
            "aantal_massa_hoog": st.column_config.NumberColumn(
                "posten in massa (hoog)", min_value=0, step=1,
                help="Posten in het hoogstratum; alle worden beoordeeld.",
            ),
        },
    )
    seed = st.number_input(
        "seed", min_value=0, value=1, step=1, key=f"{p}_seed",
        help="Dezelfde seed en invoer geven hetzelfde voorbeeld.",
    )
    if st.button("voorbeeld maken", key=f"{p}_maken"):
        try:
            with st.spinner("Voorbeeld wordt gemaakt\u2026"):
                v = genereer_voorbeeld_stapp(
                    invoer,
                    aantallen=aantallen,
                    instellingen=instellingen,
                    seed=int(seed),
                    variant=variant,
                )
                pdf = None
                if maak_evaluatie_rapport_pdf is not None:
                    pdf = maak_evaluatie_rapport_pdf(v["resultaat"], v["instellingen"])
                st.session_state.stapp_voorbeeld = {
                    "voorbeeld": v,
                    "zip": maak_voorbeeld_zip(v, pdf),
                    "pdf": pdf is not None,
                    "max_fout_oorspronkelijk": referentie,
                }
        except Exception as e:  # noqa: BLE001 - toon elke fout aan de gebruiker
            st.session_state.stapp_voorbeeld = None
            st.error(f"Het voorbeeld kon niet worden gemaakt: {e}")
    uit = st.session_state.stapp_voorbeeld
    if uit is None:
        return
    v = uit["voorbeeld"]
    st.markdown("#### resultaat")
    c1, c2, c3 = st.columns(3)
    c1.metric("posten in massa", _nl(len(v["massa"]), 0))
    c2.metric("posten getrokken en geevalueerd", _nl(len(v["getrokken"]), 0))
    c3.metric(
        "maximale fout op de bestanden (\u20ac)",
        _nl(float(v["resultaat"]["max_fout_convolutie_geld"]), 2),
        help="Berekend met de gerealiseerde waarden uit de bestanden; door het "
        "afronden op centen wijkt dit iets af van de evaluatie van de invoertabel"
        + (
            f" ({_nl(uit['max_fout_oorspronkelijk'], 2)})."
            if uit["max_fout_oorspronkelijk"] is not None
            else "."
        ),
    )
    st.dataframe(v["strata"], hide_index=True, width="stretch")
    if not uit["pdf"]:
        st.caption("Zonder \u2018reportlab\u2019 bevat de zip geen PDF-rapport.")
    st.download_button(
        "voorbeeld downloaden (zip)",
        data=uit["zip"],
        file_name="voorbeeld_stapp.zip",
        mime="application/zip",
        key=f"{p}_download",
        help="Bevat per stratum een massa_<stratum>.csv (bij de varianten gelijk en even grote posten met bedrag_fout per post, anders ook getrokken_<stratum>.csv), voorbeeld.json en rapport.pdf.",
    )
    _toon_lokaal_opslaan(f"lok_dl_{p}_zip", uit["zip"], "voorbeeld_stapp.zip")




def _toon_stapp_reeks() -> None:
    """Niveau 3: meerdere Stapp-voorbeelden uit een tabel met parametersets."""
    st.markdown("#### instellingen voor alle voorbeelden")
    c1, c2, c3, c4 = st.columns(4)
    zekerheid = c1.number_input("zekerheid", 0.5, 0.999, 0.95, 0.01, key="stapp3_zekerheid")
    model = c2.selectbox("model", ["binomiaal", "poisson"], key="stapp3_model")
    gran = c3.number_input("granulariteit", 1000, value=10_000, step=1000, key="stapp3_gran")
    seed = c4.number_input(
        "seed", 0, value=1, step=1, key="stapp3_seed",
        help="Voorbeeld i gebruikt seed + i; de parametertabel gebruikt deze seed ook.",
    )
    variant = _kies_stapp_variant("stapp3_variant")
    st.markdown("#### bereiken voor de parametertabel")
    st.caption(
        "Elke parameter wordt per voorbeeld willekeurig gekozen binnen "
        "[minimum, maximum]. De tabel is daarna nog te bewerken."
    )
    aantal = st.number_input(
        "aantal voorbeelden", 1, MAX_VOORBEELDEN, 5, 1, key="stapp3_aantal"
    )
    standaard = {
        "aantal_strata": (1, 4, "aantal strata", 1.0),
        "waarde_totaal": (1_000_000.0, 50_000_000.0, "totale waarde (\u20ac)", 1_000_000.0),
        "n_per_stratum": (40, 200, "n per stratum", 10.0),
        "foutfractie": (0.0, 0.03, "foutfractie laag", 0.005),
        "aandeel_hoog": (0.0, 0.15, "aandeel hoogstratum", 0.01),
        "fout_hoog_aandeel": (0.0, 0.05, "foutaandeel hoogstratum", 0.01),
    }
    bereiken = {}
    for naam, (lo, hi, label, stap) in standaard.items():
        k1, k2, k3 = st.columns([2, 1, 1])
        k1.markdown(f"**{label}**")
        mn = k2.number_input("min", value=float(lo), step=stap, key=f"stapp3_{naam}_min", label_visibility="collapsed")
        mx = k3.number_input("max", value=float(hi), step=stap, key=f"stapp3_{naam}_max", label_visibility="collapsed")
        bereiken[naam] = (mn, mx)
    if st.button("parametertabel maken", key="stapp3_tabel_maken"):
        try:
            st.session_state.stapp3_tabel = maak_parametertabel_willekeurig(
                int(aantal), bereiken, int(seed)
            )
            st.session_state.stapp3_zip = None
        except ValueError as e:
            st.error(str(e))
    tabel = st.session_state.stapp3_tabel
    if tabel is None:
        return
    st.markdown("#### parametersets")
    bewerkt = st.data_editor(
        tabel,
        key=f"stapp3_editor_{abs(hash(tabel.to_json()))}",
        hide_index=True,
        width="stretch",
        column_config={
            "ihr": st.column_config.SelectboxColumn("ihr", options=["H", "M", "L"]),
            "ibr": st.column_config.SelectboxColumn("ibr", options=["H", "M", "L"]),
            "car": st.column_config.SelectboxColumn("car", options=["H", "M", "L"]),
        },
    )
    if st.button("voorbeelden maken", key="stapp3_maken"):
        voortgang = st.progress(0.0, text="Voorbeelden worden gemaakt\u2026")
        try:
            st.session_state.stapp3_zip = genereer_voorbeeldreeks(
                bewerkt,
                {"zekerheid": float(zekerheid), "model": model, "granulariteit": int(gran)},
                int(seed),
                maak_pdf=maak_evaluatie_rapport_pdf,
                variant=variant,
                voortgang=lambda f: voortgang.progress(f, text="Voorbeelden worden gemaakt\u2026"),
            )
        except Exception as e:  # noqa: BLE001 - toon elke fout aan de gebruiker
            st.session_state.stapp3_zip = None
            st.error(f"De voorbeelden konden niet worden gemaakt: {e}")
        voortgang.empty()
    if st.session_state.stapp3_zip is not None:
        st.success(f"{len(bewerkt)} voorbeelden gemaakt.")
        st.download_button(
            "voorbeelden downloaden (zip)",
            data=st.session_state.stapp3_zip,
            file_name="voorbeelden_stapp.zip",
            mime="application/zip",
            key="stapp3_download",
            help="Een map per voorbeeld (massa_<stratum>.csv, getrokken_<stratum>.csv, voorbeeld.json, "
            "rapport.pdf) en overzicht.csv met parameters en uitkomsten.",
        )
        _toon_lokaal_opslaan("lok_dl_stapp3_zip", st.session_state.stapp3_zip, "voorbeelden_stapp.zip")


def _toon_stapp_voorbeeld() -> None:
    """Modus 'testvoorbeeld voor Stapp': massa, getrokken posten en rapport."""
    _kol_kop, _kol_uitleg, _ = st.columns([3, 1, 4], vertical_alignment="bottom")
    _kol_kop.subheader("testvoorbeeld voor Stapp")
    # De tekst staat in uitleg_stapp_voorbeeld.qmd (gewoon te bewerken).
    with _kol_uitleg.popover("uitleg"):
        try:
            _stapp_tekst = (
                Path(__file__).parent / "uitleg_stapp_voorbeeld.qmd"
            ).read_text(encoding="utf-8")
            # Het qmd bevat figuurblokken; de app tekent die zelf (op label).
            _stapp_figuren = {
                "fig-werkverdeling-stapp": teken_werkverdeling_stapp,
                "fig-vergelijking-stapp": teken_vergelijking_stapp,
            }
            _stapp_delen = re.split(r"(```\{python\}.*?```)", _stapp_tekst, flags=re.S)
            _stapp_fignr = 0
            for _deel in _stapp_delen:
                if _deel.startswith("```{python}"):
                    _lbl = re.search(r"#\|\s*label:\s*(\S+)", _deel)
                    _cap = re.search(r'#\|\s*fig-cap:\s*"(.*)"', _deel)
                    _teken = _stapp_figuren.get(_lbl.group(1)) if _lbl else None
                    if _teken is not None:
                        _stapp_fignr += 1
                        _fig_stapp = _teken()
                        st.pyplot(_fig_stapp)
                        if _cap:
                            st.caption(f"Figuur {_stapp_fignr}: {_cap.group(1)}")
                        plt.close(_fig_stapp)
                else:
                    st.markdown(_deel)
        except OSError:
            st.warning("Het bestand uitleg_stapp_voorbeeld.qmd is niet gevonden.")
    st.caption(
        "Maakt een fictief voorbeeld voor Stapp: een massabestand (id, bedrag; "
        "bij de varianten even grote posten en gelijk ook bedrag_fout per post, want Stapp trekt zelf; "
        "bij variant gespreid een apart bestand met de getrokken en "
        "geevalueerde posten) en een PDF-rapport van deze app, samen in een zip. "
        "Niveau 1: gebaseerd op de invoertabel van de laatste evaluatie. "
        "Niveau 2: de invoertabel wordt uit parameters gemaakt. Niveau 3: "
        "meerdere voorbeelden uit een reeks parameters, in een zip."
    )
    niveau = st.radio(
        "niveau",
        ["1. uit de laatste evaluatie", "2. uit parameters", "3. meerdere voorbeelden"],
        horizontal=True,
        key="stapp_niveau",
    )
    if niveau.startswith("1"):
        res = st.session_state.eval_res
        instellingen = st.session_state.eval_rapport_instellingen
        if res is None or instellingen is None:
            st.info(
                "Voer eerst een evaluatie uit in de modus \u2018evaluatie\u2019; "
                "het voorbeeld wordt daarop gebaseerd."
            )
            return
        _stapp_maak_en_toon(
            res["steekproeven"],
            instellingen,
            float(res["max_fout_convolutie_geld"]),
            "stapp1",
        )
        return

    if niveau.startswith("3"):
        _toon_stapp_reeks()
        return

    st.markdown("#### parameters")
    c1, c2, c3 = st.columns(3)
    aantal_strata = c1.number_input("aantal strata", 1, 10, 3, 1, key="stapp2_strata")
    waarde_totaal = c2.number_input(
        "totale waarde populatie (\u20ac)", 1.0, value=10_000_000.0, step=100_000.0,
        key="stapp2_waarde",
        help="Wordt over de strata verdeeld met gewichten 1/i (stratum A is het grootst).",
    )
    n_per = c3.number_input(
        "n per stratum (laag)", 1, value=80, step=10, key="stapp2_n"
    )
    c4, c5, c6 = st.columns(3)
    foutfractie = c4.number_input(
        "foutfractie laagstratum", 0.0, 1.0, 0.01, 0.005, format="%.4f",
        key="stapp2_fout",
        help="k per stratum is n maal deze fractie (som van de foutfracties).",
    )
    aandeel_hoog = c5.number_input(
        "aandeel hoogstratum", 0.0, 0.99, 0.0, 0.05, key="stapp2_hoog",
        help="Deel van de waarde van elk stratum dat hoogstratum is (volledig beoordeeld).",
    )
    fout_hoog = c6.number_input(
        "fout in hoogstratum (aandeel)", 0.0, 1.0, 0.0, 0.01, key="stapp2_fouthoog",
        help="Deel van de waarde van het hoogstratum dat fout is.",
    )
    c7, c8, c9, c10 = st.columns(4)
    mat = c7.number_input(
        "materialiteit (fractie)", 0.0001, 0.99, 0.01, 0.005, format="%.4f",
        key="stapp2_mat",
    )
    ihr = c8.selectbox("ihr", ["H", "M", "L"], key="stapp2_ihr")
    ibr = c9.selectbox("ibr", ["H", "M", "L"], key="stapp2_ibr")
    car = c10.selectbox("car", ["H", "M", "L"], key="stapp2_car")
    c11, c12, c13 = st.columns(3)
    zekerheid = c11.number_input(
        "zekerheid", 0.5, 0.999, 0.95, 0.01, key="stapp2_zekerheid"
    )
    model = c12.selectbox("model", ["binomiaal", "poisson"], key="stapp2_model")
    gran = c13.number_input(
        "granulariteit", 1000, value=10_000, step=1000, key="stapp2_gran"
    )
    try:
        invoer = maak_invoertabel_uit_parameters(
            int(aantal_strata), float(waarde_totaal), int(n_per), float(foutfractie),
            float(aandeel_hoog), float(fout_hoog), float(mat), ihr, ibr, car,
        )
    except ValueError as e:
        st.error(str(e))
        return
    st.markdown("#### gegenereerde invoertabel")
    st.dataframe(invoer, hide_index=True, width="stretch")
    _stapp_maak_en_toon(
        invoer,
        {"zekerheid": float(zekerheid), "model": model, "granulariteit": int(gran)},
        None,
        "stapp2",
    )


def _toon_eval_projectie() -> None:
    """Modus 'geprojecteerde eindevaluatie' van het evaluatietabblad."""
    col_inst, col_hoofd = st.columns([1, 3])

    with col_inst:
        st.subheader("instellingen")
        conf_text = st.text_input(
            "zekerheid",
            value="0,95",
            help="De gewenste statistische zekerheid (bijv. 0,95 = 95%).",
            key="proj_conf_text",
        )
        model = st.radio(
            "model", ["binomiaal", "poisson"], horizontal=True, key="proj_model"
        )
        gran_text = st.text_input(
            "granulariteit",
            value="10.000",
            help="Aantal stappen voor de FFT-berekening. Meer is nauwkeuriger maar trager.",
            key="proj_gran_text",
        )
        kwantiel_text = st.text_input(
            "zekerheid pessimistisch scenario",
            value="0,65",
            help="In het pessimistische scenario is de werkelijke fout gelijk aan de "
            "gezamenlijke grens van de huidige stand bij deze zekerheid "
            "(tussen 0 en 1).",
            key="proj_kwantiel_text",
        )
        mat_text = st.text_input(
            "totale materialiteit (optioneel)",
            value="",
            help="Fractie als <= 1 (van de totale populatie), anders een bedrag in "
            "euro's. Leeg: de som van de materialiteit per stratum uit de tabel.",
            key="proj_mat_text",
        )
        knop = st.button("bereken projectie", type="primary", key="run_proj")
        _toon_strata_csv("projectie")

    with col_hoofd:
        subtab = st.radio(
            "Subtab projectie",
            ["1. invoertabel", "2. resultaten"],
            index=st.session_state.proj_subtab_index,
            horizontal=True,
            label_visibility="collapsed",
        )
        st.session_state.proj_subtab_index = 0 if subtab == "1. invoertabel" else 1

        if st.session_state.proj_subtab_index == 0:
            if st.session_state.proj_error:
                st.error(st.session_state.proj_error)
            st.caption(
                "Vul per stratum in hoeveel posten gepland zijn (n_laag), hoeveel er tot "
                "nu toe zijn beoordeeld (n_tot_nu) en hoeveel fouten daarbij zijn "
                "gevonden (k_tot_nu, som van de foutfracties). p_rest is optioneel: de "
                "foutfractie die je aanneemt voor de rest van dat stratum; leeg betekent "
                "de waargenomen fractie k_tot_nu / n_tot_nu. Rijen zonder naam worden "
                "genegeerd."
            )
            st.data_editor(
                st.session_state.proj_df_saved,
                width="stretch",
                num_rows="dynamic",
                key=f"proj_tabel_{st.session_state.proj_tabel_key}",
                on_change=on_proj_tabel_change,
                column_config={
                    "naam": st.column_config.TextColumn(
                        "naam", help="Unieke naam van het stratum."
                    ),
                    "waarde_laag": st.column_config.TextColumn(
                        "waarde laag (\u20ac)",
                        help=(
                            "Totale geldswaarde van het laagstratum over de hele "
                            "periode (bijvoorbeeld het hele jaar), dus niet alleen "
                            "het deel dat tot nu toe is beoordeeld of geboekt."
                        ),
                    ),
                    "n_laag": st.column_config.TextColumn(
                        "n_laag",
                        help="Geplande totale aantal posten uit het laagstratum (geheel).",
                    ),
                    "n_tot_nu": st.column_config.TextColumn(
                        "n_tot_nu",
                        help="Aantal posten dat tot nu toe is beoordeeld (geheel; niet "
                        "meer dan n_laag). Tel alleen beoordeelde posten, want "
                        "dat zijn de posten waaruit de k, de som van de "
                        "foutfracties, wordt vastgesteld.",
                    ),
                    "k_tot_nu": st.column_config.TextColumn(
                        "k_tot_nu",
                        help="Som van de geconstateerde foutfracties van de tot nu toe "
                        "beoordeelde posten (niet meer dan n_tot_nu).",
                    ),
                    "p_rest": st.column_config.TextColumn(
                        "p_rest (optioneel)",
                        help="Foutfractie die je aanneemt voor de nog te beoordelen "
                        "posten van dit stratum, tussen 0 en 1. Leeg: de waargenomen "
                        "fractie k_tot_nu / n_tot_nu. Verplicht als n_tot_nu 0 is.",
                    ),
                    "waarde_hoog": st.column_config.TextColumn(
                        "waarde hoog (\u20ac)",
                        help="Totale boekwaarde van het hoogstratum.",
                    ),
                    "fout_hoog": st.column_config.TextColumn(
                        "fout hoog (\u20ac)", help="Totaal foutbedrag van het hoogstratum."
                    ),
                    "ihr": st.column_config.SelectboxColumn(
                        "ihr",
                        help="Inherent risico van het laagstratum (H/M/L).",
                        options=RISK_OPTIES,
                        required=True,
                    ),
                    "ibr": st.column_config.SelectboxColumn(
                        "ibr",
                        help="Intern beheersingsrisico van het laagstratum (H/M/L).",
                        options=RISK_OPTIES,
                        required=True,
                    ),
                    "car": st.column_config.SelectboxColumn(
                        "car",
                        help="Cijferanalyserisico van het laagstratum (H/M/L).",
                        options=RISK_OPTIES,
                        required=True,
                    ),
                    "materialiteit": st.column_config.TextColumn(
                        "materialiteit totaal",
                        help="Totale materialiteit voor dit hele stratum (laag- en "
                        "hoogstratum samen). Fractie als <= 1 (bijv. 0,01), anders een "
                        "bedrag in euro's. De som over de strata is de toelaatbare fout "
                        "waarmee de projectie vergelijkt, tenzij links een totale "
                        "materialiteit is ingevuld.",
                    ),
                },
            )
        else:
            if st.session_state.proj_error:
                st.error(st.session_state.proj_error)
            elif st.session_state.proj_res is not None:
                _toon_proj_resultaat(st.session_state.proj_res)
            else:
                st.info(
                    "Vul de invoertabel in en klik op \u2018bereken projectie\u2019."
                )

    if knop:
        zekerheid = _parse_nl(conf_text)
        gran_raw = _parse_nl(gran_text)
        kwantiel = _parse_nl(kwantiel_text)
        totaal_mat = _parse_nl(mat_text) if mat_text.strip() else None
        fout = None
        if zekerheid is None or zekerheid < 0.5 or zekerheid >= 1.0:
            fout = "Voer een geldige zekerheid in tussen 0,50 en 0,999 (bijv. 0,95)."
        elif gran_raw is None or gran_raw < 100:
            fout = "Voer een geldige granulariteit in van minimaal 100 (bijv. 10.000)."
        elif kwantiel is None or not 0 < kwantiel < 1:
            fout = "Voer een zekerheid voor het pessimistische scenario in tussen 0 en 1 (bijv. 0,65)."
        elif mat_text.strip() and (totaal_mat is None or totaal_mat <= 0):
            fout = "De totale materialiteit moet leeg zijn of een positief getal."
        if fout:
            st.session_state.proj_error = fout
            st.session_state.proj_subtab_index = 0
        else:
            _bereken_projectie(
                zekerheid, model, int(gran_raw), kwantiel, totaal_mat
            )
        st.rerun()


with tab_eval:
    eval_modus = st.radio(
        "modus",
        ["evaluatie", "geprojecteerde eindevaluatie", "testvoorbeeld voor Stapp"],
        horizontal=True,
        key="eval_modus",
        help="Evaluatie: de uitkomst van een afgeronde steekproef. "
        "Geprojecteerde eindevaluatie: een verwachting voor een steekproef die nog loopt. "
        "Testvoorbeeld voor Stapp: bestanden en rapport om de uitkomsten van beide apps te vergelijken.",
    )
    if eval_modus == "testvoorbeeld voor Stapp":
        _toon_stapp_voorbeeld()
    elif eval_modus != "evaluatie":
        _toon_eval_projectie()
    else:
        col_inst, col_hoofd = st.columns([1, 3])

        with col_inst:
            st.subheader("instellingen")

            # Gebruik een tekstveld om de statistische zekerheid in Europese notatie op te vragen.
            strat_conf_text = st.text_input(
                "zekerheid",
                value="0,95",
                help="De gewenste statistische zekerheid (bijv. 0,95 = 95%).",
                key="strat_conf_text",
            )
            strat_conf = _parse_nl(strat_conf_text)

            strat_model = st.radio(
                "model", ["binomiaal", "poisson"], horizontal=True, key="strat_model"
            )

            # Gebruik een tekstveld om de granulariteit in Europese notatie op te vragen.
            strat_gran_text = st.text_input(
                "granulariteit",
                value="10.000",
                help="Aantal stappen voor de FFT-berekening. Meer is nauwkeuriger maar trager.",
                key="strat_gran_text",
            )
            strat_gran_raw = _parse_nl(strat_gran_text)
            strat_gran = int(strat_gran_raw) if strat_gran_raw is not None else 0

            strat_knop = st.button("bereken evaluatie", type="primary", key="run_strat")
            _toon_strata_csv("evaluatie")

        with col_hoofd:
            # Gebruik een horizontale keuzerondjes-widget om subtabs te simuleren die we programmatisch kunnen aansturen.
            eval_subtab = st.radio(
                "Subtab",
                ["1. invoertabel", "2. resultaten"],
                index=st.session_state.eval_subtab_index,
                horizontal=True,
                label_visibility="collapsed",
            )

            # Synchroniseer de subtab-index wanneer de gebruiker handmatig een keuze maakt.
            if eval_subtab == "1. invoertabel":
                st.session_state.eval_subtab_index = 0
            else:
                st.session_state.eval_subtab_index = 1

            if st.session_state.eval_subtab_index == 0:
                # Toon een foutmelding direct boven de tabel zodra een invoerfout is opgetreden in de callback.
                if st.session_state.eval_error:
                    st.error(st.session_state.eval_error)

                st.caption(
                    "Vul de strata in. Rijen zonder naam worden genegeerd. "
                    "Kolommen ihr, ibr, car: H = hoog, M = midden, L = laag."
                )

                # Toon de invoertabel gekoppeld aan de stabiele gespaarde sessiestructuur en de callback.
                st.data_editor(
                    st.session_state.eval_df_saved,
                    width="stretch",
                    num_rows="dynamic",
                    key=f"eval_tabel_{st.session_state.eval_tabel_key}",
                    on_change=on_eval_tabel_change,
                    column_config={
                        "naam": st.column_config.TextColumn(
                            "naam", help="Unieke naam van het stratum."
                        ),
                        "waarde_laag": st.column_config.TextColumn(
                            "waarde laag (€)",
                            help="Totale geldswaarde van het laagstratum.",
                        ),
                        "n_laag": st.column_config.TextColumn(
                            "n_laag",
                            help="Aantal posten getrokken uit het laagstratum; met andere woorden aantal gedane waarnemingen per toeval getrokken uit het laagstratum.",
                        ),
                        "k_laag": st.column_config.TextColumn(
                            "k_laag",
                            help="Som van de geconstateerde foutfracties (fracties: dus >= 0 en <= 1) van de getrokken posten.",
                        ),
                        "waarde_hoog": st.column_config.TextColumn(
                            "waarde hoog (€)",
                            help="Totale boekwaarde van het hoogstratum (= foutbedrag + goedbedrag, beide van het hoogstratum).",
                        ),
                        "fout_hoog": st.column_config.TextColumn(
                            "fout hoog (€)", help="Totaal foutbedrag van het hoogstratum."
                        ),
                        "ihr": st.column_config.SelectboxColumn(
                            "ihr",
                            help="Inherent risico van het laagstratum (H/M/L).",
                            options=RISK_OPTIES,
                            required=True,
                        ),
                        "ibr": st.column_config.SelectboxColumn(
                            "ibr",
                            help="Intern beheersingsrisico van het laagstratum (H/M/L).",
                            options=RISK_OPTIES,
                            required=True,
                        ),
                        "car": st.column_config.SelectboxColumn(
                            "car",
                            help="Cijferanalyserisico van het laagstratum (H/M/L).",
                            options=RISK_OPTIES,
                            required=True,
                        ),
                        "materialiteit": st.column_config.TextColumn(
                            "materialiteit totaal",
                            help="Totale materialiteit voor dit hele stratum (dus laagstratum en hoogstratum samen). Opgevat als fractie als <= 1 (bijv. 0,01) anders als bedrag in euro's (bijv. 75.000).",
                        ),
                    },
                )

            else:
                # Presenteer de foutmeldingen of de berekende resultaten op het scherm.
                if st.session_state.eval_error:
                    st.error(st.session_state.eval_error)
                elif st.session_state.eval_res is not None:
                    res = st.session_state.eval_res
                    try:
                        _toon_kanskromme_eval(res, toon_waarden=True)

                        st.table(
                            pd.DataFrame({
                                "metriek": ["mw fout", "max fout"],
                                "waarde": [
                                    f"\u20ac {_nl(res['mw_fout_convolutie_geld'], 2)}",
                                    f"\u20ac {_nl(res['max_fout_convolutie_geld'], 2)}",
                                ],
                            })
                        )
                    except Exception as e:
                        st.error(f"Fout bij het weergeven van de resultaten: {e}")
                    _toon_eval_rapport(res)
                else:
                    st.info(
                        "Vul de invoertabel in en klik op \u2018bereken evaluatie\u2019."
                    )

        # Verwerk de berekeningsactie zodra de gebruiker op de knop drukt.
        if strat_knop:
            # Controleer de invoervelden in het linkermenu op wiskundige validiteit.
            if strat_conf is None or strat_conf < 0.5 or strat_conf >= 1.0:
                st.error("Voer een geldige zekerheid in tussen 0,50 en 0,999 (bijv. 0,95).")
            elif strat_gran < 100:
                st.error(
                    "Voer een geldige granulariteit in van minimaal 100 (bijv. 10.000)."
                )
            else:
                # Filter de lege rijen uit de opgeslagen tabel en bereken de populatiewaarden.
                # Parseer de Nederlandse tekstkolommen naar numerieke waarden voor de berekening.
                _EVAL_NL_KOLOMREN = [
                    "waarde_laag",
                    "n_laag",
                    "k_laag",
                    "waarde_hoog",
                    "fout_hoog",
                    "materialiteit",
                ]
                eval_num = st.session_state.eval_df_saved.copy()
                for _kol in _EVAL_NL_KOLOMREN:
                    eval_num[_kol] = _parse_nl_kolom(eval_num[_kol])

                # Selecteer eerst alle rijen waar de auditor bewust een naam heeft ingevuld.
                df_met_naam = eval_num.dropna(subset=["naam"]).loc[
                    lambda d: d["naam"].str.strip() != ""
                ]

                # Controleer of er bij deze benoemde strata verplichte velden missen.
                mask_ontbrekend = (
                    df_met_naam[["waarde_laag", "n_laag", "k_laag"]].isna().any(axis=1)
                )

                if df_met_naam.empty:
                    st.session_state.eval_error = "Vul minimaal één stratum in met een naam en de bijbehorende waarden."
                elif mask_ontbrekend.any():
                    namen_fout = ", ".join(df_met_naam.loc[mask_ontbrekend, "naam"])
                    st.session_state.eval_error = f"Ontbrekende waarden (waarde laag, n_laag of k_laag) bij stratum: {namen_fout}."
                else:
                    # Alles is aanwezig, nu kunnen we veilig de afgeleide kolommen toewijzen.
                    df_clean = df_met_naam.reset_index(drop=True).assign(
                        waarde_hoog=lambda d: d["waarde_hoog"].fillna(0),
                        waarde_populatie=lambda d: (
                            d["waarde_laag"] + d["waarde_hoog"].fillna(0)
                        ),
                        ihr=lambda d: d["ihr"].str.upper(),
                        ibr=lambda d: d["ibr"].str.upper(),
                        car=lambda d: d["car"].str.upper(),
                        # --- Nieuw in tab_eval: reken absoluut bedrag om naar totale fractie ---
                        materialiteit=lambda d: d.apply(
                            lambda row: (
                                row["materialiteit"] / row["waarde_populatie"]
                                if row["materialiteit"] > 1 and row["waarde_populatie"] > 0
                                else row["materialiteit"]
                            ),
                            axis=1,
                        ),
                    )

                    # Valideer kolominvoer: negatieve waarden en andere grenzen.
                    if (df_clean["waarde_laag"] < 0).any():
                        namen = ", ".join(df_clean.loc[df_clean["waarde_laag"] < 0, "naam"])
                        st.error(f"waarde_laag is negatief bij: {namen}.")
                        st.stop()
                    if (df_clean["n_laag"] < 0).any():
                        namen = ", ".join(df_clean.loc[df_clean["n_laag"] < 0, "naam"])
                        st.error(f"n_laag is negatief bij: {namen}.")
                        st.stop()
                    if (df_clean["k_laag"] < 0).any():
                        namen = ", ".join(df_clean.loc[df_clean["k_laag"] < 0, "naam"])
                        st.error(f"k_laag is negatief bij: {namen}.")
                        st.stop()
                    if (df_clean["k_laag"] > df_clean["n_laag"]).any():
                        mask = df_clean["k_laag"] > df_clean["n_laag"]
                        namen = ", ".join(df_clean.loc[mask, "naam"])
                        st.error(f"k_laag mag niet groter zijn dan n_laag bij: {namen}.")
                        st.stop()
                    _mat = df_clean["materialiteit"].fillna(0)
                    if ((_mat <= 0) | (_mat >= 1)).any():
                        mask = (_mat <= 0) | (_mat >= 1)
                        namen = ", ".join(df_clean.loc[mask, "naam"])
                        st.error(
                            f"materialiteit moet een fractie in (0, 1) zijn bij: {namen}."
                        )
                        st.stop()
                    if (df_clean["waarde_hoog"] < 0).any():
                        namen = ", ".join(df_clean.loc[df_clean["waarde_hoog"] < 0, "naam"])
                        st.error(f"waarde_hoog is negatief bij: {namen}.")
                        st.stop()
                    _fout_hoog = df_clean["fout_hoog"].fillna(0)
                    if (_fout_hoog < 0).any():
                        namen = ", ".join(df_clean.loc[_fout_hoog < 0, "naam"])
                        st.error(f"fout_hoog is negatief bij: {namen}.")
                        st.stop()
                    if (_fout_hoog > df_clean["waarde_hoog"]).any():
                        mask = _fout_hoog > df_clean["waarde_hoog"]
                        namen = ", ".join(df_clean.loc[mask, "naam"])
                        st.error(f"fout_hoog is groter dan waarde_hoog bij: {namen}.")
                        st.stop()
                    try:
                        # Bereken de geconvolueerde resultaten via de rekenmotor.
                        res = evalueer_geldsteek_gestratificeerd(
                            df_clean,
                            model=strat_model,
                            zekerheid=strat_conf,
                            methode="FFT samen",
                            granulariteit=strat_gran,
                        )
                        st.session_state.eval_res = res
                        st.session_state.eval_rapport_instellingen = {
                            "zekerheid": strat_conf,
                            "model": strat_model,
                            "granulariteit": strat_gran,
                        }
                        st.session_state.eval_rapport_pdf = None
                        st.session_state.eval_error = None

                        # Schakel de actieve subtab-index over naar het resultatenvenster.
                        st.session_state.eval_subtab_index = 1
                    except Exception as e:
                        st.session_state.eval_error = f"Fout bij de berekening: {e}"

            # Herstart de scriptuitvoering om de tab-wissel visueel door te voeren.
            st.rerun()

# Configureer het vierde tabblad voor het plannen en live optimaliseren van gestratificeerde steekproeven.
def _bewaar_plan_rapport() -> None:
    """Bewaar een momentopname van het planningsresultaat voor het PDF-rapport."""
    st.session_state.plan_rapport = {
        "strata": st.session_state.plan_strata.copy(),
        "instellingen": {
            "materialiteit": st.session_state.plan_reken_mat,
            "zekerheid": st.session_state.plan_conf,
            "model": st.session_state.plan_model,
            "granulariteit": st.session_state.plan_granulariteit,
        },
        "status": " ".join(st.session_state.plan_status.split()),
    }
    st.session_state.plan_rapport_pdf = None


with tab_plan:
    col_inst, col_hoofd = st.columns([1, 3])

    with col_inst:
        st.subheader("instellingen")

        # Gebruik een tekstveld om de materialiteit in Europese notatie in te voeren.
        plan_mat_text = st.text_input(
            "materialiteit",
            value="0,01",
            help="De totale materialiteitsgrens opgevat als fractie als <= 1 (bijv. 0,01), anders als bedrag in euro’s (bijv. 73.600.000).",
            key="plan_mat_text",
        )
        plan_mat = _parse_nl(plan_mat_text)

        # Gebruik een tekstveld om de gewenste zekerheid in Europese notatie in te voeren.
        plan_conf_text = st.text_input(
            "zekerheid",
            value="0,95",
            help="De gewenste statistische zekerheid (bijv. 0,95 = 95%).",
            key="plan_conf_text",
        )
        plan_conf = _parse_nl(plan_conf_text)

        plan_model = st.radio(
            "model", ["binomiaal", "poisson"], horizontal=True, key="plan_model_input"
        )

        # Gebruik een tekstveld om de granulariteit in Europese notatie in te voeren.
        plan_gran_text = st.text_input(
            "granulariteit",
            value="10.000",
            help="Aantal stappen voor de FFT-berekeningen. Meer is nauwkeuriger maar trager.",
            key="plan_gran_text",
        )
        plan_gran_raw = _parse_nl(plan_gran_text)
        plan_gran = int(plan_gran_raw) if plan_gran_raw is not None else 0

        # Gebruik een selectie-schuifbalk om de live-vertraging direct te tonen met komma-notatie.
        plan_vertraging = st.select_slider(
            "live-vertraging (sec per optimalisatie- ofwel klimstap)",
            options=[
                0.0,
                0.05,
                0.1,
                0.15,
                0.2,
                0.25,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                1.0,
                1.2,
                1.5,
                2.0,
            ],
            value=0.3,
            format_func=lambda x: _nl(x, 2),
            key="plan_vertraging_input",
        )

        knop_col1, knop_col2 = st.columns(2)
        with knop_col1:
            start_knop = st.button(
                "bereken planning",
                type="primary",
                disabled=st.session_state.plan_berekening_actief,
                key="run_plan",
            )
        with knop_col2:
            stop_knop = st.button(
                "afbreken",
                type="secondary",
                disabled=not st.session_state.plan_berekening_actief,
                key="stop_plan",
            )

    with col_hoofd:
        # Presenteer de actuele status van de planningsberekening in een informatieve statusbalk.
        if st.session_state.plan_berekening_actief:
            st.info(st.session_state.plan_status)
        elif (
            "voltooid" in st.session_state.plan_status.lower()
            or "afgebroken" in st.session_state.plan_status.lower()
        ):
            st.success(st.session_state.plan_status)
        else:
            st.info(st.session_state.plan_status)

        st.caption(
            "Vul de witte velden (links) in en klik op \u2018bereken planning\u2019. "
            "De grijze velden (rechts) worden live ingevuld."
        )

        if st.session_state.plan_error:
            st.error(st.session_state.plan_error)

        # Toon de planningstabel gekoppeld aan de stabiele opgeslagen planningstructuur en de callback.
        st.data_editor(
            st.session_state.plan_tabel,
            width="stretch",
            num_rows="dynamic",
            key=f"plan_tabel_{st.session_state.plan_tabel_key}",
            on_change=on_plan_tabel_change,
            disabled=["n_laag", "n_laag_extra", "n_laag_tot"],
            column_config={
                "naam": st.column_config.TextColumn(
                    "naam", help="Unieke naam van het stratum."
                ),
                "waarde_laag": st.column_config.TextColumn(
                    "waarde laag (€)",
                    help="Totale geldswaarde van het laagstratum.",
                ),
                "verwachte_foutfractie": st.column_config.TextColumn(
                    "verwachte foutfractie laag",
                    help="De verwachte foutfractie binnen het laagstratum.",
                ),
                "ihr": st.column_config.SelectboxColumn(
                    "ihr",
                    help="Inherent risico van het laagstratum (H/M/L).",
                    options=RISK_OPTIES,
                    required=True,
                ),
                "ibr": st.column_config.SelectboxColumn(
                    "ibr",
                    help="Intern beheersingsrisico van het laagstratum (H/M/L).",
                    options=RISK_OPTIES,
                    required=True,
                ),
                "car": st.column_config.SelectboxColumn(
                    "car",
                    help="Cijferanalyserisico van het laagstratum (H/M/L).",
                    options=RISK_OPTIES,
                    required=True,
                ),
                "kosten": st.column_config.TextColumn(
                    "kosten per steek",
                    help="Relatieve kosten per steek (bijv. 1,0 voor standaard, 10,0 voor duur).",
                ),
                "waarde_hoog": st.column_config.TextColumn(
                    "waarde hoog (€)",
                    help="Totale boekwaarde van het hoogstratum (= foutbedrag + goedbedrag, beide van het hoogstratum).",
                ),
                "fout_hoog": st.column_config.TextColumn(
                    "fout hoog (€)",
                    help="Totaal foutbedrag van het hoogstratum.",
                ),
                "materialiteit": st.column_config.TextColumn(
                    "materialiteit totaal",
                    help="Totale materialiteit voor dit stratum. Opgevat als fractie als <= 1 (bijv. 0,01) anders als bedrag in euro's (bijv. 75.000).",
                ),
                "n_laag": st.column_config.NumberColumn(
                    "n_laag",
                    help="Basissteekproefomvang per stratum: het aantal steekproefwaarnemingen, alleen gebaseerd op verwachte foutfractie, materialiteit, IHR, IBR en CAR per stratum; en betreft alleen het laagstratum.",
                    disabled=True,
                ),
                "n_laag_extra": st.column_config.NumberColumn(
                    "n_laag_extra",
                    help="Extra uit te voeren waarnemingen, dus te trekken posten, in het laagstratum, toegevoegd door de klimoptimalisatie, om te zorgen dat de convolutie van de strata onder de algehele materialiteit zakt.",
                    disabled=True,
                ),
                "n_laag_tot": st.column_config.NumberColumn(
                    "n_laag_tot",
                    help="n_laag + n_laag_extra.",
                    disabled=True,
                ),
            },
        )

    with col_hoofd:
        if (
            st.session_state.plan_rapport is not None
            and not st.session_state.plan_berekening_actief
        ):
            if maak_plan_rapport_pdf is None:
                st.caption(
                    "Voor een PDF-rapport is het pakket \u2018reportlab\u2019 "
                    "nodig (`pip install auditstat[pdf]`)."
                )
            else:
                if st.button("PDF-rapport maken", key="plan_rapport_maken"):
                    try:
                        with st.spinner("Rapport wordt opgebouwd\u2026"):
                            st.session_state.plan_rapport_pdf = maak_plan_rapport_pdf(
                                st.session_state.plan_rapport["strata"],
                                st.session_state.plan_rapport["instellingen"],
                                status=st.session_state.plan_rapport["status"],
                            )
                    except Exception as e:  # noqa: BLE001 - toon elke fout aan de gebruiker
                        st.session_state.plan_rapport_pdf = None
                        st.error(f"Het rapport kon niet worden gemaakt: {e}")
                if st.session_state.plan_rapport_pdf is not None:
                    st.download_button(
                        "PDF-rapport downloaden",
                        data=st.session_state.plan_rapport_pdf,
                        file_name="planning_rapport.pdf",
                        mime="application/pdf",
                        key="plan_rapport_download",
                        help=(
                            "Bevat de instellingen, de invoer, de geplande "
                            "steekproefomvang per stratum en de kanskromme."
                        ),
                    )
                    _toon_lokaal_opslaan(
                        "lok_dl_plan_pdf",
                        st.session_state.plan_rapport_pdf,
                        "planning_rapport.pdf",
                    )

    # Initialiseer de live-optimalisatie wanneer de gebruiker op de startknop klikt.
    if start_knop:
        # Maak een kopie van de opgeslagen invoertabel om de oorspronkelijke strings te bewaren voor het terugschrijven.
        invoer_df = st.session_state.plan_tabel.copy()

        # Valideer of de handmatige invoervelden in het linkermenu correct en logisch zijn ingevuld.
        if plan_mat is None or plan_mat <= 0.0:
            st.error(
                "Voer een geldige materialiteit in groter dan 0 (bijv. 0,01 of 75.000)."
            )
            st.stop()
        if plan_conf is None or plan_conf < 0.5 or plan_conf >= 1.0:
            st.error("Voer een geldige zekerheid in tussen 0,50 en 0,999 (bijv. 0,95).")
            st.stop()
        if plan_gran < 100:
            st.error(
                "Voer een geldige granulariteit in van minimaal 100 (bijv. 10.000)."
            )
            st.stop()

        # Parseer Nederlandstalige tekstkolommen naar float voor berekeningen.
        _NL_KOLOMMEN = [
            "waarde_laag",
            "verwachte_foutfractie",
            "kosten",
            "waarde_hoog",
            "fout_hoog",
            "materialiteit",
        ]
        invoer_num = invoer_df.copy()
        for _kol in _NL_KOLOMMEN:
            invoer_num[_kol] = _parse_nl_kolom(invoer_num[_kol])

        # Zorg dat de kostenkolom gevuld is (fallback naar 1.0 als leeg):
        invoer_num["kosten"] = invoer_num["kosten"].fillna(1.0)

        # Selecteer eerst alle rijen waar de auditor bewust een naam heeft ingevuld.
        df_met_naam = invoer_num.dropna(subset=["naam"]).loc[
            lambda d: d["naam"].str.strip() != ""
        ]

        if df_met_naam.empty:
            st.error(
                "Vul minimaal één stratum in met een naam en de bijbehorende waarde_laag."
            )
            st.stop()

        # Protesteer hard als een benoemd stratum geen geldige waarde_laag heeft.
        if df_met_naam["waarde_laag"].isna().any():
            namen_fout = ", ".join(
                df_met_naam.loc[df_met_naam["waarde_laag"].isna(), "naam"]
            )
            st.error(f"Ontbrekende 'waarde laag' bij stratum: {namen_fout}.")
            st.stop()

        # Alles is aanwezig, nu kunnen we veilig de afgeleide kolommen toewijzen.
        df_clean = df_met_naam.reset_index(drop=True).assign(
            waarde_hoog=lambda d: d["waarde_hoog"].fillna(0),
            waarde_populatie=lambda d: d["waarde_laag"] + d["waarde_hoog"].fillna(0),
            ihr=lambda d: d["ihr"].str.upper(),
            ibr=lambda d: d["ibr"].str.upper(),
            car=lambda d: d["car"].str.upper(),
            kosten=lambda d: d["kosten"].fillna(1.0),
            # Reken absoluut bedrag om naar totale fractie.
            materialiteit=lambda d: d.apply(
                lambda row: (
                    row["materialiteit"] / row["waarde_populatie"]
                    if row["materialiteit"] > 1 and row["waarde_populatie"] > 0
                    else row["materialiteit"]
                ),
                axis=1,
            ),
        )

        # Bereken de effectieve rekenmaterialiteit.
        totale_pop_waarde = df_clean["waarde_populatie"].sum()
        reken_mat = (
            plan_mat / totale_pop_waarde
            if plan_mat > 1 and totale_pop_waarde > 0
            else plan_mat
        )

        # Valideer cross-constraint: materialiteit * waarde_populatie > fout_hoog per stratum.
        # Zonder positief budget resteert er niets voor het laagstratum.
        _fout_hoog_cc = df_clean["fout_hoog"].fillna(0)
        _budget_laag = (
            df_clean["materialiteit"] * df_clean["waarde_populatie"] - _fout_hoog_cc
        )
        _mask_cc = (df_clean["waarde_laag"] > 0) & (_budget_laag <= 0)
        if _mask_cc.any():
            namen = ", ".join(df_clean.loc[_mask_cc, "naam"])
            st.error(
                f"De bekende fout in het hoogstratum overschrijdt (of evenaart) de stratum-materialiteit bij: {namen}. "
                "Verhoog de materialiteit of verlaag de bekende fout."
            )
            st.stop()

        # Valideer: verwachte foutfractie < omgerekende materialiteit laagstratum per stratum.
        # materialiteit_laag = (materialiteit × waarde_populatie − fout_hoog) / waarde_laag.
        _mat_laag_per_rij = _budget_laag / df_clean["waarde_laag"].replace(
            0, float("nan")
        )
        probleem = df_clean[
            (df_clean["waarde_laag"] > 0)
            & (df_clean["verwachte_foutfractie"] >= _mat_laag_per_rij)
        ]
        if not probleem.empty:
            namen = ", ".join(probleem["naam"].tolist())
            st.error(
                f"Verwachte foutfractie \u2265 omgerekende materialiteit van het laagstratum bij: {namen}. Pas de invoer aan."
            )
            st.stop()

        # Valideer kolominvoer: negatieve waarden en andere grenzen.
        _mask_neg_wl = df_clean["waarde_laag"] < 0
        if _mask_neg_wl.any():
            st.error(
                f"waarde_laag is negatief bij: {', '.join(df_clean.loc[_mask_neg_wl, 'naam'])}."
            )
            st.stop()
        _mask_vff = (df_clean["verwachte_foutfractie"] < 0) | (
            df_clean["verwachte_foutfractie"] >= 1
        )
        if _mask_vff.any():
            st.error(
                f"verwachte_foutfractie moet in [0, 1) liggen bij: {', '.join(df_clean.loc[_mask_vff, 'naam'])}."
            )
            st.stop()
        _mask_kosten = df_clean["kosten"] <= 0
        if _mask_kosten.any():
            st.error(
                f"kosten moet groter zijn dan 0 bij: {', '.join(df_clean.loc[_mask_kosten, 'naam'])}."
            )
            st.stop()
        _mask_neg_wh = df_clean["waarde_hoog"] < 0
        if _mask_neg_wh.any():
            st.error(
                f"waarde_hoog is negatief bij: {', '.join(df_clean.loc[_mask_neg_wh, 'naam'])}."
            )
            st.stop()
        _fout_hoog_plan = df_clean["fout_hoog"].fillna(0)
        if (_fout_hoog_plan < 0).any():
            st.error(
                f"fout_hoog is negatief bij: {', '.join(df_clean.loc[_fout_hoog_plan < 0, 'naam'])}."
            )
            st.stop()
        if (_fout_hoog_plan > df_clean["waarde_hoog"]).any():
            st.error(
                f"fout_hoog is groter dan waarde_hoog bij: {', '.join(df_clean.loc[_fout_hoog_plan > df_clean['waarde_hoog'], 'naam'])}."
            )
            st.stop()
        _mask_mat = (df_clean["materialiteit"] <= 0) | (df_clean["materialiteit"] >= 1)
        if _mask_mat.any():
            st.error(
                f"materialiteit moet na omrekening een fractie in (0, 1) zijn bij: {', '.join(df_clean.loc[_mask_mat, 'naam'])}."
            )
            st.stop()

        # Bereken de basisplanning op basis van de risico's en de invoerparameters.
        try:
            strata_init = plan_geldsteek_gestratificeerd_basis(
                df_clean, model=plan_model
            )
        except Exception as e:
            st.error(f"Fout bij basisplanning: {e}")
            st.stop()

        try:
            init_fout = evalueer_geldsteek_gestratificeerd(
                strata_init,
                model=plan_model,
                zekerheid=plan_conf,
                methode="FFT samen",
                granulariteit=plan_gran,
                vergelijk=False,
            )["max_fout_convolutie"]
        except ValueError as e:
            st.error(f"Fout bij initiële evaluatie: {e}")
            st.stop()

        # Vul de weergavetabel met de berekende basiswaarden.
        # Reset de outputkolommen eerst voor alle rijen zodat naamloze of
        # niet-berekende rijen geen oude waarden tonen.
        tabel_update = invoer_df.copy()
        tabel_update["n_laag"] = None
        tabel_update["n_laag_extra"] = None
        tabel_update["n_laag_tot"] = None
        for _, rij in strata_init.iterrows():
            idx = tabel_update.index[tabel_update["naam"] == rij["naam"]]
            if len(idx) > 0:
                tabel_update.loc[idx, "n_laag"] = int(rij["n_basis"])
                tabel_update.loc[idx, "n_laag_extra"] = 0
                tabel_update.loc[idx, "n_laag_tot"] = int(rij["n_basis"])

        st.session_state.plan_rapport = None
        st.session_state.plan_rapport_pdf = None
        st.session_state.plan_tabel = tabel_update
        st.session_state.plan_strata = strata_init
        st.session_state.plan_iteratie = 0
        st.session_state.plan_huidige_fout = init_fout
        st.session_state.plan_reken_mat = reken_mat
        st.session_state.plan_conf = plan_conf
        st.session_state.plan_model = plan_model
        st.session_state.plan_granulariteit = plan_gran
        st.session_state.plan_vertraging = plan_vertraging
        st.session_state.plan_berekening_actief = True
        st.session_state.plan_status = (
            f"Basisplanning berekend. Initiële algehele fout: {_nl(init_fout)}. "
            "Live optimalisatie start\u2026"
        )
        st.rerun()

    # Breek de actieve live-berekening af wanneer de gebruiker op de stopknop klikt.
    if stop_knop:
        st.session_state.plan_berekening_actief = False
        st.session_state.plan_status += " \u2014 Afgebroken door gebruiker."
        _bewaar_plan_rapport()
        st.rerun()

    # Voer de live-optimalisatiestappen uit zolang de berekening actief is.
    if st.session_state.plan_berekening_actief:
        strata = st.session_state.plan_strata
        huidige_fout = st.session_state.plan_huidige_fout
        reken_mat = st.session_state.plan_reken_mat
        iteratie = st.session_state.plan_iteratie
        conf = st.session_state.plan_conf
        model = st.session_state.plan_model
        gran = st.session_state.plan_granulariteit
        vertraging = st.session_state.plan_vertraging

        if huidige_fout > reken_mat and iteratie < 1000:
            iteratie += 1

            # Bepaal de beste strata om op te hogen via het klimalgoritme.
            beste_indices = vind_beste_strata_groep(
                strata, model=model, klim_granulariteit=gran, totale_zekerheid=conf
            )

            # Formatteer de verhoogde strata-informatie met Nederlandse getalnotatie.
            info_strata = ", ".join(
                f"{strata.iloc[i]['naam']}; n = {_nl(int(strata.iloc[i]['n_laag']) + 1, 0)}"
                for i in beste_indices
            )

            # Hoog de geselecteerde strata robuust op via de indexlabels.
            for i in beste_indices:
                idx = strata.index[i]
                strata.at[idx, "n_laag"] += 1
                strata.at[idx, "k_laag"] = (
                    strata.at[idx, "n_laag"] * strata.at[idx, "verwachte_foutfractie"]
                )

            huidige_fout = evalueer_geldsteek_gestratificeerd(
                strata,
                model=model,
                zekerheid=conf,
                methode="FFT samen",
                granulariteit=gran,
                vergelijk=False,
            )["max_fout_convolutie"]

            # Werk de weergavetabel bij met de nieuwe steekproefomvangen.
            tabel = st.session_state.plan_tabel.copy()
            for _, rij in strata.iterrows():
                idx = tabel.index[tabel["naam"] == rij["naam"]]
                if len(idx) > 0:
                    n_b = int(rij["n_basis"])
                    n_t = int(rij["n_laag"])
                    tabel.loc[idx, "n_laag"] = n_b
                    tabel.loc[idx, "n_laag_extra"] = n_t - n_b
                    tabel.loc[idx, "n_laag_tot"] = n_t

            st.session_state.plan_tabel = tabel
            st.session_state.plan_strata = strata
            st.session_state.plan_iteratie = iteratie
            st.session_state.plan_huidige_fout = huidige_fout
            st.session_state.plan_status = (
                f"Stap {iteratie} | Opgehoogd naar: {info_strata} | "
                f"Resterende fout: {_nl(huidige_fout)} (doel: {_nl(reken_mat)})"
            )

            # Slaap alleen als de ingestelde live-vertraging groter is dan nul.
            if vertraging > 0.0:
                time.sleep(vertraging)

            # Herstart de scriptuitvoering direct voor de volgende optimalisatiestap.
            st.rerun()

        else:
            # Rond de berekening succesvol af en rapporteer de definitieve resultaten.
            st.session_state.plan_berekening_actief = False
            fmt_fout = _nl(huidige_fout)
            if iteratie >= 1000:
                st.session_state.plan_status = (
                    f"Maximum iteraties bereikt. Eindfout: {fmt_fout}."
                )
            else:
                st.session_state.plan_status = (
                    f"Optimalisatie voltooid! Eindfout: {fmt_fout} <= materialiteit."
                )
            _bewaar_plan_rapport()
            st.rerun()

# Configureer het vijfde tabblad voor de maximale foutfractie bij een SSO-klant.
with tab_sso:
    st.subheader("Gestratificeerde evaluatie van meerdere SSO-klanten")
    st.caption(
        "Vul eerst de totalen voor de SSO als geheel in (stap 1), "
        "vervolgens de klanten (stap 2). Kies daarna of je per klant nog "
        "onderscheid wilt maken naar verschillende typen posten (bijv. "
        "emolumenten, inkoopfacturen), of dat de totalen volstaan (stap "
        "3). Alle klanten worden in één keer berekend. Zie tabblad "
        "\u2018theorie SSO\u2019 voor de onderbouwing van de gebruikte methoden."
    )

    # Geen st.form: alle data_editors gebruiken on_change om elke
    # celbewerking direct (bij focusverlies) te herformatteren naar
    # NL-notatie, zodat de gebruiker meteen ziet wat hij heeft ingevoerd —
    # ook vóórdat op "evalueer alle klanten" wordt geklikt.
    col_sso_inst, col_sso_hoofd = st.columns([1, 3])

    with col_sso_inst:
        st.subheader("instellingen")
        sso_model = st.radio(
            "model",
            ["binomiaal", "poisson"],
            horizontal=True,
            key="sso_model",
        )
        sso_zekerheid_text = st.text_input("zekerheid", key="sso_zekerheid_text")
        sso_kalibratiemethode = st.radio(
            "berekeningsmethode",
            ["naief", "momentmatching", "exact"],
            format_func=lambda m: {
                "naief": "gebruik afgeleide n_klant en k_klant, meestal conservatief",
                "momentmatching": "idem, maar scherper en complexer",
                "exact": "exacte verdeling per type post, zonder benadering",
            }[m],
            key="sso_kalibratiemethode",
        )
        if sso_kalibratiemethode == "exact":
            st.caption(
                "De exacte methode rekent de klantverdeling per type post "
                "zonder Beta/Gamma-benadering uit en voegt de typen posten "
                "samen via FFT (zie tabblad \u2018theorie SSO\u2019). De "
                "risicocorrectie (IHR, IBR, CAR en materialiteit) wordt "
                "toegepast op de SSO-steekproef (eerste trap), niet op de "
                "klantsteekproef. Er is geen terugval bij een zeer kleine "
                "N_klant."
            )
        if st.session_state.sso_postgroottes == "homogeen":
            # oude waarde (o.a. uit een CSV): alle posten even groot = CV 0
            st.session_state.sso_postgroottes = "variabel"
        sso_postgroottes = st.radio(
            "verdeling postgroottes",
            ["variabel", "postenbestand"],
            format_func=lambda m: {
                "variabel": "conform CV",
                "postenbestand": "conform voorbeeldbestand",
            }[m],
            key="sso_postgroottes",
            help=(
                "Bepaalt hoe de fout in euro\u2019s volgt uit het aantal foute "
                "posten bij de klant. Zie tabblad \u2018theorie SSO\u2019."
            ),
        )
        _voorbeeld_posten = None
        _sso_gemiddelde = None
        _massa_sso = _parse_nl(st.session_state.sso_totaal_massa_text)
        _N_sso = _parse_nl(st.session_state.sso_totaal_N_text)
        if _massa_sso and _N_sso and _massa_sso > 0 and _N_sso > 0:
            _sso_gemiddelde = _massa_sso / _N_sso
        if sso_postgroottes == "variabel":
            if "sso_totaal_cv_text" not in st.session_state:
                st.session_state.sso_totaal_cv_text = (
                    st.session_state.get("sso_cv_bewaard") or SSO_TOTAAL_VOORBEELD["cv"]
                )
            sso_totaal_cv_text = st.text_input(
                "CV van de postbedragen",
                key="sso_totaal_cv_text",
                help=(
                    "Variatiecoëfficiënt = standaardafwijking / gemiddelde "
                    "van de postbedragen; 0 betekent alle posten even groot. "
                    "Geldt bij \u00e9\u00e9n type post (geen onderscheid naar "
                    "typen posten). Bij meerdere typen posten staat de CV "
                    "per type post in de kolom `cv` van de tabel met typen "
                    "posten."
                ),
            )
            st.session_state.sso_cv_bewaard = sso_totaal_cv_text
            _cv_veld = _parse_nl(sso_totaal_cv_text)
            _cv_ingevuld = _cv_veld is not None and _cv_veld >= 0
            _cv_getoond = _cv_veld if _cv_ingevuld else 1.0
            _kenm = kenmerken_gamma(_cv_getoond, _sso_gemiddelde)
            _tekst = (
                "Voorbeeld bij CV "
                f"{_nl(_cv_getoond, 2)}"
                + (
                    ""
                    if _cv_ingevuld
                    else " (exponentiële verdeling; vul een CV in om het "
                    "histogram aan te passen)"
                )
                + ". "
            )
            if _sso_gemiddelde is not None:
                _tekst += (
                    f"Met het gemiddelde van de SSO (€ {_nl(_sso_gemiddelde, 2)} "
                    f"per post = totale massa / N totaal) is de mediaan "
                    f"€ {_nl(_kenm['mediaan'], 2)} en hoort een post vanaf "
                    f"€ {_nl(_kenm['drempel_top10'], 2)} bij de grootste 10%."
                )
            _toon_postgroottes_weergaven(
                simuleer_gamma_posten(_cv_getoond, _sso_gemiddelde or 1.0, 5000),
                gesimuleerd=True,
            )
            st.caption(_tekst)
            with st.expander("Waarom een exponentiële verdeling?"):
                st.markdown(
                    "De exponentiële verdeling is de Gamma-verdeling met "
                    "CV = 1: hoe groter het bedrag, hoe zeldzamer de post. "
                    "Het model van niveau 2 is de Gamma-familie, dus bij "
                    "CV = 1 precies deze verdeling. Bij een CV boven 1 is "
                    "de dichtheid ook dalend maar met een zwaardere staart; "
                    "bij een CV onder 1 komen posten rond het gemiddelde "
                    "het vaakst voor. De vorm van de verdeling hangt alleen "
                    "van de CV af; het gemiddelde bepaalt alleen de "
                    "bedragen in euro\u2019s."
                )
        else:
            sso_totaal_cv_text = st.session_state.get(
                "sso_totaal_cv_text",
                st.session_state.get("sso_cv_bewaard") or SSO_TOTAAL_VOORBEELD["cv"],
            )
            st.session_state.sso_cv_bewaard = sso_totaal_cv_text
            st.file_uploader(
                "Voorbeeldbestand met posten van de hele SSO (CSV)",
                type=["csv"],
                key="sso_niveau3_upload",
                on_change=on_sso_niveau3_upload,
                help=(
                    "Kolommen klant;post_id;type_post;bedrag, scheidingsteken "
                    "';', meerdere klanten toegestaan (maximaal "
                    + _limiet_tekst(MAX_BYTES_SSO, MAX_POSTEN_SSO)
                    + "). Bij onderscheid naar typen posten moet "
                    "`type_post` overeenkomen met de namen in de tabel; "
                    "anders worden alle posten samen gebruikt."
                ),
            )
            st.caption(
                f"Maximaal {_limiet_tekst(MAX_BYTES_SSO, MAX_POSTEN_SSO)} per bestand"
                + (_LIMIET_LOKAAL_TEKST if _is_lokaal() else "")
                + "."
            )
            _toon_lokaal_inlezen(
                "lok_niveau3", on_sso_niveau3_upload, _meld_niveau3_fout
            )
            _niveau3_voorbeeld_csv = postenbestand_csv(
                _met_interval(
                    maak_voorbeeld_sso_postenbestand,
                    [
                    (
                        r["klant"],
                        r["type_post"],
                        int(_parse_nl(r["N_klant"])),
                        _parse_nl(r["waarde_laag"]) / _parse_nl(r["N_klant"]),
                    )
                    for r in LEGE_SSO_KLANTEN_DF.to_dict("records")
                    ],
                )
            )
            st.download_button(
                "Voorbeeld-postenbestand downloaden (CSV)",
                data=_niveau3_voorbeeld_csv,
                file_name="postenbestand_sso_voorbeeld.csv",
                mime="text/csv",
                key="sso_niveau3_voorbeeld_download",
                help=(
                    "Fictieve posten van de hele SSO (5.000 posten, twee "
                    "klanten, typen Emolumenten en Inkoopfacturen), passend "
                    "bij de voorbeeldinvoer. De bedragen zijn verzonnen en "
                    "nooit groter dan het steekproefinterval J = massa / n."
                ),
            )
            _toon_lokaal_opslaan(
                "lok_dl_niveau3_voorbeeld",
                _niveau3_voorbeeld_csv,
                "postenbestand_sso_voorbeeld.csv",
            )
            if st.session_state.sso_niveau3_fout:
                st.error(
                    "Postenbestand niet ingelezen: " + st.session_state.sso_niveau3_fout
                )
            _niveau3_df = st.session_state.sso_niveau3_posten
            if _niveau3_df is None:
                st.info("Nog geen postenbestand ingelezen.")
            else:
                st.success(
                    f"Ingelezen: {st.session_state.sso_niveau3_naam} \u2014 "
                    f"{len(_niveau3_df):,} posten."
                )
                _voorbeeld_posten = (_niveau3_df["bedrag_cent"] / 100).to_numpy()
                _voorbeeld_posten = _voorbeeld_posten[_voorbeeld_posten > 0]
                if _voorbeeld_posten.size:
                    _ke = kenmerken_empirisch(_voorbeeld_posten)
                    _toon_postgroottes_weergaven(_voorbeeld_posten, False)
                    st.caption(
                        f"Alle posten in het bestand: CV "
                        f"{_nl(_ke['cv'], 2)}, gemiddelde € "
                        f"{_nl(_ke['gemiddelde'], 2)}, mediaan € "
                        f"{_nl(_ke['mediaan'], 2)}; vanaf € "
                        f"{_nl(_ke['drempel_top10'], 2)} hoort een post bij "
                        "de grootste 10%."
                    )
            if sso_kalibratiemethode != "exact":
                st.caption(
                    "Bij deze berekeningsmethode wordt uit het bestand alleen "
                    "de CV per type post afgeleid, dus hetzelfde resultaat "
                    "als \u2018conform CV\u2019 met die CV; de volledige "
                    "verdeling van de postgroottes wordt alleen bij de "
                    "exacte methode gebruikt."
                )
        sso_bereken = st.button(
            "evalueer alle klanten", type="primary", key="sso_bereken"
        )

    with col_sso_hoofd:
        st.subheader("1. Totalen voor de SSO als geheel")
        with st.expander("Hoe werkt dit?"):
            st.markdown(
                "`n` en `k` zijn de omvang en het aantal fouten van de "
                "ene, gezamenlijke SSO-brede steekproef; `N totaal` is het "
                "totaal aantal posten in de hele SSO-populatie en `totale "
                "massa` de bijbehorende geldwaarde. Zie tabblad "
                "\u2018theorie SSO\u2019, paragraaf 5.1 en 5.2 voor de "
                "achtergrond."
            )
        sso_voorbeeld_plek = {"totalen": st.empty()}
        c_n, c_k, c_N, c_massa = st.columns(4)
        sso_totaal_n_text = c_n.text_input(
            "n (steekproefomvang)",
            key="sso_totaal_n_text",
        )
        sso_totaal_k_text = c_k.text_input(
            "k (fouten in steekproef)",
            key="sso_totaal_k_text",
        )
        sso_totaal_N_text = c_N.text_input(
            "N totaal (aantal posten)",
            key="sso_totaal_N_text",
        )
        sso_totaal_massa_text = c_massa.text_input(
            "totale massa (euro\u2019s)",
            key="sso_totaal_massa_text",
        )
        c_ihr, c_ibr, c_car, c_mat = st.columns(4)
        sso_totaal_ihr = c_ihr.selectbox(
            "ihr",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="sso_totaal_ihr",
        )
        sso_totaal_ibr = c_ibr.selectbox(
            "ibr",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="sso_totaal_ibr",
        )
        sso_totaal_car = c_car.selectbox(
            "car",
            RISK_OPTIES,
            format_func=lambda k: RISK_LABELS.get(k, k),
            key="sso_totaal_car",
        )
        sso_totaal_materialiteit_text = c_mat.text_input(
            "materialiteit",
            key="sso_totaal_materialiteit_text",
        )

        st.subheader("2. Klanten")
        sso_voorbeeld_plek["klanten"] = st.empty()
        sso_klanten_totaal_tabel = st.data_editor(
            st.session_state.sso_klanten_totaal_tabel,
            width="stretch",
            num_rows="dynamic",
            key=(
                "sso_klanten_totaal_tabel_editor_"
                f"{st.session_state.sso_klanten_totaal_tabel_key}"
            ),
            on_change=on_sso_klanten_totaal_tabel_change,
            column_config={
                "klant": st.column_config.TextColumn(
                    "klant", help="Naam van de klant."
                ),
                "N_klant": st.column_config.TextColumn(
                    "N_klant", help="Totaal aantal posten bij de klant."
                ),
                "waarde_laag": st.column_config.TextColumn(
                    "waarde_laag",
                    help="Totale geldwaarde van de posten bij de klant.",
                ),
            },
        )
        st.session_state.sso_klanten_totaal_tabel = sso_klanten_totaal_tabel

        st.subheader("3. Onderscheid naar typen posten?")
        sso_onderscheid = st.radio(
            "Wil je per klant onderscheid maken naar verschillende typen "
            "posten (bijv. emolumenten, inkoopfacturen)?",
            ["nee", "ja"],
            format_func=lambda v: {
                "nee": "Nee \u2014 reken met de totalen hierboven",
                "ja": "Ja \u2014 ik vul per type post aparte gegevens in",
            }[v],
            key="sso_onderscheid",
        )

        sso_typen_posten_tabel = None
        sso_klanten_tabel = None
        if sso_onderscheid == "ja":
            st.subheader("typen posten bij de SSO")
            sso_voorbeeld_plek["typen"] = st.empty()
            sso_typen_posten_tabel = st.data_editor(
                st.session_state.sso_typen_posten_tabel,
                width="stretch",
                num_rows="dynamic",
                key=(
                    "sso_typen_posten_tabel_editor_"
                    f"{st.session_state.sso_typen_posten_tabel_key}"
                ),
                on_change=on_sso_typen_posten_tabel_change,
                column_config={
                    "naam": st.column_config.TextColumn(
                        "naam", help="Naam van het type post, bijv. Emolumenten."
                    ),
                    "n": st.column_config.TextColumn(
                        "n", help="Steekproefomvang bij de SSO voor dit type post."
                    ),
                    "k": st.column_config.TextColumn(
                        "k",
                        help="Aantal fouten in de SSO-steekproef voor dit type post.",
                    ),
                    "ihr": st.column_config.SelectboxColumn(
                        "ihr", options=RISK_OPTIES, help="InHerent Risico."
                    ),
                    "ibr": st.column_config.SelectboxColumn(
                        "ibr", options=RISK_OPTIES, help="Interne BeheersingsRisico."
                    ),
                    "car": st.column_config.SelectboxColumn(
                        "car", options=RISK_OPTIES, help="CijferAnalyseRisico."
                    ),
                    "materialiteit": st.column_config.TextColumn(
                        "materialiteit",
                        help=(
                            "Materialiteit voor dit type post. Opgevat als "
                            "fractie als \u2264 1 (bijv. 0,01) anders als "
                            "bedrag in euro\u2019s."
                        ),
                    ),
                    "cv": st.column_config.TextColumn(
                        "cv",
                        help=(
                            "Variatiecoëfficiënt van de postbedragen van "
                            "dit type post (alleen niveau 2; leeg of 0 = "
                            "gelijke posten)."
                        ),
                    ),
                },
            )
            st.session_state.sso_typen_posten_tabel = sso_typen_posten_tabel

            if sso_postgroottes == "variabel":
                _cvs_per_type = {}
                for _r in sso_typen_posten_tabel.to_dict("records"):
                    _nm = _r.get("naam")
                    if _nm is None or pd.isna(_nm) or not str(_nm).strip():
                        continue
                    _c = _parse_nl(_r.get("cv"))
                    _cvs_per_type[str(_nm).strip()] = (
                        _c if _c is not None and _c >= 0 else 0.0
                    )
                if _cvs_per_type:
                    _gem_type = {}
                    for _r in st.session_state.sso_klanten_tabel.to_dict("records"):
                        _t = str(_r.get("type_post") or "").strip()
                        _w = _parse_nl(_r.get("waarde_laag"))
                        _nn = _parse_nl(_r.get("N_klant"))
                        if _t and _w is not None and _nn:
                            _som = _gem_type.setdefault(_t, [0.0, 0.0])
                            _som[0] += _w
                            _som[1] += _nn
                    _sim_types = {
                        _nm: simuleer_gamma_posten(
                            _cv,
                            (
                                _gem_type[_nm][0] / _gem_type[_nm][1]
                                if _nm in _gem_type and _gem_type[_nm][1] > 0
                                else (_sso_gemiddelde or 1.0)
                            ),
                            3000,
                            seed=4417 + _i,
                        )
                        for _i, (_nm, _cv) in enumerate(_cvs_per_type.items())
                    }
                    _toon_postgroottes_per_type(_sim_types, True)
            elif st.session_state.sso_niveau3_posten is not None:
                _bestand_typen = postgroottes_per_type_post(
                    st.session_state.sso_niveau3_posten
                )
                _namen_tabel = {
                    str(n).strip()
                    for n in sso_typen_posten_tabel.get("naam", [])
                    if n is not None and not pd.isna(n)
                }
                _gekozen = {
                    t: w for t, w in _bestand_typen.items() if t in _namen_tabel
                } or _bestand_typen
                _gekozen = {t: w[w > 0] for t, w in _gekozen.items()}
                _gekozen = {t: w for t, w in _gekozen.items() if w.size}
                if _gekozen:
                    _toon_postgroottes_per_type(_gekozen, False)

            st.subheader("klanten \u00d7 typen posten")
            sso_voorbeeld_plek["klantentypen"] = st.empty()
            sso_typen_posten_namen = [
                str(n).strip()
                for n in sso_typen_posten_tabel.get("naam", [])
                if n is not None and not pd.isna(n) and str(n).strip()
            ]
            sso_klanten_tabel = st.data_editor(
                st.session_state.sso_klanten_tabel,
                width="stretch",
                num_rows="dynamic",
                key=f"sso_klanten_tabel_editor_{st.session_state.sso_klanten_tabel_key}",
                on_change=on_sso_klanten_tabel_change,
                column_config={
                    "klant": st.column_config.TextColumn(
                        "klant", help="Naam van de klant."
                    ),
                    "type_post": st.column_config.SelectboxColumn(
                        "type_post",
                        options=sso_typen_posten_namen,
                        help="Type post (moet overeenkomen met een naam hierboven).",
                    ),
                    "N_klant": st.column_config.TextColumn(
                        "N_klant", help="Aantal posten van dit type bij de klant."
                    ),
                    "waarde_laag": st.column_config.TextColumn(
                        "waarde_laag",
                        help="Totale geldwaarde van dit type post bij de klant.",
                    ),
                },
            )
            st.session_state.sso_klanten_tabel = sso_klanten_tabel

        # --- Consistentiecontrole (niet-blokkerend, puur informatief) ---
        sso_consistentie_meldingen = []
        sso_totaal_n_chk = _parse_nl(sso_totaal_n_text)
        sso_totaal_k_chk = _parse_nl(sso_totaal_k_text)
        sso_totaal_N_chk = _parse_nl(sso_totaal_N_text)
        sso_totaal_massa_chk = _parse_nl(sso_totaal_massa_text)

        sso_klanten_totaal_rijen_chk = [
            r
            for r in sso_klanten_totaal_tabel.dropna(how="all").to_dict("records")
            if r.get("klant") is not None
            and not pd.isna(r.get("klant"))
            and str(r.get("klant")).strip()
        ]
        som_N_klanten = sum(
            v
            for v in (_parse_nl(r.get("N_klant")) for r in sso_klanten_totaal_rijen_chk)
            if v is not None
        )
        som_waarde_klanten = sum(
            v
            for v in (
                _parse_nl(r.get("waarde_laag")) for r in sso_klanten_totaal_rijen_chk
            )
            if v is not None
        )
        if not _sso_ongeveer_gelijk(som_N_klanten, sso_totaal_N_chk):
            sso_consistentie_meldingen.append(
                f"Som van N_klant over klanten ({_nl(som_N_klanten, 0)}) komt "
                "niet overeen met het SSO-brede totaal N "
                f"({_nl(sso_totaal_N_chk, 0) if sso_totaal_N_chk is not None else '?'})."
            )
        if not _sso_ongeveer_gelijk(som_waarde_klanten, sso_totaal_massa_chk):
            sso_consistentie_meldingen.append(
                f"Som van waarde_laag over klanten ({_nl(som_waarde_klanten, 2)}) "
                "komt niet overeen met de SSO-brede totale massa "
                f"({_nl(sso_totaal_massa_chk, 2) if sso_totaal_massa_chk is not None else '?'})."
            )

        if sso_onderscheid == "ja":
            typen_posten_rijen_chk = [
                r
                for r in sso_typen_posten_tabel.dropna(how="all").to_dict("records")
                if r.get("naam") is not None
                and not pd.isna(r.get("naam"))
                and str(r.get("naam")).strip()
            ]
            som_n_typen = sum(
                v
                for v in (_parse_nl(r.get("n")) for r in typen_posten_rijen_chk)
                if v is not None
            )
            som_k_typen = sum(
                v
                for v in (_parse_nl(r.get("k")) for r in typen_posten_rijen_chk)
                if v is not None
            )
            if not _sso_ongeveer_gelijk(som_n_typen, sso_totaal_n_chk):
                sso_consistentie_meldingen.append(
                    f"Som van n over typen posten ({_nl(som_n_typen, 0)}) komt "
                    "niet overeen met het SSO-brede totaal n "
                    f"({_nl(sso_totaal_n_chk, 0) if sso_totaal_n_chk is not None else '?'})."
                )
            if not _sso_ongeveer_gelijk(som_k_typen, sso_totaal_k_chk):
                sso_consistentie_meldingen.append(
                    f"Som van k over typen posten ({_nl(som_k_typen, 0)}) komt "
                    "niet overeen met het SSO-brede totaal k "
                    f"({_nl(sso_totaal_k_chk, 0) if sso_totaal_k_chk is not None else '?'})."
                )

            som_per_klant = {}
            for r in sso_klanten_tabel.dropna(how="all").to_dict("records"):
                klant_cel = r.get("klant")
                if (
                    klant_cel is None
                    or pd.isna(klant_cel)
                    or not str(klant_cel).strip()
                ):
                    continue
                klant = str(klant_cel).strip()
                sommen = som_per_klant.setdefault(
                    klant, {"N_klant": 0.0, "waarde_laag": 0.0}
                )
                n_klant_val = _parse_nl(r.get("N_klant"))
                waarde_val = _parse_nl(r.get("waarde_laag"))
                if n_klant_val is not None:
                    sommen["N_klant"] += n_klant_val
                if waarde_val is not None:
                    sommen["waarde_laag"] += waarde_val

            totaal_per_klant = {
                str(r.get("klant", "")).strip(): r for r in sso_klanten_totaal_rijen_chk
            }
            for klant, sommen in som_per_klant.items():
                totaal_rij = totaal_per_klant.get(klant)
                if totaal_rij is None:
                    continue  # Geen klanttotaalregel om tegen te vergelijken.
                totaal_N = _parse_nl(totaal_rij.get("N_klant"))
                totaal_waarde = _parse_nl(totaal_rij.get("waarde_laag"))
                if not _sso_ongeveer_gelijk(sommen["N_klant"], totaal_N):
                    sso_consistentie_meldingen.append(
                        f"Klant '{klant}': som van N_klant over typen posten "
                        f"({_nl(sommen['N_klant'], 0)}) komt niet overeen met "
                        "de klanttotaalregel "
                        f"({_nl(totaal_N, 0) if totaal_N is not None else '?'})."
                    )
                if not _sso_ongeveer_gelijk(sommen["waarde_laag"], totaal_waarde):
                    sso_consistentie_meldingen.append(
                        f"Klant '{klant}': som van waarde_laag over typen "
                        f"posten ({_nl(sommen['waarde_laag'], 2)}) komt niet "
                        "overeen met de klanttotaalregel "
                        f"({_nl(totaal_waarde, 2) if totaal_waarde is not None else '?'})."
                    )

        if sso_consistentie_meldingen:
            st.info(
                "Consistentiecontrole \u2014 dit blokkeert de berekening niet, "
                "maar controleer of dit klopt:\n\n"
                + "\n\n".join(sso_consistentie_meldingen)
            )

    # Invoer als CSV: pas hier (na alle invoerwidgets) opgebouwd, zodat de
    # downloadknop de actuele waarden kent; de kolom wordt opnieuw
    # betreden, waardoor deze blokken onder de berekenknop terechtkomen.
    with col_sso_inst:
        st.divider()
        st.subheader("invoer als CSV")
        sso_csv_melding = st.session_state.pop("sso_csv_melding", None)
        if sso_csv_melding is not None:
            soort, tekst = sso_csv_melding
            (st.success if soort == "success" else st.error)(tekst)
        st.file_uploader(
            "CSV met SSO-invoer inlezen",
            type=["csv"],
            key=f"sso_csv_upload_{st.session_state.sso_csv_upload_key}",
            on_change=on_sso_csv_upload,
            help=(
                "Een eerder gedownload bestand (kolommen onderdeel;klant;"
                "type_post;veld;waarde, scheidingsteken ';', getallen in "
                "Nederlandse notatie). Overschrijft de huidige invoer; bij "
                "een fout blijft de invoer ongewijzigd."
            ),
        )
        _toon_lokaal_inlezen("lok_sso_csv", on_sso_csv_upload, _meld_csv_fout)
        _sso_invoer_csv = maak_sso_invoer_csv(
            instellingen={
                "model": sso_model,
                "zekerheid": sso_zekerheid_text,
                "berekeningsmethode": sso_kalibratiemethode,
                "onderscheid": sso_onderscheid,
                "postgroottes": sso_postgroottes,
            },
            totaal={
                "n": sso_totaal_n_text,
                "k": sso_totaal_k_text,
                "N_totaal": sso_totaal_N_text,
                "massa": sso_totaal_massa_text,
                "ihr": sso_totaal_ihr,
                "ibr": sso_totaal_ibr,
                "car": sso_totaal_car,
                "materialiteit": sso_totaal_materialiteit_text,
                "cv": sso_totaal_cv_text,
            },
            klanten=st.session_state.sso_klanten_totaal_tabel,
            typen_posten=st.session_state.sso_typen_posten_tabel,
            klanten_typen=st.session_state.sso_klanten_tabel,
        ).encode("utf-8-sig")
        st.download_button(
            "SSO-invoer downloaden (CSV)",
            data=_sso_invoer_csv,
            file_name="sso_invoer.csv",
            mime="text/csv",
            help=(
                "Bevat de huidige invoer, inclusief de typen-posten-tabellen "
                "ook als onderscheid op \u2018nee\u2019 staat."
            ),
        )
        _toon_lokaal_opslaan("lok_dl_sso_invoer", _sso_invoer_csv, "sso_invoer.csv")
        _sso_voorbeeld_csv = maak_sso_invoer_csv(
            instellingen={
                "model": "binomiaal",
                "zekerheid": "0,95",
                "berekeningsmethode": "momentmatching",
                "onderscheid": "ja",
                "postgroottes": "homogeen",
            },
            totaal={
                **SSO_TOTAAL_VOORBEELD,
                "ihr": "H",
                "ibr": "H",
                "car": "H",
            },
            klanten=LEGE_SSO_KLANTEN_TOTAAL_DF,
            typen_posten=LEGE_SSO_TYPEN_POSTEN_DF,
            klanten_typen=LEGE_SSO_KLANTEN_DF,
        ).encode("utf-8-sig")
        st.download_button(
            "Voorbeeldbestand downloaden (CSV)",
            data=_sso_voorbeeld_csv,
            file_name="sso_invoer_voorbeeld.csv",
            mime="text/csv",
            help=(
                "Een ingevuld voorbeeld in het juiste formaat, om te openen "
                "in Excel en als uitgangspunt voor een eigen bestand."
            ),
        )
        _toon_lokaal_opslaan(
            "lok_dl_sso_voorbeeld", _sso_voorbeeld_csv, "sso_invoer_voorbeeld.csv"
        )
        with st.expander("Uitleg van het CSV-formaat"):
            st.markdown(
                "Eén bestand, lang formaat: elke regel is één waarde, in de "
                "kolommen `onderdeel;klant;type_post;veld;waarde` "
                "(scheidingsteken `;`, UTF-8).\n\n"
                "| onderdeel | klant | type_post | velden |\n"
                "|---|---|---|---|\n"
                "| `instelling` | leeg | leeg | `model` (binomiaal/poisson), "
                "`zekerheid`, `berekeningsmethode` (momentmatching/naief/exact), "
                "`onderscheid` (nee/ja), `postgroottes` "
                "(homogeen/variabel/postenbestand) |\n"
                "| `totaal` | leeg | leeg | `n`, `k`, `N_totaal`, `massa`, "
                "`ihr`, `ibr`, `car`, `materialiteit`, `cv` |\n"
                "| `klant` | naam | leeg | `N_klant`, `waarde_laag` |\n"
                "| `type_post` | leeg | naam | `n`, `k`, `ihr`, `ibr`, `car`, "
                "`materialiteit`, `cv` |\n"
                "| `klant_type_post` | naam | naam | `N_klant`, "
                "`waarde_laag` |\n\n"
                "Regels voor het inlezen:\n"
                "- Getallen in Nederlandse notatie: punt als "
                "duizendtalscheiding, komma als decimaalteken "
                "(`1.500.000,00`). `1234.56` wordt geweigerd, omdat het "
                "dubbelzinnig is.\n"
                "- `ihr`, `ibr`, `car` zijn `H`, `M` of `L`; `materialiteit` "
                "mag leeg zijn (standaard 0,01); `cv` (niveau 2) mag leeg "
                "zijn (= 0). Een postenbestand voor niveau 3 wordt apart "
                "ingelezen en zit niet in dit bestand.\n"
                "- Alle velden van een klant, type post of het totaal zijn "
                "verplicht; dubbele regels worden geweigerd.\n"
                "- Bij `onderscheid = ja` zijn zowel `type_post`- als "
                "`klant_type_post`-regels nodig.\n"
                "- Onderdelen die ontbreken laten de huidige invoer "
                "ongemoeid.\n"
                "- Alles-of-niets: bij een fout wordt niets overgenomen en "
                "toont de app alle gevonden fouten met regelnummer."
            )

    if sso_bereken:
        st.session_state.sso_rapport_pdf = None
        sso_zekerheid = _parse_nl(sso_zekerheid_text)
        klanten_fouten = []
        klanten_rijen_per_klant = {}

        # Postgroottes: niveau 1 (cv = 0), niveau 2 (cv uit invoer) of
        # niveau 3 (cv en, bij de exacte methode, de volledige verdeling uit
        # het postenbestand van de hele SSO).
        niveau3_waarden = {}
        niveau3_cv = {}
        if sso_postgroottes == "postenbestand":
            niveau3_df = st.session_state.sso_niveau3_posten
            if niveau3_df is None:
                klanten_fouten.append(
                    "Niveau 3: lees eerst een postenbestand van de hele SSO in."
                )
            else:
                niveau3_waarden = postgroottes_per_type_post(niveau3_df)
                niveau3_waarden[_ALLE_POSTEN] = (
                    niveau3_df["bedrag_cent"].to_numpy(dtype=float) / 100
                )
                niveau3_cv = {
                    naam: variatiecoefficient(w) for naam, w in niveau3_waarden.items()
                }
        niveau3_exact = sso_kalibratiemethode == "exact"

        def _postgroottes_velden(naam: str, cv_ruw, label=None) -> dict:
            """cv (en evt. postwaarden) voor een type post, volgens het niveau.

            `naam` is de sleutel in het postenbestand (`_ALLE_POSTEN` voor alle
            posten samen, bij onderscheid = nee); `label` de naam in meldingen.
            """
            label = label or f"Type post '{naam}'"
            if sso_postgroottes == "homogeen":
                return {"cv": 0.0}
            if sso_postgroottes == "variabel":
                return {"cv": _lees_cv(cv_ruw, label, klanten_fouten)}
            if naam not in niveau3_waarden:
                if niveau3_waarden:
                    klanten_fouten.append(
                        f"{label}: komt niet voor als type_post in "
                        "het postenbestand van de hele SSO."
                    )
                return {"cv": 0.0}
            velden = {"cv": niveau3_cv[naam]}
            if niveau3_exact:
                velden["postwaarden"] = niveau3_waarden[naam]
            return velden

        if sso_onderscheid == "nee":
            sso_totaal_n_val = _parse_nl(sso_totaal_n_text)
            sso_totaal_k_val = _parse_nl(sso_totaal_k_text)
            sso_totaal_materialiteit_val = _parse_nl(sso_totaal_materialiteit_text)

            for veld_naam, veld_waarde, veld_ruw in (
                ("n", sso_totaal_n_val, sso_totaal_n_text),
                ("k", sso_totaal_k_val, sso_totaal_k_text),
            ):
                if veld_waarde is None:
                    klanten_fouten.append(
                        f"SSO-totalen: veld '{veld_naam}' (\"{veld_ruw}\") is "
                        "geen geldig getal."
                    )
            materialiteit_tekst_totaal = str(sso_totaal_materialiteit_text).strip()
            if (
                materialiteit_tekst_totaal != ""
                and sso_totaal_materialiteit_val is None
            ):
                klanten_fouten.append(
                    "SSO-totalen: veld 'materialiteit' "
                    f'("{sso_totaal_materialiteit_text}") is geen geldig getal.'
                )
            sso_totaal_postgroottes = _postgroottes_velden(
                _ALLE_POSTEN, sso_totaal_cv_text, label="SSO-totalen"
            )

            sso_klanten_totaal_rijen = [
                r
                for r in sso_klanten_totaal_tabel.dropna(how="all").to_dict("records")
                if r.get("klant") is not None
                and not pd.isna(r.get("klant"))
                and str(r.get("klant")).strip()
            ]
            for rij in sso_klanten_totaal_rijen:
                klant = str(rij.get("klant", "")).strip()
                if is_gereserveerde_klantnaam(klant):
                    klanten_fouten.append(_GERESERVEERDE_KLANTNAAM_FOUT)
                    continue
                N_klant_val = _parse_nl(rij.get("N_klant"))
                waarde_laag_val = _parse_nl(rij.get("waarde_laag"))
                for veld_naam, veld_waarde in (
                    ("N_klant", N_klant_val),
                    ("waarde_laag", waarde_laag_val),
                ):
                    if veld_waarde is None:
                        klanten_fouten.append(
                            f"Klant '{klant}': veld '{veld_naam}' "
                            f'("{rij.get(veld_naam)}") is geen geldig getal.'
                        )
                if N_klant_val is None or waarde_laag_val is None:
                    continue
                if klant in klanten_rijen_per_klant:
                    klanten_fouten.append(
                        f"Klant '{klant}' komt meerdere keren voor; namen "
                        "moeten uniek zijn."
                    )
                    continue
                if sso_totaal_n_val is None or sso_totaal_k_val is None:
                    continue
                klanten_rijen_per_klant[klant] = {
                    "totaal": dict(
                        naam="totaal",
                        n=sso_totaal_n_val,
                        k=sso_totaal_k_val,
                        ihr=sso_totaal_ihr,
                        ibr=sso_totaal_ibr,
                        car=sso_totaal_car,
                        materialiteit=(
                            sso_totaal_materialiteit_val
                            if sso_totaal_materialiteit_val is not None
                            else 0.01
                        ),
                        N_klant=N_klant_val,
                        waarde_laag=waarde_laag_val,
                        **sso_totaal_postgroottes,
                    )
                }

            if not sso_klanten_totaal_rijen:
                klanten_fouten.append("Voer tenminste 1 klant (rij) in.")
        else:
            # Typen posten indexeren op naam voor de koppeling met de klantentabel.
            sso_typen_posten_rijen = [
                r
                for r in sso_typen_posten_tabel.dropna(how="all").to_dict("records")
                if r.get("naam") is not None
                and not pd.isna(r.get("naam"))
                and str(r.get("naam")).strip()
            ]
            sso_typen_posten_per_naam = {}
            for rij in sso_typen_posten_rijen:
                naam = str(rij.get("naam", "")).strip()
                n_val = _parse_nl(rij.get("n"))
                k_val = _parse_nl(rij.get("k"))
                materialiteit_ruw = rij.get("materialiteit")
                materialiteit_val = _parse_nl(materialiteit_ruw)

                for veld_naam, veld_waarde in (("n", n_val), ("k", k_val)):
                    if veld_waarde is None:
                        klanten_fouten.append(
                            f"Type post '{naam}': veld '{veld_naam}' "
                            f'("{rij.get(veld_naam)}") is geen geldig getal.'
                        )
                materialiteit_tekst = (
                    "" if materialiteit_ruw is None else str(materialiteit_ruw).strip()
                )
                if materialiteit_tekst != "" and materialiteit_val is None:
                    klanten_fouten.append(
                        f"Type post '{naam}': veld 'materialiteit' "
                        f'("{materialiteit_ruw}") is geen geldig getal.'
                    )

                if naam in sso_typen_posten_per_naam:
                    klanten_fouten.append(
                        f"Type post '{naam}' komt meerdere keren voor; namen "
                        "moeten uniek zijn."
                    )
                elif n_val is not None and k_val is not None:
                    sso_typen_posten_per_naam[naam] = dict(
                        naam=naam,
                        n=n_val,
                        k=k_val,
                        ihr=rij.get("ihr", "H"),
                        ibr=rij.get("ibr", "H"),
                        car=rij.get("car", "H"),
                        materialiteit=(
                            materialiteit_val if materialiteit_val is not None else 0.01
                        ),
                        **_postgroottes_velden(naam, rij.get("cv")),
                    )

            if not sso_typen_posten_per_naam and not klanten_fouten:
                klanten_fouten.append("Voer tenminste 1 type post (rij) in.")

            # Klantenrijen groeperen per klant.
            sso_klanten_rijen = [
                r
                for r in sso_klanten_tabel.dropna(how="all").to_dict("records")
                if r.get("klant") is not None
                and not pd.isna(r.get("klant"))
                and str(r.get("klant")).strip()
            ]
            if not sso_klanten_rijen:
                klanten_fouten.append("Voer tenminste 1 klant (rij) in.")

            for rij in sso_klanten_rijen:
                klant = str(rij.get("klant", "")).strip()
                if is_gereserveerde_klantnaam(klant):
                    if _GERESERVEERDE_KLANTNAAM_FOUT not in klanten_fouten:
                        klanten_fouten.append(_GERESERVEERDE_KLANTNAAM_FOUT)
                    continue
                type_post = str(rij.get("type_post", "")).strip()
                N_klant_val = _parse_nl(rij.get("N_klant"))
                waarde_laag_val = _parse_nl(rij.get("waarde_laag"))

                if not type_post:
                    klanten_fouten.append(f"Klant '{klant}': veld 'type_post' is leeg.")
                    continue
                if type_post not in sso_typen_posten_per_naam:
                    klanten_fouten.append(
                        f"Klant '{klant}': type post '{type_post}' komt niet "
                        "voor in de typen-posten-tabel hierboven."
                    )
                    continue
                for veld_naam, veld_waarde in (
                    ("N_klant", N_klant_val),
                    ("waarde_laag", waarde_laag_val),
                ):
                    if veld_waarde is None:
                        klanten_fouten.append(
                            f"Klant '{klant}': type post '{type_post}': veld "
                            f"'{veld_naam}' (\"{rij.get(veld_naam)}\") is geen "
                            "geldig getal."
                        )
                if N_klant_val is None or waarde_laag_val is None:
                    continue

                klant_rijen = klanten_rijen_per_klant.setdefault(klant, {})
                if type_post in klant_rijen:
                    klanten_fouten.append(
                        f"Klant '{klant}': type post '{type_post}' komt "
                        "meerdere keren voor voor dezelfde klant."
                    )
                    continue
                klant_rijen[type_post] = dict(
                    sso_typen_posten_per_naam[type_post],
                    N_klant=N_klant_val,
                    waarde_laag=waarde_laag_val,
                )

        if sso_zekerheid is None or not (0.0 < sso_zekerheid < 1.0):
            st.session_state.sso_error = (
                "Voer een geldige zekerheid in tussen 0 en 1 (bijv. 0,95)."
            )
            st.session_state.sso_klanten_res = {}
            st.session_state.sso_klanten_waarschuwingen = {}
            st.session_state.sso_interval_waarschuwingen = []
            st.session_state.sso_totaal_res = None
        elif klanten_fouten:
            st.session_state.sso_error = "\n".join(klanten_fouten)
            st.session_state.sso_klanten_res = {}
            st.session_state.sso_klanten_waarschuwingen = {}
            st.session_state.sso_interval_waarschuwingen = []
            st.session_state.sso_totaal_res = None
        else:
            sso_klanten_res = {}
            sso_klanten_waarschuwingen = {}
            berekenings_fouten = []
            # Bij de exacte methode met postgroottes kan de berekening lang
            # duren (vooral bij een grote N_klant): waarschuw vooraf en toon
            # een voortgangsbalk.
            _sso_schattingen = {}
            if sso_kalibratiemethode == "exact":
                for _k, _tp in klanten_rijen_per_klant.items():
                    _sso_schattingen[_k] = schat_rekentijd_exact(
                        list(_tp.values()), model=sso_model
                    )
            _sso_schat_totaal = sum(v for v in _sso_schattingen.values() if v)
            _sso_waarschuwing = st.empty()
            _sso_balk = None
            if _sso_schat_totaal >= SSO_LANG_REKENEN_SECONDEN:
                _lang = sorted(
                    ((k_, v) for k_, v in _sso_schattingen.items() if v),
                    key=lambda kv: -kv[1],
                )[:5]
                _sso_waarschuwing.warning(
                    "De exacte methode met postgroottes kan hier lang duren: "
                    f"naar schatting ongeveer {_nl_tijd(_sso_schat_totaal)} "
                    "(een grove schatting; de werkelijke tijd hangt af van uw "
                    "computer). De rekentijd groeit sterk met het aantal "
                    "posten per klant (`N_klant`). Duurste klanten: "
                    + ", ".join(f"{k_} ({_nl_tijd(v)})" for k_, v in _lang)
                    + ". Wilt u sneller rekenen, kies dan een andere "
                    "berekeningsmethode of verdeling van de postgroottes."
                )
                _sso_balk = st.progress(0.0, text="Berekening gestart\u2026")
            _sso_aantal_klanten = max(len(klanten_rijen_per_klant), 1)
            for _sso_index, (klant, type_post_dict) in enumerate(
                klanten_rijen_per_klant.items()
            ):
                post_typen = list(type_post_dict.values())

                def _sso_voortgang(f, _i=_sso_index, _klant=klant):
                    if _sso_balk is not None:
                        _sso_balk.progress(
                            min((_i + f) / _sso_aantal_klanten, 1.0),
                            text=f"Klant {_i + 1} van {_sso_aantal_klanten}: "
                            f"{_klant} ({int(f * 100)}%)",
                        )

                try:
                    with warnings.catch_warnings(record=True) as gevangen:
                        warnings.simplefilter("always", RuntimeWarning)
                        if sso_kalibratiemethode == "exact":
                            resultaat = evalueer_SSO_klant_exact(
                                post_typen,
                                model=sso_model,
                                zekerheid=sso_zekerheid,
                                voortgang=_sso_voortgang,
                            )
                        else:
                            resultaat = evalueer_SSO_klant_gestratificeerd(
                                post_typen,
                                model=sso_model,
                                zekerheid=sso_zekerheid,
                                kalibratiemethode=sso_kalibratiemethode,
                            )
                    sso_klanten_res[klant] = resultaat
                    klant_waarschuwingen = [
                        str(w.message)
                        for w in gevangen
                        if issubclass(w.category, RuntimeWarning)
                    ]
                    if klant_waarschuwingen:
                        sso_klanten_waarschuwingen[klant] = klant_waarschuwingen
                except ValueError as e:
                    berekenings_fouten.append(f"Klant '{klant}': {e}")
            _sso_waarschuwing.empty()
            if _sso_balk is not None:
                _sso_balk.empty()

            # Evaluatie van de hele SSO: de SSO-brede steekproef direct op
            # de totale massa, zonder klantkalibratie.
            if sso_onderscheid == "nee":
                sso_totaal_massa_val = _parse_nl(sso_totaal_massa_text)
                if sso_totaal_massa_val is None:
                    sso_totaal_posten = []
                    berekenings_fouten.append(
                        "SSO totaal: veld 'totale massa' "
                        f'("{sso_totaal_massa_text}") is geen geldig getal.'
                    )
                else:
                    sso_totaal_posten = [
                        dict(
                            naam="totaal",
                            n=_parse_nl(sso_totaal_n_text),
                            k=_parse_nl(sso_totaal_k_text),
                            ihr=sso_totaal_ihr,
                            ibr=sso_totaal_ibr,
                            car=sso_totaal_car,
                            materialiteit=(
                                _parse_nl(sso_totaal_materialiteit_text)
                                if _parse_nl(sso_totaal_materialiteit_text) is not None
                                else 0.01
                            ),
                            waarde_laag=sso_totaal_massa_val,
                        )
                    ]
            else:
                # Massa per type post = som over alle klanten.
                sso_massa_per_type = {}
                for type_post_dict in klanten_rijen_per_klant.values():
                    for type_post, post in type_post_dict.items():
                        sso_massa_per_type[type_post] = (
                            sso_massa_per_type.get(type_post, 0.0) + post["waarde_laag"]
                        )
                sso_totaal_posten = [
                    {
                        key: waarde
                        for key, waarde in sso_typen_posten_per_naam[naam].items()
                    }
                    | {"waarde_laag": massa}
                    for naam, massa in sso_massa_per_type.items()
                ]
            # Niveau 3: posten boven het steekproefinterval J = massa / n
            # horen in het hoogstratum en dus niet in het postenbestand.
            interval_waarschuwingen = []
            if sso_postgroottes == "postenbestand":
                for post in sso_totaal_posten:
                    sleutel = _ALLE_POSTEN if sso_onderscheid == "nee" else post["naam"]
                    waarden = niveau3_waarden.get(sleutel)
                    n_post = post.get("n")
                    if waarden is None or n_post is None:
                        continue
                    boven = posten_boven_interval(
                        waarden, post["waarde_laag"], n_post
                    )
                    if boven is not None:
                        label = (
                            "SSO-totalen"
                            if sso_onderscheid == "nee"
                            else f"Type post '{post['naam']}'"
                        )
                        interval_waarschuwingen.append(
                            f"{label}: {boven['aantal']} post(en) in het postenbestand "
                            f"zijn groter dan het steekproefinterval "
                            f"J = massa / n = \u20ac {_nl(boven['interval'], 2)} "
                            f"(grootste post \u20ac {_nl(boven['grootste'], 2)}). "
                            "Posten groter dan J horen in het hoogstratum en niet in "
                            "de populatie van de steekproef. Controleer of het "
                            "postenbestand ze bevat; de berekening is niet aangepast."
                        )
            st.session_state.sso_interval_waarschuwingen = interval_waarschuwingen
            sso_totaal_res = None
            if sso_totaal_posten:
                try:
                    sso_totaal_res = evalueer_SSO_totaal(
                        sso_totaal_posten,
                        model=sso_model,
                        zekerheid=sso_zekerheid,
                    )
                except ValueError as e:
                    berekenings_fouten.append(f"SSO totaal: {e}")

            st.session_state.sso_klanten_res = sso_klanten_res
            st.session_state.sso_klanten_waarschuwingen = sso_klanten_waarschuwingen
            st.session_state.sso_totaal_res = sso_totaal_res
            st.session_state.sso_error = (
                "\n".join(berekenings_fouten) if berekenings_fouten else None
            )
            # Momentopname van de invoer waarmee is gerekend, zodat het
            # PDF-rapport bij de resultaten blijft passen ook als de invoer
            # daarna nog wordt aangepast.
            st.session_state.sso_rapport_invoer = {
                "instellingen": {
                    "model": sso_model,
                    "zekerheid": sso_zekerheid_text,
                    "berekeningsmethode": sso_kalibratiemethode,
                    "onderscheid": sso_onderscheid,
                    "postgroottes": sso_postgroottes,
                },
                "totaal": {
                    "n": sso_totaal_n_text,
                    "k": sso_totaal_k_text,
                    "N_totaal": sso_totaal_N_text,
                    "massa": sso_totaal_massa_text,
                    "ihr": sso_totaal_ihr,
                    "ibr": sso_totaal_ibr,
                    "car": sso_totaal_car,
                    "materialiteit": sso_totaal_materialiteit_text,
                    "cv": _cv_voor_rapport(
                        _ALLE_POSTEN, sso_totaal_cv_text, sso_postgroottes, niveau3_cv
                    ),
                },
                "klanten": st.session_state.sso_klanten_totaal_tabel.copy(),
                "typen_posten": st.session_state.sso_typen_posten_tabel.copy().assign(
                    cv=lambda d: d["naam"].apply(
                        lambda naam: _cv_voor_rapport(
                            str(naam).strip(),
                            d.loc[d["naam"] == naam, "cv"].iloc[0],
                            sso_postgroottes,
                            niveau3_cv,
                        )
                    )
                ),
                "klanten_typen": st.session_state.sso_klanten_tabel.copy(),
            }

    # Na een evaluatie opnieuw bepalen welke invoer nog voorbeeld is; de
    # captions staan in plaatshouders hoger op de pagina, zodat ze in
    # dezelfde run al kloppen.
    if sso_bereken:
        _werk_sso_voorbeeld_status_bij()
    _sso_voorbeeld_uitleg = {
        "totalen": (
            "Onderstaande gegevens zijn als voorbeeld ingevuld \u2014 "
            "pas deze (indien nodig) aan.",
            "",
        ),
        "klanten": (
            "Onderstaande gegevens zijn als voorbeeld ingevuld \u2014 "
            "overschrijf of verwijder de rijen.",
            "",
        ),
        "typen": (
            "Onderstaande gegevens zijn als voorbeeld ingevuld \u2014 "
            "overschrijf of verwijder de rijen.",
            "De som van n en k over de typen posten moet overeenkomen met "
            "de SSO-brede totalen hierboven.",
        ),
        "klantentypen": (
            "Onderstaande gegevens zijn als voorbeeld ingevuld \u2014 "
            "overschrijf of verwijder de rijen.",
            "Voor elke klant moet de som van N_klant en waarde_laag over "
            "de typen posten overeenkomen met de klanttotalen hierboven.",
        ),
    }
    for _blok, _plek in sso_voorbeeld_plek.items():
        _tekst = _sso_voorbeeld_tekst(
            st.session_state.sso_voorbeeld_status[_blok],
            *_sso_voorbeeld_uitleg[_blok],
        )
        if _tekst:
            _plek.caption(_tekst)
        else:
            _plek.empty()

    if st.session_state.sso_error:
        st.error(st.session_state.sso_error)
    if st.session_state.sso_interval_waarschuwingen:
        st.warning("\n\n".join(st.session_state.sso_interval_waarschuwingen))

    # Los postenbestand van één klant: genereren, inlezen en verkennen.
    # Geen automatische aanpassing van SSO-steekproefgegevens of foutgrenzen.
    with st.expander("Postenbestand — genereren en inlezen", expanded=False):
        st.caption(
            "Afzonderlijk CSV-formaat: klant;post_id;type_post;bedrag "
            "(puntkomma als scheidingsteken, bedragen in euro's). "
            "Een voorbeeldbestand om de grootten van de posten te bekijken; "
            "het verandert de SSO-evaluatie niet automatisch."
        )
        bestaande_klanten = sorted({
            str(k).strip()
            for k in st.session_state.sso_klanten_totaal_tabel["klant"]
            if str(k).strip()
        })
        bestaande_typen = [
            str(t).strip()
            for t in st.session_state.sso_typen_posten_tabel["naam"]
            if str(t).strip()
        ]
        if not bestaande_typen:
            bestaande_typen = ["Overige posten"]
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            klant_voorbeeld = st.selectbox(
                "Klant voorbeeld",
                bestaande_klanten or ["Klant A"],
                key="sso_posten_klant",
            )
        with col_b:
            aantal_voorbeeld = st.number_input(
                "Aantal voorbeeldposten",
                min_value=1,
                max_value=100_000,
                value=250,
                step=50,
                key="sso_posten_aantal",
            )
        with col_c:
            typen_voorbeeld = st.multiselect(
                "Typen posten",
                bestaande_typen,
                default=bestaande_typen,
                key="sso_posten_typen",
            )
        with col_d:
            cv_voorbeeld = st.number_input(
                "CV van de postbedragen",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1,
                key="sso_posten_cv",
                help=(
                    "Variatiecoëfficiënt (standaardafwijking / gemiddelde) "
                    "van de verzonnen bedragen; het gemiddelde is 500 euro. "
                    "0 geeft gelijke posten. Posten zijn nooit groter dan het "
                    "steekproefinterval J = massa / n van de SSO-totalen; "
                    "daardoor zijn gemiddelde en CV iets lager."
                ),
            )
        if typen_voorbeeld:
            voorbeeld_df = _met_interval(
                maak_voorbeeld_postenbestand,
                klant_voorbeeld,
                int(aantal_voorbeeld),
                typen_voorbeeld,
                cv=float(cv_voorbeeld),
            )
            _bedragen = pd.to_numeric(voorbeeld_df["bedrag"].str.replace(",", "."))
            st.caption(
                "CV van de bedragen in dit voorbeeld: "
                f"{_nl(float(_bedragen.std(ddof=0) / _bedragen.mean()), 2)} "
                "(wijkt bij weinig posten af van de ingestelde CV)."
            )
            _posten_voorbeeld_csv = postenbestand_csv(voorbeeld_df)
            st.download_button(
                "Download voorbeeld-postenbestand (CSV)",
                data=_posten_voorbeeld_csv,
                file_name="postenbestand.csv",
                mime="text/csv",
                key="sso_posten_download",
            )
            _toon_lokaal_opslaan(
                "lok_dl_posten_voorbeeld", _posten_voorbeeld_csv, "postenbestand.csv"
            )
        else:
            st.warning(
                "Selecteer ten minste één type post om een voorbeeld te genereren."
            )
        st.file_uploader(
            "Postenbestand inlezen (CSV)",
            type=["csv"],
            key="sso_posten_upload",
            on_change=on_sso_postenbestand_upload,
        )
        st.caption(
            f"Maximaal {_limiet_tekst(MAX_BYTES, MAX_POSTEN)} per bestand"
            + (_LIMIET_LOKAAL_TEKST if _is_lokaal() else "")
            + "."
        )
        _toon_lokaal_inlezen(
            "lok_posten", on_sso_postenbestand_upload, _meld_postenbestand_fout
        )
        if st.session_state.sso_postenbestand_fout:
            st.error(
                "Postenbestand niet ingelezen: "
                + st.session_state.sso_postenbestand_fout
            )
        posten_df = st.session_state.sso_postenbestand
        if posten_df is not None:
            st.success(
                f"Ingelezen: {st.session_state.sso_postenbestand_naam} — "
                f"{len(posten_df):,} posten."
            )
            st.metric(
                "Totaal bedrag", "€ " + _nl(posten_df["bedrag_cent"].sum() / 100, 2)
            )
            st.dataframe(
                posten_df[list(POSTEN_KOLOMMEN)].head(100),
                width="stretch",
                hide_index=True,
            )
            samenvatting = (
                totalen_per_type_post(posten_df)
                .drop(columns=["bedrag_cent"])
                .assign(
                    waarde_laag=lambda d: d["waarde_laag"].apply(lambda x: _nl(x, 2))
                )
            )
            st.markdown("**Totalen per type post**")
            st.dataframe(samenvatting, width="stretch", hide_index=True)
            st.caption(
                "Dit zijn de totalen van dit bestand, niet noodzakelijk de "
                "populatietotalen. Overnemen in de klantentabel is daarom "
                "bewust niet automatisch."
            )

    sso_klanten_res = st.session_state.sso_klanten_res
    if sso_klanten_res:
        st.subheader("Resultaat")
        sso_samenvatting = pd.DataFrame([
            {
                "klant": klant,
                "max_fout_fractie": _nl(res["max_fout_convolutie"], 4),
                "max_fout_euro": _nl(res["max_fout_convolutie_geld"], 2),
            }
            for klant, res in sso_klanten_res.items()
        ])
        st.table(sso_samenvatting)

        st.divider()
        sso_samen_fractie, sso_samen_euro, _ = klanten_samen(sso_klanten_res)
        sso_totalen_rijen = [
            {
                "klant": KLANTEN_SAMEN_NAAM,
                "max_fout_fractie": _nl(sso_samen_fractie, 4),
                "max_fout_euro": _nl(sso_samen_euro, 2),
            }
        ]
        if st.session_state.sso_totaal_res is not None:
            sso_totalen_rijen.append({
                "klant": HELE_SSO_NAAM,
                "max_fout_fractie": _nl(
                    st.session_state.sso_totaal_res["max_fout_convolutie"], 4
                ),
                "max_fout_euro": _nl(
                    st.session_state.sso_totaal_res["max_fout_convolutie_geld"], 2
                ),
            })
        st.table(pd.DataFrame(sso_totalen_rijen))
        st.caption(
            "Klanten samen telt de grenzen van de klanten bij elkaar op. "
            "Dat is een voorzichtige schatting: de werkelijke grens voor "
            "alle klanten samen is meestal lager. Hele SSO is een aparte "
            "berekening op de gegevens van de hele SSO."
        )

        if maak_sso_rapport_pdf is None:
            st.caption(
                "Voor een PDF-rapport is het pakket \u2018reportlab\u2019 "
                "nodig (`pip install auditstat[pdf]`)."
            )
        elif st.session_state.sso_rapport_invoer is not None:
            st.checkbox(
                "Methodebeschrijving opnemen in het rapport",
                key="sso_rapport_methode",
                on_change=lambda: st.session_state.update(sso_rapport_pdf=None),
                help=(
                    "Voegt een pagina toe met de gekozen kalibratiemethode "
                    "en de aannames van het model."
                ),
            )
            if st.button("PDF-rapport maken", key="sso_rapport_maken"):
                if not {"methodebeschrijving", "resultaat_totaal", "voortgang"} <= set(
                    inspect.signature(maak_sso_rapport_pdf).parameters
                ):
                    # Een draaiend proces kan een oudere versie van de
                    # module in het geheugen houden dan de app verwacht.
                    st.session_state.sso_rapport_pdf = None
                    st.error(
                        "De geladen rapportmodule is verouderd ten opzichte "
                        "van de app. Herstart de app (lokaal: stop en start "
                        "Streamlit opnieuw; op Streamlit Cloud: Manage app "
                        "\u2192 Reboot app) en probeer het opnieuw."
                    )
                    st.stop()
                sso_rapport_balk = st.progress(
                    0.0, text="Rapport wordt opgebouwd\u2026"
                )
                try:
                    st.session_state.sso_rapport_pdf = maak_sso_rapport_pdf(
                        st.session_state.sso_rapport_invoer,
                        sso_klanten_res,
                        st.session_state.sso_klanten_waarschuwingen,
                        methodebeschrijving=st.session_state.sso_rapport_methode,
                        resultaat_totaal=st.session_state.sso_totaal_res,
                        voortgang=lambda fractie, tekst: sso_rapport_balk.progress(
                            fractie, text=tekst
                        ),
                    )
                except Exception as e:  # noqa: BLE001 - toon elke fout aan de gebruiker
                    st.session_state.sso_rapport_pdf = None
                    st.error(f"Het rapport kon niet worden gemaakt: {e}")
                finally:
                    sso_rapport_balk.empty()
            if st.session_state.sso_rapport_pdf is not None:
                st.download_button(
                    "PDF-rapport downloaden",
                    data=st.session_state.sso_rapport_pdf,
                    file_name="sso_rapport.pdf",
                    mime="application/pdf",
                    key="sso_rapport_download",
                    help=(
                        "Bevat de invoer waarmee is gerekend, de resultaten "
                        "per klant en de kanskrommen."
                    ),
                )
                _toon_lokaal_opslaan(
                    "lok_dl_pdf", st.session_state.sso_rapport_pdf, "sso_rapport.pdf"
                )

        sso_totaal_res = st.session_state.sso_totaal_res
        if sso_totaal_res is not None:
            st.markdown("#### Hele SSO")
            st.caption(
                "Dit resultaat is niet de optelling van de resultaten van de "
                "afzonderlijke klanten, maar een eigenstandige berekening die "
                "alleen uitgaat van de gegevens van de hele SSO: n, k, de "
                "totale massa, IHR, IBR, CAR en de materialiteit."
            )
            sso_totaal_col1, sso_totaal_col2 = st.columns(2)
            sso_totaal_col1.metric(
                "Maximale fout (fractie)", _nl(sso_totaal_res["max_fout_convolutie"], 4)
            )
            sso_totaal_col2.metric(
                "Maximale fout (euro\u2019s)",
                _nl(sso_totaal_res["max_fout_convolutie_geld"], 2),
            )
            st.table(
                sso_totaal_res["steekproeven"][
                    ["naam", "waarde_laag", "n_laag", "k_laag"]
                ].assign(
                    waarde_laag=lambda d: d["waarde_laag"].apply(lambda x: _nl(x, 2)),
                    n_laag=lambda d: d["n_laag"].apply(lambda x: _nl(x, 0)),
                    k_laag=lambda d: d["k_laag"].apply(lambda x: _nl(x, 0)),
                )
            )
            _fig_totaal = plot_kanskromme(sso_totaal_res)
            st.pyplot(_fig_totaal)
            plt.close(_fig_totaal)

        if st.session_state.sso_klanten_waarschuwingen:
            alle_waarschuwingen = [
                f"Klant '{klant}': {w}"
                for klant, ws in st.session_state.sso_klanten_waarschuwingen.items()
                for w in ws
            ]
            st.warning("\n\n".join(alle_waarschuwingen))

        for sso_klant_getoond, sso_klant_res in sso_klanten_res.items():
            st.markdown(f"#### {sso_klant_getoond}")
            sso_klant_col1, sso_klant_col2 = st.columns(2)
            sso_klant_col1.metric(
                "Maximale fout (fractie)", _nl(sso_klant_res["max_fout_convolutie"], 4)
            )
            sso_klant_col2.metric(
                "Maximale fout (euro\u2019s)",
                _nl(sso_klant_res["max_fout_convolutie_geld"], 2),
            )
            sso_klant_steekproeven_tabel = sso_klant_res["steekproeven"][
                ["naam", "waarde_laag", "n_laag", "k_laag"]
            ].assign(
                waarde_laag=lambda d: d["waarde_laag"].apply(lambda x: _nl(x, 2)),
                n_laag=lambda d: d["n_laag"].apply(lambda x: _nl(x, 2)),
                k_laag=lambda d: d["k_laag"].apply(lambda x: _nl(x, 2)),
            )
            st.table(sso_klant_steekproeven_tabel)
            sso_klant_fig = plot_kanskromme(sso_klant_res)
            st.pyplot(sso_klant_fig)
            plt.close(sso_klant_fig)

# Theorie-tabblad: de wiskundige onderbouwing per deelonderwerp, apart van
# de werktabbladen zodat een gebruiker die er niet in geïnteresseerd is er
# niet doorheen hoeft te scrollen. Dit is een eerste versie: alleen de
# gewone wiskundige afleiding/redenering, nog geen formeel Lean-bewijs (dat
# is een apart, toekomstig traject — zie AGENTS.md).
with tab_theorie:
    # De theorietekst staat in theorie_SSO.qmd (zie auditstat/sso/theorie_qmd.py).
    try:
        _theorie = lees_theorie_qmd(Path(__file__).parent / "theorie_SSO.qmd")
    except (OSError, ValueError) as _fout:
        st.error(f"theorie_SSO.qmd kon niet worden gelezen: {_fout}")
    else:
        st.subheader(_theorie.titel or "Theoretische achtergrond")
        if _theorie.inleiding:
            st.caption(_theorie.inleiding)
        _fig_nr = 0  # doorlopende figuurnummering, zoals Quarto
        for _i, _sectie in enumerate(_theorie.secties):
            with st.expander(_sectie.titel, expanded=(_i == 0)):
                # Rekenblokken en figuurblokken in één sectie delen hun variabelen
                # (zoals in een Quarto-document); elke sectie en sessie begint leeg.
                _omgeving: dict = {"__name__": "theorie_rekenblok"}
                for _blok in _sectie.blokken:
                    if isinstance(_blok, str):
                        st.markdown(_blok)
                    elif isinstance(_blok, Rekenblok):
                        _uitvoer = io.StringIO()
                        try:
                            with contextlib.redirect_stdout(_uitvoer):
                                exec(_blok.code, _omgeving)
                        except Exception as _fout:
                            _uitvoer.write(f"Fout bij uitvoeren: {_fout}")
                        if _blok.echo:
                            st.code(_blok.code, language="python")
                        if _uitvoer.getvalue().strip():
                            st.code(_uitvoer.getvalue().rstrip(), language="text")
                        # Alleen figuren sluiten die dit blok zelf heeft gemaakt: plt.close("all")
                        # zou ook figuren van andere gelijktijdige sessies sluiten.
                        for _w in list(_omgeving.values()):
                            if isinstance(_w, Figure):
                                plt.close(_w)
                    elif _blok.label in THEORIE_FIGUREN:
                        _fig_theorie = THEORIE_FIGUREN[_blok.label]()
                        st.pyplot(_fig_theorie)
                        plt.close(_fig_theorie)
                        _fig_nr += 1
                        if _blok.bijschrift:
                            st.caption(f"Figuur {_fig_nr}: {_blok.bijschrift}")
                    elif _blok.code:
                        # Figuur uit de code in het qmd; de figuur staat in `fig`.
                        # plt.show() overslaan (niet nodig in de app).
                        _code = "\n".join(
                            _r
                            for _r in _blok.code.split("\n")
                            if _r.strip() != "plt.show()"
                        )
                        try:
                            exec(_code, _omgeving)
                            _fig_theorie = _omgeving["fig"]
                        except Exception as _fout:
                            st.error(f"Figuur '{_blok.label}' kon niet worden getekend: {_fout}")
                        else:
                            st.pyplot(_fig_theorie)
                            plt.close(_fig_theorie)
                            _fig_nr += 1
                            if _blok.bijschrift:
                                st.caption(f"Figuur {_fig_nr}: {_blok.bijschrift}")
                    else:
                        st.error(f"Onbekende figuur in theorie_SSO.qmd: {_blok.label}")
