"""Testvoorbeelden voor Stapp: massabestanden met gelijke posten en uitkomst.

Stapp werkt per stratum met een massabestand (``id``, ``bedrag``,
``bedrag_fout``) waaruit het programma zelf systematisch ``n_laag`` posten
trekt. Deze module zet een invoertabel van
``evalueer_geldsteek_gestratificeerd()`` om naar zulke massabestanden en
berekent de bijbehorende referentie-uitkomst.

Opzet per stratum:

* Alle ``N`` posten van het laagstratum zijn even groot (``waarde_laag / N``,
  afgerond op hele centen) met ``N > n_laag``, zodat geen enkele post groter
  is dan of gelijk is aan het steekproefinterval.
* Alle posten krijgen hetzelfde foutbedrag in hele centen, afgeleid uit de
  foutfractie ``k_laag / n_laag``.
* Een eigen hoogstratum uit de evaluatietabel (posten groter dan of gelijk
  aan het steekproefinterval) wordt niet ondersteund; het massabestand bevat
  uitsluitend het laagstratum.
* Voor de referentie-evaluatie worden de parameters precies zo omgezet als
  Stapp ze bij niet-gecorrigeerde fouten doorgeeft aan
  ``evalueer_geldsteek_gestratificeerd()``: ``waarde_laag = (N - n) * bedrag``,
  ``waarde_hoog = n * bedrag``, ``fout_hoog = n * bedrag_fout``, ``n_laag = n``
  en ``k_laag = n * (bedrag_fout / bedrag)``. Het hoogstratum in de
  referentie-evaluatie bestaat dus uitsluitend uit de ``n`` getrokken posten.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile

import numpy as np
import pandas as pd

from auditstat.geldsteek_gestratificeerd.evalueer_geldsteek_gestratificeerd import (
    evalueer_geldsteek_gestratificeerd,
)

INVOERKOLOMMEN = [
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
]


def standaard_aantallen(steekproeven: pd.DataFrame) -> pd.DataFrame:
    """Voorstel voor het aantal posten N in de massa per stratum.

    Kiest minstens 200 en minstens tien keer ``n_laag``, maar altijd hoog
    genoeg zodat ``N > n_laag`` geldt en het niet-gecorrigeerde foutbedrag van
    de getrokken posten ruim onder de materialiteit blijft.
    """
    aantallen = []
    for _, rij in steekproeven.iterrows():
        # Bereken de ondergrenzen voor N op basis van n_laag, k_laag en materialiteit.
        n = int(math.ceil(float(rij["n_laag"])))
        k = float(rij["k_laag"]) if "k_laag" in steekproeven.columns else 0.0
        mat = (
            float(rij["materialiteit"])
            if "materialiteit" in steekproeven.columns
            else 0.01
        )
        min_fout = math.ceil(1.2 * k / mat) + 2 if k > 0 and mat > 0 else 0
        min_mat_laag = (
            math.ceil(1.2 * max(0.0, n - k) / (1.0 - mat)) + 2 if 0.0 < mat < 1.0 else 0
        )
        aantallen.append(max(200, n * 10, n + 1, min_fout, min_mat_laag))
    return pd.DataFrame({
        "naam": steekproeven["naam"].astype(str).to_numpy(),
        "aantal_massa_laag": aantallen,
    })


def _veilige_naam(naam: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(naam)).strip("_") or "stratum"


def _maak_stratum_massa(rij: pd.Series, aantal_massa: int, prefix: str) -> dict:
    """Maak de gelijke posten en omgezette evaluatieparameters voor een stratum."""
    naam = str(rij["naam"])
    waarde_laag = float(rij["waarde_laag"])
    n_float = float(rij["n_laag"])
    k = float(rij["k_laag"])
    mat = float(rij["materialiteit"])

    # Controleer of de invoer geschikt is voor een massabestand met gelijke posten.
    if waarde_laag <= 0:
        raise ValueError(f"Stratum '{naam}': waarde_laag moet groter zijn dan 0.")
    if n_float < 0 or n_float != int(n_float):
        raise ValueError(
            f"Stratum '{naam}': n_laag ({n_float}) moet een niet-negatief "
            "geheel getal zijn."
        )
    n = int(n_float)
    if k < 0 or k > n:
        raise ValueError(
            f"Stratum '{naam}': k_laag ({k}) moet tussen 0 en n_laag ({n}) liggen."
        )
    if aantal_massa <= n:
        raise ValueError(
            f"Stratum '{naam}': het aantal posten in de massa ({aantal_massa}) "
            f"moet groter zijn dan n_laag ({n})."
        )

    # Bereken het bedrag en foutbedrag per post in hele eurocenten.
    bedrag_cent = int(round(waarde_laag * 100 / aantal_massa))
    if bedrag_cent < 1:
        raise ValueError(
            f"Stratum '{naam}': bij {aantal_massa} posten is een post kleiner "
            "dan een cent; kies minder posten in de massa."
        )
    taint = k / n if n > 0 else 0.0
    fout_cent = int(round(bedrag_cent * taint))
    k_real = n * (fout_cent / bedrag_cent) if n > 0 else 0.0

    # Bereken de parameters zoals Stapp ze doorgeeft aan auditstat.
    waarde_laag_eval = (aantal_massa - n) * bedrag_cent / 100
    waarde_hoog_eval = n * bedrag_cent / 100
    fout_hoog_eval = n * fout_cent / 100
    populatie_eval = waarde_laag_eval + waarde_hoog_eval

    # Controleer of de omgezette parameters binnen de materialiteitsgrenzen blijven.
    if fout_hoog_eval >= mat * populatie_eval:
        min_n = math.floor(k_real / mat) + 1 if mat > 0 else aantal_massa + 1
        raise ValueError(
            f"Stratum '{naam}': het foutbedrag van de getrokken posten "
            f"(€ {fout_hoog_eval:.2f}) is minstens zo groot als de "
            f"materialiteit (€ {mat * populatie_eval:.2f}). Kies een groter "
            f"aantal posten in de massa (minimaal ongeveer {min_n})."
        )
    mat_laag_eval = (mat * populatie_eval - fout_hoog_eval) / waarde_laag_eval
    if mat_laag_eval >= 1.0:
        raise ValueError(
            f"Stratum '{naam}': de resterende materialiteit voor het "
            "laagstratum is minstens 100%. Kies een groter aantal posten in "
            "de massa."
        )

    # Stel de posten van het massabestand samen.
    ids = [f"{prefix}-{i + 1:06d}" for i in range(aantal_massa)]
    bedragen = np.full(aantal_massa, bedrag_cent, dtype=np.int64)
    fouten = np.full(aantal_massa, fout_cent, dtype=np.int64)
    interval = (aantal_massa * bedrag_cent / 100) / n if n > 0 else None

    return {
        "ids": ids,
        "bedragen_cent": bedragen,
        "fouten_cent": fouten,
        "waarde_laag_eval": waarde_laag_eval,
        "waarde_hoog_eval": waarde_hoog_eval,
        "fout_hoog_eval": fout_hoog_eval,
        "n_laag": n,
        "k_real": k_real,
        "bedrag_per_post": bedrag_cent / 100,
        "fout_per_post": fout_cent / 100,
        "interval": interval,
    }


def genereer_voorbeeld_stapp(
    steekproeven: pd.DataFrame,
    aantallen: pd.DataFrame | None = None,
    instellingen: dict | None = None,
) -> dict:
    """Maak een deterministisch Stapp-voorbeeld uit een evaluatie-invoertabel.

    Parameters
    ----------
    steekproeven : DataFrame
        Kolommen als bij ``evalueer_geldsteek_gestratificeerd`` (minimaal
        ``naam``, ``waarde_laag``, ``n_laag``, ``k_laag``). Ontbrekende
        optionele kolommen krijgen de standaardwaarden; ``waarde_hoog`` en
        ``fout_hoog`` moeten 0 zijn of ontbreken.
    aantallen : DataFrame, optioneel
        Kolommen ``naam`` en ``aantal_massa_laag``. Standaard
        ``standaard_aantallen(steekproeven)``.
    instellingen : dict, optioneel
        ``zekerheid``, ``model`` en ``granulariteit`` (standaard 0,95,
        binomiaal en 10.000).

    Returns
    -------
    dict
        Bevat ``massa`` (``id``, ``bedrag``, ``bedrag_fout``),
        ``steekproeven`` (de omgezette invoertabel voor auditstat),
        ``strata`` (overzicht per stratum), ``resultaat`` (uitkomst van
        ``evalueer_geldsteek_gestratificeerd``) en ``instellingen``.
    """
    instellingen = {
        "zekerheid": 0.95,
        "model": "binomiaal",
        "granulariteit": 10_000,
        **(instellingen or {}),
    }

    # Vul ontbrekende optionele kolommen aan met standaardwaarden.
    invoer = steekproeven.copy()
    for kolom, standaard in (
        ("ihr", "H"),
        ("ibr", "H"),
        ("car", "H"),
        ("waarde_hoog", 0.0),
        ("fout_hoog", 0.0),
        ("materialiteit", 0.01),
    ):
        if kolom not in invoer.columns:
            invoer[kolom] = standaard
    invoer = invoer[INVOERKOLOMMEN].reset_index(drop=True)
    invoer["waarde_hoog"] = invoer["waarde_hoog"].fillna(0.0)
    invoer["fout_hoog"] = invoer["fout_hoog"].fillna(0.0)

    if invoer.empty:
        raise ValueError("De invoertabel is leeg.")

    # Weiger een eigen hoogstratum in de invoertabel, omdat deze generator alleen laagstrata verwerkt.
    if (invoer["waarde_hoog"] > 0).any() or (invoer["fout_hoog"] > 0).any():
        raise ValueError(
            "Een eigen hoogstratum in de invoertabel wordt niet ondersteund; "
            "zet waarde_hoog en fout_hoog op 0."
        )

    # Controleer of de stratumvoorvoegsels voor de post-id's uniek zijn.
    voorvoegsels = [_veilige_naam(n) for n in invoer["naam"]]
    if len(set(voorvoegsels)) != len(voorvoegsels):
        raise ValueError(
            "Twee stratumnamen geven dezelfde id-voorvoegsels; gebruik "
            "duidelijk verschillende namen."
        )

    if aantallen is None:
        aantallen = standaard_aantallen(invoer)
    aantallen = aantallen.set_index(aantallen["naam"].astype(str))

    massa_ids: list[str] = []
    massa_bedragen: list[np.ndarray] = []
    massa_fouten: list[np.ndarray] = []
    gerealiseerd = invoer.copy()
    strata_rijen = []

    for i, rij in invoer.iterrows():
        naam = str(rij["naam"])
        if naam not in aantallen.index:
            raise ValueError(f"Geen aantal posten opgegeven voor stratum '{naam}'.")
        n_massa = int(aantallen.loc[naam, "aantal_massa_laag"])
        prefix = voorvoegsels[i]

        stratum = _maak_stratum_massa(rij, n_massa, prefix)
        massa_ids += stratum["ids"]
        massa_bedragen.append(stratum["bedragen_cent"])
        massa_fouten.append(stratum["fouten_cent"])

        # Zet de omgezette parameters klaar zoals Stapp ze doorgeeft.
        gerealiseerd.loc[i, "waarde_laag"] = stratum["waarde_laag_eval"]
        gerealiseerd.loc[i, "n_laag"] = stratum["n_laag"]
        gerealiseerd.loc[i, "k_laag"] = stratum["k_real"]
        gerealiseerd.loc[i, "waarde_hoog"] = stratum["waarde_hoog_eval"]
        gerealiseerd.loc[i, "fout_hoog"] = stratum["fout_hoog_eval"]

        strata_rijen.append({
            "naam": naam,
            "id_voorvoegsel": prefix,
            "aantal_massa_laag": n_massa,
            "n_laag": stratum["n_laag"],
            "bedrag_per_post": stratum["bedrag_per_post"],
            "fout_per_post": stratum["fout_per_post"],
            "interval": stratum["interval"],
            "k_laag_gevraagd": float(rij["k_laag"]),
            "k_laag_gerealiseerd": stratum["k_real"],
        })

    # Bundel alle posten in een DataFrame met bedragen in euro's.
    massa = pd.DataFrame({
        "id": np.array(massa_ids),
        "bedrag": np.concatenate(massa_bedragen) / 100,
        "bedrag_fout": np.concatenate(massa_fouten) / 100,
    })
    gerealiseerd["waarde_laag"] = gerealiseerd["waarde_laag"].astype(float)
    gerealiseerd["n_laag"] = gerealiseerd["n_laag"].astype(int)

    # Voer de referentie-evaluatie uit op de omgezette parameters.
    resultaat = evalueer_geldsteek_gestratificeerd(
        gerealiseerd,
        model=instellingen["model"],
        zekerheid=instellingen["zekerheid"],
        methode="FFT samen",
        granulariteit=instellingen["granulariteit"],
    )
    return {
        "massa": massa,
        "steekproeven": gerealiseerd,
        "strata": pd.DataFrame(strata_rijen),
        "resultaat": resultaat,
        "instellingen": instellingen,
    }


def _csv(df: pd.DataFrame) -> str:
    """Formatteer een DataFrame als CSV met ';' en eurocenten met komma."""
    uit = df.copy()
    for kolom in ("bedrag", "bedrag_fout"):
        if kolom in uit.columns:
            uit[kolom] = uit[kolom].map(lambda x: f"{x:.2f}".replace(".", ","))
    return uit.to_csv(sep=";", index=False, lineterminator="\r\n")


def _per_stratum(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Splits de massatabel per stratum op het voorvoegsel voor het eerste '-'."""
    voorvoegsel = df["id"].str.split("-", n=1).str[0]
    return {v: df[voorvoegsel == v] for v in dict.fromkeys(voorvoegsel.tolist())}


def _uitleg_tekst() -> str:
    """Stel de toelichting voor voorbeeld.json op."""
    return (
        "Fictief testvoorbeeld van auditstat. Bedragen in hele eurocenten, "
        "';' als scheidingsteken en ',' als decimaalteken. Het stratum is af "
        "te lezen aan het voorvoegsel van de id. massa_<stratum>.csv bevat "
        "alle N posten van de massa van dat stratum, elk met hetzelfde bedrag "
        "(waarde_laag / N, afgerond op hele centen) en hetzelfde foutbedrag "
        "(bedrag_fout, afgerond op hele centen). Het massabestand bevat geen "
        "posten groter dan of gelijk aan het interval (geen eigen hoogstratum "
        "uit de evaluatietabel): Stapp trekt zelf systematisch n posten en de "
        "auditor vult de bijbehorende foutbedragen als niet-gecorrigeerde "
        "fouten in. De evaluatie in dit bestand gebruikt de parameters zoals "
        "Stapp ze doorgeeft aan evalueer_geldsteek_gestratificeerd(): "
        "waarde_laag = (N - n) * bedrag, waarde_hoog = n * bedrag, fout_hoog = "
        "n * bedrag_fout, n_laag = n en k_laag = n * (bedrag_fout / bedrag). "
        "Het hoogstratum in deze evaluatie bestaat dus uitsluitend uit de n "
        "getrokken posten."
    )


def voorbeeld_samenvatting(voorbeeld: dict) -> dict:
    """Bouw de samenvatting met parameters en uitkomsten voor voorbeeld.json."""
    res = voorbeeld["resultaat"]
    uitkomst = {
        sleutel: {
            "euro": float(res[f"{sleutel}_geld"]),
            "fractie": float(res[sleutel]),
        }
        for sleutel in (
            "min_fout_convolutie",
            "modus_fout_convolutie",
            "gemiddelde_fout_convolutie",
            "max_fout_convolutie",
        )
    }
    return {
        "uitleg": _uitleg_tekst(),
        "instellingen": voorbeeld["instellingen"],
        "aantal_posten_massa": int(len(voorbeeld["massa"])),
        "aantal_posten_te_trekken": int(voorbeeld["steekproeven"]["n_laag"].sum()),
        "totale_waarde_massa": float(voorbeeld["massa"]["bedrag"].sum()),
        "strata": voorbeeld["strata"].to_dict(orient="records"),
        "invoer_van_de_evaluatie": json.loads(
            voorbeeld["steekproeven"].to_json(orient="records")
        ),
        "uitkomst_auditstat": uitkomst,
    }


def maak_voorbeeld_zip(voorbeeld: dict, pdf: bytes | None = None) -> bytes:
    """Maak een zip-archief met massabestanden per stratum, voorbeeld.json en optioneel rapport.pdf."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        # Schrijf per stratum het massabestand, gevolgd door de samenvatting en het rapport.
        for naam, deel in _per_stratum(voorbeeld["massa"]).items():
            z.writestr(f"massa_{naam}.csv", _csv(deel))
        z.writestr(
            "voorbeeld.json",
            json.dumps(voorbeeld_samenvatting(voorbeeld), indent=2, ensure_ascii=False),
        )
        if pdf is not None:
            z.writestr("rapport.pdf", pdf)
    return buf.getvalue()
