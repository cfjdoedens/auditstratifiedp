"""Testvoorbeelden voor Stapp: massabestand, getrokkenpostenbestand en uitkomst.

Stapp heeft geen invoertabel met n en k, maar twee bestanden: de massa
(``id``, ``bedrag``) en de getrokken en geevalueerde posten (``id``,
``bedrag``, ``bedrag_fout``). Deze module maakt uit een invoertabel van
``evalueer_geldsteek_gestratificeerd`` zulke bestanden, volledig fictief en
reproduceerbaar (``seed``), samen met de uitkomst van deze app op precies die
bestanden.

Opzet per stratum:

* Laagstratum: ``aantal_massa_laag`` posten met lognormale bedragen die in
  hele centen optellen tot ``waarde_laag``. Daaruit worden ``n_laag`` posten
  getrokken, met kans evenredig aan het bedrag (geldsteekproef, zonder
  teruglegging).
* Fouten: ``k_laag`` is de som van de foutfracties (taints). Alleen een klein
  aantal getrokken posten is fout (minimaal ``ceil(k_laag)``, hoogstens twee
  keer zoveel); de fracties zijn scheef verdeeld en hoogstens 1.
* Hoogstratum: ``aantal_massa_hoog`` posten die samen ``waarde_hoog`` zijn;
  die worden allemaal beoordeeld (dus ook in het getrokkenbestand). De
  ``fout_hoog`` zit in een of enkele posten.

Door het afronden op centen wijkt de gerealiseerde som van de foutfracties
iets af van ``k_laag``. De uitkomst wordt daarom berekend met de
gerealiseerde waarden (die staan in ``steekproeven``).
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

_SIGMA_STANDAARD = 0.9


def standaard_aantallen(steekproeven: pd.DataFrame) -> pd.DataFrame:
    """Voorstel voor het aantal posten in de massa per stratum.

    Laag: tien keer de steekproefomvang (minimaal 200). Hoog: 3 posten als er
    een hoogstratum is, anders 0. De gebruiker kan dit overschrijven.
    """
    return pd.DataFrame({
        "naam": steekproeven["naam"].astype(str).to_numpy(),
        "aantal_massa_laag": [
            max(200, int(math.ceil(float(n))) * 10) for n in steekproeven["n_laag"]
        ],
        "aantal_massa_hoog": [
            3 if float(w) > 0 else 0 for w in steekproeven["waarde_hoog"].fillna(0)
        ],
    })


def _cent(x: float) -> int:
    return int(round(float(x) * 100))


def _verdeel_in_centen(
    totaal_cent: int, aantal: int, rng: np.random.Generator, sigma: float
) -> np.ndarray:
    """Lognormale bedragen in hele centen (minimaal 1) met exact deze som."""
    if aantal <= 0:
        if totaal_cent != 0:
            raise ValueError("Een waarde zonder posten kan niet worden verdeeld.")
        return np.zeros(0, dtype=np.int64)
    if totaal_cent < aantal:
        raise ValueError(
            f"De waarde ({totaal_cent / 100:.2f} euro) is te klein voor "
            f"{aantal} posten van minimaal een cent."
        )
    w = rng.lognormal(0.0, sigma, aantal)
    b = np.maximum(1, np.floor(w / w.sum() * totaal_cent)).astype(np.int64)
    verschil = int(totaal_cent - b.sum())
    if verschil > 0:
        b[int(np.argmax(b))] += verschil
    elif verschil < 0:
        for i in np.argsort(-b):
            neem = min(-verschil, int(b[i]) - 1)
            b[i] -= neem
            verschil += neem
            if verschil == 0:
                break
    return b


def _verdeel_met_plafond(
    totaal: float, plafonds: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Verdeel ``totaal`` scheef over posten, elk hoogstens zijn plafond."""
    m = len(plafonds)
    w = rng.gamma(0.5, size=m) + 1e-9
    t = np.zeros(m)
    vast = np.zeros(m, dtype=bool)
    rest = float(totaal)
    for _ in range(m + 1):
        vrij = ~vast
        t[vrij] = rest * w[vrij] / w[vrij].sum()
        over = vrij & (t > plafonds)
        if not over.any():
            break
        t[over] = plafonds[over]
        vast |= over
        rest = float(totaal) - t[vast].sum()
        if vast.all():
            break
    return t


def _veilige_naam(naam: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(naam)).strip("_") or "stratum"


def _laag_stratum(rij, aantal_massa, rng, sigma, prefix):
    n = float(rij["n_laag"])
    if n != int(n):
        raise ValueError(
            f"Stratum '{rij['naam']}': n_laag ({n}) is niet geheel; een "
            "voorbeeld met afzonderlijke posten heeft een geheel aantal nodig."
        )
    n = int(n)
    k = float(rij["k_laag"])
    if n > aantal_massa:
        raise ValueError(
            f"Stratum '{rij['naam']}': n_laag ({n}) is groter dan het aantal "
            f"posten in de massa ({aantal_massa})."
        )
    bedragen = _verdeel_in_centen(_cent(rij["waarde_laag"]), aantal_massa, rng, sigma)
    ids = [f"{prefix}-{i + 1:06d}" for i in range(aantal_massa)]
    if n == 0:
        return ids, bedragen, [], [], []
    gekozen = rng.choice(
        aantal_massa, size=n, replace=False, p=bedragen / bedragen.sum()
    )
    fout = np.zeros(n, dtype=np.int64)
    if k > 0:
        m_min = int(math.ceil(k - 1e-9))
        extra = int(rng.integers(0, min(n - m_min, m_min) + 1))
        m = m_min + extra
        fout_posten = rng.choice(n, size=m, replace=False)
        taints = _verdeel_met_plafond(k, np.ones(m), rng)
        b = bedragen[gekozen[fout_posten]]
        fout[fout_posten] = np.clip(np.rint(taints * b).astype(np.int64), 1, b)
    return ids, bedragen, gekozen, fout, None


def _hoog_stratum(rij, aantal_massa, rng, sigma, prefix):
    waarde = _cent(rij["waarde_hoog"])
    fout_cent = _cent(rij["fout_hoog"])
    if aantal_massa <= 0:
        if waarde > 0 or fout_cent > 0:
            raise ValueError(
                f"Stratum '{rij['naam']}': er is een hoogstratum, maar het aantal "
                "posten daarvan in de massa is 0."
            )
        return [], np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    bedragen = _verdeel_in_centen(waarde, aantal_massa, rng, sigma)
    ids = [f"{prefix}-H{i + 1:03d}" for i in range(aantal_massa)]
    fout = np.zeros(aantal_massa, dtype=np.int64)
    if fout_cent > 0:
        m = int(rng.integers(1, min(aantal_massa, 3) + 1))
        keuze = rng.choice(aantal_massa, size=m, replace=False)
        if bedragen[keuze].sum() < fout_cent:
            keuze = np.arange(aantal_massa)
        delen = _verdeel_met_plafond(
            float(fout_cent), bedragen[keuze].astype(float), rng
        )
        cent = np.minimum(np.floor(delen).astype(np.int64), bedragen[keuze])
        rest = fout_cent - int(cent.sum())
        for i in np.argsort(-(bedragen[keuze] - cent)):
            if rest == 0:
                break
            ruimte = int(bedragen[keuze][i] - cent[i])
            plus = min(rest, ruimte)
            cent[i] += plus
            rest -= plus
        fout[keuze] = cent
    return ids, bedragen, fout


def genereer_voorbeeld_stapp(
    steekproeven: pd.DataFrame,
    aantallen: pd.DataFrame | None = None,
    instellingen: dict | None = None,
    seed: int = 1,
    sigma: float = _SIGMA_STANDAARD,
) -> dict:
    """Maak een Stapp-voorbeeld uit een invoertabel van de evaluatie.

    Parameters
    ----------
    steekproeven : DataFrame
        Kolommen als bij ``evalueer_geldsteek_gestratificeerd`` (minimaal
        ``naam``, ``waarde_laag``, ``n_laag``, ``k_laag``). Ontbrekende
        optionele kolommen krijgen de standaardwaarden.
    aantallen : DataFrame, optioneel
        Kolommen ``naam``, ``aantal_massa_laag``, ``aantal_massa_hoog``.
        Standaard ``standaard_aantallen(steekproeven)``.
    instellingen : dict
        ``zekerheid``, ``model``, ``granulariteit`` (standaard 0,95,
        binomiaal, 10.000).
    seed : int
        Voor reproduceerbaarheid.

    Returns
    -------
    dict met ``massa`` (id, bedrag), ``getrokken`` (id, bedrag,
    bedrag_fout), ``steekproeven`` (de gerealiseerde invoertabel),
    ``strata`` (aantallen per stratum), ``resultaat`` (uitkomst van
    ``evalueer_geldsteek_gestratificeerd``), ``instellingen`` en ``seed``.
    """
    instellingen = {
        "zekerheid": 0.95,
        "model": "binomiaal",
        "granulariteit": 10_000,
        **(instellingen or {}),
    }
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
    voorvoegsels = [_veilige_naam(n) for n in invoer["naam"]]
    if len(set(voorvoegsels)) != len(voorvoegsels):
        raise ValueError(
            "Twee stratumnamen geven dezelfde id-voorvoegsels; gebruik "
            "duidelijk verschillende namen."
        )
    if aantallen is None:
        aantallen = standaard_aantallen(invoer)
    aantallen = aantallen.set_index(aantallen["naam"].astype(str))

    rng = np.random.default_rng(seed)
    massa_ids: list[str] = []
    massa_bedragen: list[np.ndarray] = []
    getr_ids: list[str] = []
    getr_bedragen: list[np.ndarray] = []
    getr_fout: list[np.ndarray] = []
    gerealiseerd = invoer.copy()
    strata_rijen = []

    for i, rij in invoer.iterrows():
        naam = str(rij["naam"])
        if naam not in aantallen.index:
            raise ValueError(f"Geen aantallen opgegeven voor stratum '{naam}'.")
        n_massa_laag = int(aantallen.loc[naam, "aantal_massa_laag"])
        n_massa_hoog = int(aantallen.loc[naam, "aantal_massa_hoog"])
        prefix = voorvoegsels[i]

        ids_l, b_l, gekozen, fout_l, _ = _laag_stratum(
            rij, n_massa_laag, rng, sigma, prefix
        )
        ids_h, b_h, fout_h = _hoog_stratum(rij, n_massa_hoog, rng, sigma, prefix)

        massa_ids += ids_l + ids_h
        massa_bedragen += [b_l, b_h]
        if len(gekozen):
            getr_ids += [ids_l[j] for j in gekozen]
            getr_bedragen.append(b_l[gekozen])
            getr_fout.append(np.asarray(fout_l))
            k_real = float((np.asarray(fout_l) / b_l[gekozen]).sum())
            m_fout = int((np.asarray(fout_l) > 0).sum())
        else:
            k_real, m_fout = 0.0, 0
        getr_ids += ids_h
        getr_bedragen.append(b_h)
        getr_fout.append(fout_h)

        gerealiseerd.loc[i, "waarde_laag"] = b_l.sum() / 100
        gerealiseerd.loc[i, "n_laag"] = len(gekozen)
        gerealiseerd.loc[i, "k_laag"] = k_real
        gerealiseerd.loc[i, "waarde_hoog"] = b_h.sum() / 100
        gerealiseerd.loc[i, "fout_hoog"] = fout_h.sum() / 100
        strata_rijen.append({
            "naam": naam,
            "id_voorvoegsel": prefix,
            "aantal_massa_laag": n_massa_laag,
            "aantal_massa_hoog": n_massa_hoog,
            "aantal_getrokken_laag": int(len(gekozen)),
            "aantal_beoordeeld_hoog": n_massa_hoog,
            "aantal_foute_posten_laag": m_fout,
            "aantal_foute_posten_hoog": int((fout_h > 0).sum()),
            "k_laag_gevraagd": float(rij["k_laag"]),
            "k_laag_gerealiseerd": k_real,
        })

    ids = np.array(massa_ids)
    bedragen = np.concatenate(massa_bedragen)
    volgorde = rng.permutation(len(ids))
    massa = pd.DataFrame({"id": ids[volgorde], "bedrag": bedragen[volgorde] / 100})
    getrokken = pd.DataFrame({
        "id": getr_ids,
        "bedrag": np.concatenate(getr_bedragen) / 100,
        "bedrag_fout": np.concatenate(getr_fout) / 100,
    })
    gerealiseerd["waarde_laag"] = gerealiseerd["waarde_laag"].astype(float)
    gerealiseerd["n_laag"] = gerealiseerd["n_laag"].astype(int)

    resultaat = evalueer_geldsteek_gestratificeerd(
        gerealiseerd,
        model=instellingen["model"],
        zekerheid=instellingen["zekerheid"],
        methode="FFT samen",
        granulariteit=instellingen["granulariteit"],
    )
    return {
        "massa": massa,
        "getrokken": getrokken,
        "steekproeven": gerealiseerd,
        "strata": pd.DataFrame(strata_rijen),
        "resultaat": resultaat,
        "instellingen": instellingen,
        "seed": seed,
    }


def _csv(df: pd.DataFrame) -> str:
    """CSV met ';' en een komma als decimaalteken (twee decimalen)."""
    uit = df.copy()
    for kolom in ("bedrag", "bedrag_fout"):
        if kolom in uit.columns:
            uit[kolom] = uit[kolom].map(lambda x: f"{x:.2f}".replace(".", ","))
    return uit.to_csv(sep=";", index=False, lineterminator="\r\n")


def voorbeeld_samenvatting(voorbeeld: dict) -> dict:
    """De bedoelde uitkomst en de aantallen, als dict voor ``voorbeeld.json``."""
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
        "uitleg": (
            "Fictief voorbeeld van auditstat. massa.csv: alle posten van de "
            "massa. getrokken.csv: de getrokken en geevalueerde posten, "
            "inclusief alle posten van het hoogstratum. Bedragen in euro, "
            "';' als scheidingsteken en ',' als decimaalteken. Het stratum "
            "is af te lezen aan het voorvoegsel van de id."
        ),
        "seed": voorbeeld["seed"],
        "instellingen": voorbeeld["instellingen"],
        "aantal_posten_massa": int(len(voorbeeld["massa"])),
        "aantal_posten_getrokken": int(len(voorbeeld["getrokken"])),
        "totale_waarde_massa": float(voorbeeld["massa"]["bedrag"].sum()),
        "strata": voorbeeld["strata"].to_dict(orient="records"),
        "invoer_van_de_evaluatie": json.loads(
            voorbeeld["steekproeven"].to_json(orient="records")
        ),
        "uitkomst_auditstat": uitkomst,
    }


def maak_voorbeeld_zip(voorbeeld: dict, pdf: bytes | None = None) -> bytes:
    """Zip met massa.csv, getrokken.csv, voorbeeld.json en (optioneel) het rapport."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("massa.csv", _csv(voorbeeld["massa"]))
        z.writestr("getrokken.csv", _csv(voorbeeld["getrokken"]))
        z.writestr(
            "voorbeeld.json",
            json.dumps(voorbeeld_samenvatting(voorbeeld), indent=2, ensure_ascii=False),
        )
        if pdf is not None:
            z.writestr("rapport.pdf", pdf)
    return buf.getvalue()
