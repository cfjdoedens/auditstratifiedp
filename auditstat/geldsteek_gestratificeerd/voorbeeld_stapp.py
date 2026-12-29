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

Varianten (``variant``):

* ``"gelijk"`` (standaard): bedoeld om de uitkomst van deze app met die van
  een andere app te vergelijken, ongeacht hoe die de taints samenvat. Alle
  getrokken laagposten hebben dezelfde taint ``t = k_laag / n_laag`` (afgerond
  op drie decimalen, minimaal 0,001 als ``k_laag > 0``); de laagbedragen zijn
  dan veelvouden van 10 euro, zodat ``bedrag_fout = t * bedrag`` exact in hele
  centen past. Het hoogstratum is een enkele post met ``waarde_hoog`` en
  ``fout_hoog``. Dan geven de som van de taints, de gemiddelde taint maal ``n``
  en de geldgewogen fractie maal ``n`` dezelfde ``k``.
* ``"gelijke_posten"``: volgt de uitleg in ``uitleg_stapp_voorbeeld.qmd``. Alle
  posten van het laagstratum zijn even groot en tellen samen op tot
  ``waarde_laag`` (elke post is ``waarde_laag / N``, afgerond op een cent), alle
  posten hebben dezelfde taint ``k_laag / n_laag`` (niet afgerond; het
  foutbedrag per post is ``bedrag * k_laag / n_laag``). Het interval is de totale
  massa van het stratum (laag plus eventuele hoogpost) gedeeld door ``n_laag``;
  een hoogpost moet groter zijn dan dat interval, anders volgt een
  ``ValueError``. Het aantal posten in de massa moet groter zijn dan ``n_laag``.
  Het voorbeeld bevat dus de massa, zoals Stapp die krijgt. Wat Stapp daarna aan
  ``evalueer_geldsteek_gestratificeerd`` doorgeeft, is een andere ``waarde_laag``:
  de som van de niet-getrokken laagposten, ``(N - n) * bedrag``; de getrokken
  posten tellen als hoogstratum: ``waarde_hoog`` is hun som en ``fout_hoog`` de
  som van hun fouten (de fouten zijn dan gecorrigeerd). De uitkomst in
  ``steekproeven`` en ``voorbeeld.json`` gebruikt die waarde en wijkt dus af van
  de evaluatie van de oorspronkelijke invoertabel. Raakt het interval de hoogpost, dan is het gerealiseerde
  ``n_laag`` kleiner dan gevraagd (die trekking valt op de hoogpost).
* ``"gespreid"``: realistischer; enkele foute posten met scheef verdeelde
  taints en meerdere hoogposten (zie hierboven).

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


def standaard_aantallen(
    steekproeven: pd.DataFrame, variant: str = "gelijk"
) -> pd.DataFrame:
    """Voorstel voor het aantal posten in de massa per stratum.

    Laag: tien keer de steekproefomvang (minimaal 200). Hoog: 3 posten als er
    een hoogstratum is, anders 0 (bij variant ``"gelijk"``: 1 in plaats van 3,
    en dat ligt vast). De gebruiker kan dit overschrijven.
    """
    return pd.DataFrame({
        "naam": steekproeven["naam"].astype(str).to_numpy(),
        "aantal_massa_laag": [
            max(200, int(math.ceil(float(n))) * 10) for n in steekproeven["n_laag"]
        ],
        "aantal_massa_hoog": [
            (1 if variant in ("gelijk", "gelijke_posten") else 3) if float(w) > 0 else 0
                for w in steekproeven["waarde_hoog"].fillna(0)
        ],
    })


def _cent(x: float) -> int:
    return int(round(float(x) * 100))


def _beperk_tot_maximum(b: np.ndarray, maximum: int) -> np.ndarray:
    """Knip bedragen af op ``maximum`` en verdeel het teveel over de kleinere posten."""
    if maximum < 1 or int(b.sum()) > len(b) * maximum:
        raise ValueError(
            "Te weinig posten in de massa: niet alle posten kunnen kleiner "
            "blijven dan het steekproefinterval. Neem meer posten in de massa."
        )
    b = b.copy()
    for _ in range(100):
        over = b > maximum
        if not over.any():
            return b
        teveel = int((b[over] - maximum).sum())
        b[over] = maximum
        ruimte = maximum - b
        gewicht = np.where(ruimte > 0, b, 0).astype(float)
        deel = np.floor(gewicht / gewicht.sum() * teveel).astype(np.int64)
        deel = np.minimum(deel, ruimte)
        b += deel
        rest = teveel - int(deel.sum())
        for i in np.argsort(-(maximum - b)):
            if rest == 0:
                break
            plus = min(rest, int(maximum - b[i]))
            b[i] += plus
            rest -= plus
    raise ValueError("Het afknippen van de bedragen tot het interval lukte niet.")


def _verdeel_in_centen(
    totaal_cent: int,
    aantal: int,
    rng: np.random.Generator,
    sigma: float,
    maximum: int | None = None,
) -> np.ndarray:
    """Lognormale bedragen in hele centen (minimaal 1) met exact deze som.

    Met ``maximum`` is elk bedrag hoogstens dit aantal centen.
    """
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
    if maximum is not None:
        b = _beperk_tot_maximum(b, maximum)
    return b


def _bedragen_in_eenheden(
    totaal_cent: int,
    aantal: int,
    rng: np.random.Generator,
    sigma: float,
    eenheid: int,
    interval_cent: float | None = None,
) -> np.ndarray:
    """Als ``_verdeel_in_centen``, maar elk bedrag is een veelvoud van ``eenheid`` cent.

    Met ``interval_cent`` is elk bedrag strikt kleiner dan dit interval.
    """
    maximum = None
    if interval_cent is not None:
        maximum = int(math.ceil(interval_cent / eenheid)) - 1
    if eenheid == 1:
        return _verdeel_in_centen(totaal_cent, aantal, rng, sigma, maximum)
    eenheden = int(round(totaal_cent / eenheid))
    return _verdeel_in_centen(eenheden, aantal, rng, sigma, maximum) * eenheid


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


def _laag_stratum(rij, aantal_massa, rng, sigma, prefix, gelijk=False):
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
    taint = 0.0
    if gelijk and n > 0 and k > 0:
        taint = min(1.0, max(0.001, round(k / n, 3)))
    eenheid = 1000 if taint > 0 else 1
    totaal_cent = int(round(_cent(rij["waarde_laag"]) / eenheid)) * eenheid
    interval = totaal_cent / n if n > 0 else None
    bedragen = _bedragen_in_eenheden(
        totaal_cent, aantal_massa, rng, sigma, eenheid, interval
    )
    ids = [f"{prefix}-{i + 1:06d}" for i in range(aantal_massa)]
    if n == 0:
        return ids, bedragen, [], [], None, None, np.zeros(len(bedragen), dtype=np.int64)
    # Systematische geldsteekproef: leg het geld in de volgorde van de massa
    # achter elkaar, trek een punt in het eerste interval en daarna op
    # dezelfde plek in elk volgend interval. Elke post is kleiner dan het
    # interval en wordt dus hoogstens een keer geraakt.
    start = float(rng.uniform(0, interval))
    posities = start + interval * np.arange(n)
    eind = np.cumsum(bedragen)
    gekozen = np.searchsorted(eind, posities, side="right")
    gekozen = np.minimum(gekozen, aantal_massa - 1)
    if len(set(gekozen.tolist())) != n:
        raise ValueError(
            f"Stratum '{rij['naam']}': de systematische steekproef raakte "
            "een post meer dan een keer; neem meer posten in de massa."
        )
    fout = np.zeros(n, dtype=np.int64)
    if gelijk:
        fout_massa = np.zeros(len(bedragen), dtype=np.int64)
        if taint > 0:
            fout_massa = (bedragen // 1000) * int(round(taint * 1000))
            fout = fout_massa[gekozen]
        return ids, bedragen, gekozen, fout, interval, start, fout_massa
    if k > 0:
        m_min = int(math.ceil(k - 1e-9))
        extra = int(rng.integers(0, min(n - m_min, m_min) + 1))
        m = m_min + extra
        fout_posten = rng.choice(n, size=m, replace=False)
        taints = _verdeel_met_plafond(k, np.ones(m), rng)
        b = bedragen[gekozen[fout_posten]]
        fout[fout_posten] = np.clip(np.rint(taints * b).astype(np.int64), 1, b)
    return ids, bedragen, gekozen, fout, interval, start, None


def _laag_gelijke_posten(rij, aantal_massa, rng, prefix, waarde_hoog_cent):
    """Laagstratum met even grote posten (hele euro's) en dezelfde taint k/n."""
    n = float(rij["n_laag"])
    if n != int(n):
        raise ValueError(
            f"Stratum '{rij['naam']}': n_laag ({n}) is niet geheel; een "
            "voorbeeld met afzonderlijke posten heeft een geheel aantal nodig."
        )
    n = int(n)
    k = float(rij["k_laag"])
    if k > n:
        raise ValueError(f"Stratum '{rij['naam']}': k_laag is groter dan n_laag.")
    if aantal_massa <= n:
        raise ValueError(
            f"Stratum '{rij['naam']}': het aantal posten in de massa "
            f"({aantal_massa}) moet groter zijn dan n_laag ({n})."
        )
    # Alle N posten samen vormen de massa: elke post is waarde_laag / N.
    bedrag = int(round(float(rij["waarde_laag"]) * 100 / aantal_massa))
    if bedrag < 1:
        raise ValueError(
            f"Stratum '{rij['naam']}': bij {aantal_massa} posten is een post "
            "kleiner dan een cent; kies minder posten in de massa."
        )
    bedragen = np.full(aantal_massa, bedrag, dtype=np.int64)
    ids = [f"{prefix}-{i + 1:06d}" for i in range(aantal_massa)]
    taint = k / n if n > 0 else 0.0
    fout_massa = bedragen * taint
    if n == 0:
        return ids, bedragen, np.zeros(0, dtype=np.int64), np.zeros(0), None, None, fout_massa
    massa_laag = aantal_massa * bedrag
    interval = (massa_laag + waarde_hoog_cent) / n
    if waarde_hoog_cent > 0 and waarde_hoog_cent <= interval:
        raise ValueError(
            f"Stratum '{rij['naam']}': waarde_hoog ({waarde_hoog_cent / 100:.2f} "
            f"euro) is niet groter dan het steekproefinterval "
            f"({interval / 100:.2f} euro, de totale massa gedeeld door n_laag); "
            "die post zou door Stapp in het laagstratum worden getrokken. "
            "Verhoog waarde_hoog of verlaag waarde_laag/n_laag."
        )
    start = float(rng.uniform(0, interval))
    posities = start + interval * np.arange(n)
    gekozen = np.floor(posities[posities < massa_laag] / bedrag).astype(np.int64)
    return ids, bedragen, gekozen, fout_massa[gekozen], interval, start, fout_massa


def _hoog_stratum(rij, aantal_massa, rng, sigma, prefix, gelijk=False):
    waarde = _cent(rij["waarde_hoog"])
    fout_cent = _cent(rij["fout_hoog"])
    if gelijk:
        if fout_cent > waarde:
            raise ValueError(
                f"Stratum '{rij['naam']}': fout_hoog is groter dan waarde_hoog."
            )
        if waarde == 0:
            return [], np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        return (
            [f"{prefix}-H001"],
            np.array([waarde], dtype=np.int64),
            np.array([fout_cent], dtype=np.int64),
        )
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
    variant: str = "gelijk",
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
    variant : {"gelijk", "gespreid", "gelijke_posten"}
        Zie de moduledocstring. Bij ``"gelijk"`` bestaat het hoogstratum uit
        een enkele post, ongeacht ``aantal_massa_hoog``.

    Returns
    -------
    dict met ``massa`` (id, bedrag), ``getrokken`` (id, bedrag,
    bedrag_fout), ``steekproeven`` (de gerealiseerde invoertabel),
    ``strata`` (aantallen per stratum), ``resultaat`` (uitkomst van
    ``evalueer_geldsteek_gestratificeerd``), ``instellingen`` en ``seed``.
    """
    if variant not in ("gelijk", "gespreid", "gelijke_posten"):
        raise ValueError(
            "variant moet 'gelijk', 'gespreid' of 'gelijke_posten' zijn."
        )
    gelijk = variant in ("gelijk", "gelijke_posten")
    gelijke_posten = variant == "gelijke_posten"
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
        aantallen = standaard_aantallen(invoer, variant)
    aantallen = aantallen.set_index(aantallen["naam"].astype(str))

    rng = np.random.default_rng(seed)
    massa_ids: list[str] = []
    massa_bedragen: list[np.ndarray] = []
    getr_ids: list[str] = []
    getr_bedragen: list[np.ndarray] = []
    getr_fout: list[np.ndarray] = []
    massa_fout: list[np.ndarray] = []
    gerealiseerd = invoer.copy()
    strata_rijen = []

    for i, rij in invoer.iterrows():
        naam = str(rij["naam"])
        if naam not in aantallen.index:
            raise ValueError(f"Geen aantallen opgegeven voor stratum '{naam}'.")
        n_massa_laag = int(aantallen.loc[naam, "aantal_massa_laag"])
        n_massa_hoog = int(aantallen.loc[naam, "aantal_massa_hoog"])
        if gelijk:
            n_massa_hoog = 1 if float(rij["waarde_hoog"]) > 0 else 0
        prefix = voorvoegsels[i]

        if gelijke_posten:
            ids_l, b_l, gekozen, fout_l, interval, start, fout_m = (
                _laag_gelijke_posten(
                    rij, n_massa_laag, rng, prefix, _cent(rij["waarde_hoog"])
                )
            )
        else:
            ids_l, b_l, gekozen, fout_l, interval, start, fout_m = _laag_stratum(
                rij, n_massa_laag, rng, sigma, prefix, gelijk
            )
        ids_h, b_h, fout_h = _hoog_stratum(
            rij, n_massa_hoog, rng, sigma, prefix, gelijk
        )

        if gelijk and not gelijke_posten and interval is not None and len(b_h) and b_h.min() <= interval:
            raise ValueError(
                f"Stratum '{naam}': waarde_hoog ({b_h.sum() / 100:.2f} euro) "
                f"is niet groter dan het steekproefinterval "
                f"({interval / 100:.2f} euro); die post zou in het "
                "laagstratum worden getrokken. Verhoog waarde_hoog of "
                "verlaag waarde_laag/n_laag."
            )

        massa_ids += ids_l + ids_h
        massa_bedragen += [b_l, b_h]
        if gelijk:
            massa_fout += [fout_m, fout_h]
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

        if gelijke_posten:
            # Zoals Stapp: de som van de niet-getrokken laagposten.
            gerealiseerd.loc[i, "waarde_laag"] = (
                b_l.sum() - b_l[gekozen].sum()
            ) / 100
        else:
            gerealiseerd.loc[i, "waarde_laag"] = b_l.sum() / 100
        gerealiseerd.loc[i, "n_laag"] = len(gekozen)
        gerealiseerd.loc[i, "k_laag"] = k_real
        gerealiseerd.loc[i, "waarde_hoog"] = b_h.sum() / 100
        gerealiseerd.loc[i, "fout_hoog"] = fout_h.sum() / 100
        if gelijke_posten and len(gekozen):
            # Zoals Stapp: de getrokken posten gaan uit het laagstratum en
            # tellen als hoogstratum, met als fout de som van hun fouten.
            gerealiseerd.loc[i, "waarde_hoog"] += b_l[gekozen].sum() / 100
            gerealiseerd.loc[i, "fout_hoog"] += float(np.sum(fout_l)) / 100
        strata_rijen.append({
            "naam": naam,
            "id_voorvoegsel": prefix,
            "aantal_massa_laag": n_massa_laag,
            "aantal_massa_hoog": n_massa_hoog,
            "aantal_getrokken_laag": int(len(gekozen)),
            "aantal_beoordeeld_hoog": n_massa_hoog,
            "aantal_foute_posten_laag": m_fout,
            "aantal_foute_posten_hoog": int((fout_h > 0).sum()),
            "interval_laag": None if interval is None else interval / 100,
            "startpunt_laag": None if start is None else start / 100,
            "k_laag_gevraagd": float(rij["k_laag"]),
            "k_laag_gerealiseerd": k_real,
        })

    ids = np.array(massa_ids)
    bedragen = np.concatenate(massa_bedragen)
    # De volgorde van de massa is de volgorde waarin het geld is neergelegd.
    massa = pd.DataFrame({"id": ids, "bedrag": bedragen / 100})
    if gelijk:
        # Elke post heeft een foutbedrag (dezelfde taint voor alle laagposten);
        # Stapp trekt zelf en vindt de fout van elke getrokken post hier.
        massa["bedrag_fout"] = np.concatenate(massa_fout) / 100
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
        "variant": variant,
    }


def _csv(df: pd.DataFrame, precies: bool = False) -> str:
    """CSV met ';' en een komma als decimaalteken.

    Standaard twee decimalen; met ``precies`` krijgt ``bedrag_fout`` alle
    beduidende cijfers (niet afgerond op centen).
    """
    uit = df.copy()
    for kolom in ("bedrag", "bedrag_fout"):
        if kolom in uit.columns:
            if precies and kolom == "bedrag_fout":
                uit[kolom] = uit[kolom].map(
                    lambda x: format(float(x), ".15g").replace(".", ",")
                )
            else:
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
        "uitleg": _uitleg_tekst(voorbeeld["variant"]),
        "seed": voorbeeld["seed"],
        "variant": voorbeeld["variant"],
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


def _per_stratum(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Splits een tabel met kolom ``id`` per stratum (het voorvoegsel voor het eerste '-')."""
    voorvoegsel = df["id"].str.split("-", n=1).str[0]
    return {
        v: df[voorvoegsel == v] for v in dict.fromkeys(voorvoegsel.tolist())
    }


def _uitleg_tekst(variant: str) -> str:
    """Tekst voor `voorbeeld.json`, afgestemd op de gekozen variant."""
    basis = (
        "Fictief voorbeeld van auditstat. Bedragen in euro, ';' als "
        "scheidingsteken en ',' als decimaalteken. Het stratum is af te lezen "
        "aan het voorvoegsel van de id."
    )
    if variant == "gelijke_posten":
        return (
            basis
            + " massa_<stratum>.csv: alle N posten van de massa van dat "
            "stratum, elk met hetzelfde bedrag (waarde_laag / N) en met een "
            "foutbedrag per post (bedrag_fout); alle posten hebben dezelfde "
            "taint. Er zijn geen getrokken-bestanden en geen hoogstratum: "
            "Stapp trekt zelf systematisch n posten. De evaluatie in dit "
            "bestand gebruikt als waarde_laag de som van de niet-getrokken "
            "posten ((N - n) x postwaarde), n_laag = n en k_laag = n x taint, "
            "en als waarde_hoog en fout_hoog de som van de bedragen en van "
            "de fouten van de getrokken posten (dus de fouten zijn "
            "gecorrigeerd); dat wijkt daarom iets af van de oorspronkelijke "
            "invoertabel."
        )
    if variant == "gelijk":
        return (
            basis
            + " massa_<stratum>.csv: alle posten van de massa van dat "
            "stratum, met een foutbedrag per post; Stapp trekt zelf, dus er "
            "zijn geen getrokken-bestanden. Alle getrokken laagposten hebben "
            "dezelfde taint en elk hoogstratum is een enkele post."
        )
    return (
        basis
        + " massa_<stratum>.csv: alle posten van de massa van dat stratum. "
        "getrokken_<stratum>.csv: de getrokken en geevalueerde posten, "
        "inclusief alle posten van het hoogstratum. Enkele foute posten met "
        "verschillende taints en meerdere hoogposten."
    )


def maak_voorbeeld_zip(voorbeeld: dict, pdf: bytes | None = None) -> bytes:
    """Zip met per stratum een massa- en getrokken-bestand, voorbeeld.json en (optioneel) het rapport.

    Bestandsnamen: ``massa_<stratum>.csv`` en ``getrokken_<stratum>.csv``
    (alleen als de massa geen ``bedrag_fout`` bevat), zodat Stapp de
    strata afzonderlijk kan inlezen.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        precies = voorbeeld.get("variant") == "gelijke_posten"
        for naam, deel in _per_stratum(voorbeeld["massa"]).items():
            z.writestr(f"massa_{naam}.csv", _csv(deel, precies))
        if "bedrag_fout" not in voorbeeld["massa"].columns:
            for naam, deel in _per_stratum(voorbeeld["getrokken"]).items():
                z.writestr(f"getrokken_{naam}.csv", _csv(deel, precies))
        z.writestr(
            "voorbeeld.json",
            json.dumps(voorbeeld_samenvatting(voorbeeld), indent=2, ensure_ascii=False),
        )
        if pdf is not None:
            z.writestr("rapport.pdf", pdf)
    return buf.getvalue()


def maak_invoertabel_uit_parameters(
    aantal_strata: int,
    waarde_totaal: float,
    n_per_stratum: int,
    foutfractie: float,
    aandeel_hoog: float = 0.0,
    fout_hoog_aandeel: float = 0.0,
    materialiteit: float = 0.01,
    ihr: str = "H",
    ibr: str = "H",
    car: str = "H",
) -> pd.DataFrame:
    """Maak een invoertabel voor ``evalueer_geldsteek_gestratificeerd`` uit parameters.

    De totale waarde wordt over de strata verdeeld met gewichten 1/i (het
    eerste stratum is het grootst). Per stratum is ``n_laag`` gelijk aan
    ``n_per_stratum`` en ``k_laag = n_laag * foutfractie``. Een
    ``aandeel_hoog`` van de waarde van elk stratum is hoogstratum, waarvan
    ``fout_hoog_aandeel`` fout is; dat aandeel wordt zo nodig verhoogd tot
    tweemaal ``waarde / (n + 1)``, zodat de hoogpost groter is dan het
    steekproefinterval. Waarden worden op hele euro's afgerond
    (de laatste cent-afronding gebeurt bij het genereren van het voorbeeld).
    """
    if not 1 <= int(aantal_strata) <= 10 or int(aantal_strata) != aantal_strata:
        raise ValueError("Het aantal strata moet een geheel getal van 1 tot 10 zijn.")
    if waarde_totaal <= 0:
        raise ValueError("De totale waarde moet positief zijn.")
    if int(n_per_stratum) != n_per_stratum or n_per_stratum < 1:
        raise ValueError("n per stratum moet een geheel getal van minstens 1 zijn.")
    if not 0 <= foutfractie <= 1:
        raise ValueError("De foutfractie moet tussen 0 en 1 liggen.")
    if not 0 <= aandeel_hoog < 1:
        raise ValueError("Het aandeel hoogstratum moet in [0, 1) liggen.")
    if not 0 <= fout_hoog_aandeel <= 1:
        raise ValueError("Het foutaandeel in het hoogstratum moet in [0, 1] liggen.")
    if not 0 < materialiteit < 1:
        raise ValueError("De materialiteit moet een fractie in (0, 1) zijn.")
    for naam, x in (("ihr", ihr), ("ibr", ibr), ("car", car)):
        if x not in ("H", "M", "L"):
            raise ValueError(f"{naam} moet H, M of L zijn.")
    gewichten = np.array([1 / (i + 1) for i in range(int(aantal_strata))])
    waarden = np.round(waarde_totaal * gewichten / gewichten.sum())
    waarde_hoog = np.round(waarden * aandeel_hoog)
    # De hoogpost moet groter zijn dan het steekproefinterval van het
    # laagstratum, (waarden - hoog) / n; anders valt hij daarin.
    if aandeel_hoog > 0:
        minimum = np.round(2 * waarden / (n_per_stratum + 1))
        waarde_hoog = np.maximum(waarde_hoog, minimum)
        if (waarde_hoog >= waarden).any():
            raise ValueError(
                "n per stratum is te klein voor een hoogstratum dat groter is "
                "dan het steekproefinterval."
            )
    waarde_laag = waarden - waarde_hoog
    fout_hoog = np.round(waarde_hoog * fout_hoog_aandeel)
    pop = waarde_laag + waarde_hoog
    if (fout_hoog >= materialiteit * pop).any():
        raise ValueError(
            "De fout in het hoogstratum is minstens zo groot als de materialiteit; "
            "verlaag het foutaandeel van het hoogstratum of verhoog de materialiteit."
        )
    return pd.DataFrame(
        {
            "naam": [chr(ord("A") + i) for i in range(int(aantal_strata))],
            "waarde_laag": waarde_laag,
            "n_laag": int(n_per_stratum),
            "k_laag": round(float(n_per_stratum) * foutfractie, 2),
            "ihr": ihr,
            "ibr": ibr,
            "car": car,
            "materialiteit": materialiteit,
            "waarde_hoog": waarde_hoog,
            "fout_hoog": fout_hoog,
        }
    )


PARAMETERKOLOMMEN = [
    "aantal_strata",
    "waarde_totaal",
    "n_per_stratum",
    "foutfractie",
    "aandeel_hoog",
    "fout_hoog_aandeel",
    "materialiteit",
    "ihr",
    "ibr",
    "car",
]
MAX_VOORBEELDEN = 25


def maak_parametertabel_willekeurig(
    aantal: int, bereiken: dict, seed: int = 1
) -> pd.DataFrame:
    """Parametersets voor een reeks voorbeelden, willekeurig binnen bereiken.

    ``bereiken`` heeft per parameter een ``(min, max)``; ontbrekende
    parameters krijgen een standaardbereik. ``aantal_strata`` en
    ``n_per_stratum`` zijn geheel. ``ihr``, ``ibr`` en ``car`` zijn H.
    """
    if not 1 <= int(aantal) <= MAX_VOORBEELDEN:
        raise ValueError(f"Het aantal voorbeelden moet 1 tot {MAX_VOORBEELDEN} zijn.")
    standaard = {
        "aantal_strata": (1, 4),
        "waarde_totaal": (1_000_000, 50_000_000),
        "n_per_stratum": (40, 200),
        "foutfractie": (0.0, 0.03),
        "aandeel_hoog": (0.0, 0.15),
        "fout_hoog_aandeel": (0.0, 0.05),
        "materialiteit": (0.01, 0.01),
    }
    b = {**standaard, **bereiken}
    for naam, (lo, hi) in b.items():
        if lo > hi:
            raise ValueError(f"Bereik van {naam}: minimum is groter dan maximum.")
    rng = np.random.default_rng(seed)

    def trek(naam):
        lo, hi = b[naam]
        return rng.uniform(lo, hi, int(aantal))

    return pd.DataFrame(
        {
            "aantal_strata": np.rint(trek("aantal_strata")).astype(int),
            "waarde_totaal": np.round(trek("waarde_totaal"), -3),
            "n_per_stratum": np.rint(trek("n_per_stratum")).astype(int),
            "foutfractie": np.round(trek("foutfractie"), 4),
            "aandeel_hoog": np.round(trek("aandeel_hoog"), 3),
            "fout_hoog_aandeel": np.round(trek("fout_hoog_aandeel"), 3),
            "materialiteit": np.round(trek("materialiteit"), 4),
            "ihr": "H",
            "ibr": "H",
            "car": "H",
        }
    )


def genereer_voorbeeldreeks(
    parametersets: pd.DataFrame,
    instellingen: dict | None = None,
    seed: int = 1,
    maak_pdf=None,
    voortgang=None,
    variant: str = "gelijk",
) -> bytes:
    """Maak per rij van ``parametersets`` een voorbeeld en lever een zip.

    De zip bevat een map per voorbeeld (``voorbeeld_01`` enz., met dezelfde
    inhoud als een los voorbeeld) en ``overzicht.csv`` met de parameters,
    aantallen en uitkomst per voorbeeld. Voorbeeld ``i`` gebruikt seed
    ``seed + i``. ``maak_pdf(resultaat, instellingen)`` levert de PDF-bytes
    (optioneel). Bij een fout in een rij: ``ValueError`` met het rijnummer.
    """
    if parametersets.empty:
        raise ValueError("Er zijn geen parametersets.")
    if len(parametersets) > MAX_VOORBEELDEN:
        raise ValueError(f"Maximaal {MAX_VOORBEELDEN} voorbeelden per reeks.")
    ontbrekend = [k for k in PARAMETERKOLOMMEN if k not in parametersets.columns]
    if ontbrekend:
        raise ValueError(f"Ontbrekende kolommen: {', '.join(ontbrekend)}.")
    buf = io.BytesIO()
    overzicht = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (_, rij) in enumerate(parametersets.iterrows(), start=1):
            try:
                invoer = maak_invoertabel_uit_parameters(
                    int(rij["aantal_strata"]),
                    float(rij["waarde_totaal"]),
                    int(rij["n_per_stratum"]),
                    float(rij["foutfractie"]),
                    float(rij["aandeel_hoog"]),
                    float(rij["fout_hoog_aandeel"]),
                    float(rij["materialiteit"]),
                    str(rij["ihr"]),
                    str(rij["ibr"]),
                    str(rij["car"]),
                )
                v = genereer_voorbeeld_stapp(
                    invoer, instellingen=instellingen, seed=seed + i, variant=variant
                )
                pdf = maak_pdf(v["resultaat"], v["instellingen"]) if maak_pdf else None
            except ValueError as e:
                raise ValueError(f"Voorbeeld {i}: {e}") from e
            een = maak_voorbeeld_zip(v, pdf)
            with zipfile.ZipFile(io.BytesIO(een)) as zi:
                for naam in zi.namelist():
                    z.writestr(f"voorbeeld_{i:02d}/{naam}", zi.read(naam))
            res = v["resultaat"]
            overzicht.append(
                {
                    "voorbeeld": f"voorbeeld_{i:02d}",
                    "seed": seed + i,
                    "variant": variant,
                    **{k: rij[k] for k in PARAMETERKOLOMMEN},
                    "posten_massa": len(v["massa"]),
                    "posten_getrokken": len(v["getrokken"]),
                    "max_fout_euro": float(res["max_fout_convolutie_geld"]),
                    "max_fout_fractie": float(res["max_fout_convolutie"]),
                }
            )
            if voortgang is not None:
                voortgang(i / len(parametersets))
        tab = pd.DataFrame(overzicht)
        for kolom in tab.select_dtypes(include="number").columns:
            if kolom in ("seed", "aantal_strata", "n_per_stratum", "posten_massa", "posten_getrokken"):
                continue
            tab[kolom] = tab[kolom].map(lambda x: f"{x:.6f}".rstrip("0").rstrip(".").replace(".", ","))
        z.writestr("overzicht.csv", tab.to_csv(sep=";", index=False, lineterminator="\r\n"))
    return buf.getvalue()
