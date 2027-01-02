"""Evaluatiefuncties van auditstat.

Hoofdfunctie is ``evalueer_geldsteek_gestratificeerd()``.
"""

__all__ = ["evalueer_geldsteek_gestratificeerd"]

import math

import numpy as np
import pandas as pd
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import fftconvolve
from scipy.stats import beta, gamma, gaussian_kde

from .utils import foutloze_posten_equivalent


def evalueer_geldsteek_gestratificeerd(
    steekproeven: pd.DataFrame,
    model: str = "binomiaal",
    zekerheid: float = 0.95,
    methode: str = "FFT samen",
    granulariteit: int = None,
    start: int = 1,
    vergelijk: bool = True,
) -> dict:
    """Evalueer samen de resultaten van 1 of meer steekproeven op uitgaand geld.

    Het samennemen van de resultaten gebeurt door convolutie van
    de foutkanskrommes van de afzonderlijke steekproeven tot 1 foutkanskromme.

    Parameters
    ----------
    steekproeven : pd.DataFrame
        Invoertabel met één rij per stratum.
        Verplichte kolommen: ``naam``, ``waarde_laag``, ``n_laag``, ``k_laag``.
        Optionele kolommen (standaardwaarden worden ingevuld als ze ontbreken):

        - ``ihr`` (str, standaard ``'H'``)
        - ``ibr`` (str, standaard ``'H'``)
        - ``car`` (str, standaard ``'H'``)
        - ``waarde_hoog`` (float, standaard ``0.0``)
        - ``fout_hoog`` (float, standaard ``0.0``)
        - ``materialiteit`` (float, standaard ``0.01``)

    model : {"binomiaal", "poisson"}
        Kansmodel voor de convolutieberekening.
        binomiaal bij verstek.

    zekerheid : float
        Gewenste statistische zekerheid.
        Tussen 0 en 1.
        0.95 bij verstek.

    methode : {"FFT paarsgewijs", "FFT samen", "direct", "Monte Carlo"}
        De methode voor de benadering van de convolutie.
        "FFT paarsgewijs" voor een paarsgewijze FFT-benadering.
        "FFT samen" voor een FFT-benadering in 1 keer over alle strata.
        "direct" voor een paarsgewijze, "naieve" berekening.
        "Monte Carlo" voor een Monte Carlo-simulatie.
        "FFT samen" bij verstek.

    granulariteit : int
        Aantal stappen in de FFT-benadering,
        of aantal kanstrekking voor de Monte Carlo benadering.
        100.000 bij verstek voor FFT.
        10.000.000 bij verstek voor Monte Carlo.

    start : int
        Startwaarde voor de toevalsgenerator.
        Wordt gebruikt bij de Monte-Carlo-methode.
        1 bij verstek.

    vergelijk : bool
        Als True, evalueer dan ter vergelijking:

        - **als1** waarbij je alle getrokken posten bij elkaar
          telt van alle strata, en alle gevonden fouten van alle strata
        - **los** waarbij je ieder stratum apart evalueert,
          en de resultaten gewogen optelt.

        True bij verstek.

    Returns
    -------
    dict
        Dictionary met onder andere de sleutels `kanskromme`,
        `max_fout_convolutie`, `populatie_totaal` en `steekproeven`.

    Raises
    ------
    TypeError
        Als `steekproeven` geen pandas DataFrame is.
        Als `zekerheid`, `granulariteit` of `start` niet van het vereiste type is,
        of als `vergelijk` geen boolean is.
    ValueError
        Als `steekproeven`
        - leeg is,
        - vereiste kolommen mist,
        - dubbele stratumnamen bevat,
        - NaN-waarden heeft,
        - ongeldige kolominhoud heeft:
          . negatieve waarden,
          . `k_laag` > `n_laag`,
          . `fout_hoog` > `waarde_hoog`,
          . `materialiteit` buiten (0, 1),
          . `ihr`/`ibr`/`car` niet in {'H', 'M', 'L'},
          . `fout_hoog` >= `materialiteit` × `waarde_populatie`,
          . bij `model == 'poisson'` een laagstratum met `waarde_laag > 0`
            en `n_laag + extra_foutloze_posten == 0`.
        Als `model` niet `'binomiaal'` of `'poisson'` is.
        Als `zekerheid` buiten [0, 1] ligt.
        Als `methode` geen geldige methode is.
        Als `granulariteit` kleiner is dan 1, of te laag voor het kleinste laagstratum
        (alleen FFT-methoden).
    """
    # Vul ontbrekende optionele kolommen aan vóór de validatie.
    if isinstance(steekproeven, pd.DataFrame):
        steekproeven = steekproeven.copy()
        optionele_standaarden = {
            "ihr": "H",
            "ibr": "H",
            "car": "H",
            "waarde_hoog": 0.0,
            "fout_hoog": 0.0,
            "materialiteit": 0.01,
        }
        for kolom, standaard in optionele_standaarden.items():
            if kolom not in steekproeven.columns:
                steekproeven[kolom] = standaard

    # Schakel invoercontroles alleen uit wanneer alle controles elders worden gedaan.
    invoer_controle = True

    # Controleer de waarden van de parameters van de functie.
    if invoer_controle:
        # Valideer het type en de lengte van steekproeven.
        if not isinstance(steekproeven, pd.DataFrame):
            raise TypeError("steekproeven moet een pandas DataFrame zijn.")
        if len(steekproeven) == 0:
            raise ValueError("steekproeven is leeg: moet tenminste 1 stratum bevatten.")

        # Controleer de aanwezigheid van de vereiste kolommen.
        vereiste_kolommen = {
            "naam",
            "waarde_laag",
            "n_laag",
            "k_laag",
        }
        ontbrekend = vereiste_kolommen - set(steekproeven.columns)
        if ontbrekend:
            raise ValueError(f"Ontbrekende kolommen: {', '.join(sorted(ontbrekend))}")

        # Controleer op dubbele stratumnamen.
        if steekproeven["naam"].duplicated().any():
            dubbele = steekproeven[steekproeven["naam"].duplicated()]["naam"].unique()
            raise ValueError(
                "Evaluatiefout: De volgende stratumnamen komen vaker dan één keer "
                f"voor: {', '.join(dubbele)}"
            )

        # Controleer op ontbrekende waarden in alle relevante kolommen.
        alle_te_valideren_kolommen = vereiste_kolommen | {
            "ihr",
            "ibr",
            "car",
            "waarde_hoog",
            "fout_hoog",
            "materialiteit",
        }
        kolommen_met_nan = [
            k
            for k in sorted(alle_te_valideren_kolommen)
            if steekproeven[k].isna().any()
        ]
        if kolommen_met_nan:
            raise ValueError(
                "De volgende kolommen bevatten lege waarden (NaN): "
                f"{', '.join(kolommen_met_nan)}"
            )

        # Controleer kolom naam op lege strings.
        if (steekproeven["naam"].str.strip() == "").any():
            raise ValueError("Kolom 'naam' mag geen lege strings bevatten.")

        # Controleer de numerieke kolommen op een geldig numeriek type.
        numerieke_kolommen = [
            "waarde_laag",
            "n_laag",
            "k_laag",
            "waarde_hoog",
            "fout_hoog",
            "materialiteit",
        ]
        niet_numeriek = [
            k
            for k in numerieke_kolommen
            if not pd.api.types.is_numeric_dtype(steekproeven[k])
        ]
        if niet_numeriek:
            raise ValueError(
                "De volgende kolommen moeten numerieke waarden bevatten: "
                f"{', '.join(niet_numeriek)}"
            )

        # Controleer dat waarde_laag niet negatief is.
        if (steekproeven["waarde_laag"] < 0).any():
            raise ValueError("Kolom 'waarde_laag' mag geen negatieve waarden bevatten.")

        # Controleer dat n_laag niet negatief is (niet-gehele effectieve n is toegestaan).
        if (steekproeven["n_laag"] < 0).any():
            raise ValueError("Kolom 'n_laag' mag geen negatieve waarden bevatten.")

        # Controleer dat k_laag tussen 0 en n_laag ligt.
        if (steekproeven["k_laag"] < 0).any():
            raise ValueError("Kolom 'k_laag' mag geen negatieve waarden bevatten.")
        if (steekproeven["k_laag"] > steekproeven["n_laag"]).any():
            raise ValueError(
                "Kolom 'k_laag' mag de bijbehorende 'n_laag' niet overschrijden."
            )

        # Controleer dat waarde_hoog niet negatief is.
        if (steekproeven["waarde_hoog"] < 0).any():
            raise ValueError("Kolom 'waarde_hoog' mag geen negatieve waarden bevatten.")

        # Controleer dat fout_hoog tussen 0 en waarde_hoog ligt.
        if (steekproeven["fout_hoog"] < 0).any():
            raise ValueError("Kolom 'fout_hoog' mag geen negatieve waarden bevatten.")
        if (steekproeven["fout_hoog"] > steekproeven["waarde_hoog"]).any():
            raise ValueError(
                "Kolom 'fout_hoog' mag de bijbehorende 'waarde_hoog' niet overschrijden."
            )

        # Controleer dat materialiteit in het open interval (0, 1) ligt.
        if (steekproeven["materialiteit"] <= 0).any() or (
            steekproeven["materialiteit"] >= 1
        ).any():
            raise ValueError(
                "Kolom 'materialiteit' moet waarden bevatten in het open interval (0, 1)."
            )

        # Controleer dat ihr, ibr en car uitsluitend H, M of L bevatten.
        geldige_risicos = {"H", "M", "L"}
        for kolom in ["ihr", "ibr", "car"]:
            ongeldig = ~steekproeven[kolom].isin(geldige_risicos)
            if ongeldig.any():
                ongeldige_waarden = steekproeven.loc[ongeldig, kolom].unique().tolist()
                raise ValueError(
                    f"Kolom '{kolom}' bevat ongeldige waarden: {ongeldige_waarden}. "
                    "Toegestaan zijn uitsluitend 'H', 'M' en 'L'."
                )

        # Controleer dat er na aftrek van fout_hoog positieve materialiteit overblijft.
        waarde_populatie_check = (
            steekproeven["waarde_laag"] + steekproeven["waarde_hoog"]
        )
        afgekeurde_strata_check = steekproeven.loc[
            steekproeven["materialiteit"] * waarde_populatie_check
            <= steekproeven["fout_hoog"],
            "naam",
        ].tolist()
        if afgekeurde_strata_check:
            raise ValueError(
                "De reeds gevonden fout in het hoogstratum overschrijdt (of evenaart) "
                "de toegestane totale materialiteit. Er is geen foutmarge meer over "
                "voor het laagstratum. Fout bij: "
                f"{', '.join(afgekeurde_strata_check)}."
            )

        # Valideer het kansmodel.
        if model not in ["binomiaal", "poisson"]:
            raise ValueError("Model moet 'binomiaal' of 'poisson' zijn.")

        # Valideer de statistische zekerheid.
        if isinstance(zekerheid, bool) or not isinstance(zekerheid, (int, float)):
            raise TypeError(
                "zekerheid mag geen boolean zijn, maar moet een getal van 0 tot 1 zijn."
            )
        if not (0 <= zekerheid <= 1):
            raise ValueError("zekerheid moet op het segment [0, 1] liggen.")

        # Valideer de convolutiemethode.
        if methode not in ["FFT paarsgewijs", "FFT samen", "direct", "Monte Carlo"]:
            raise ValueError(f"Ongeldige methode: {methode!r}")

        # Bepaal de verstekwaarde voor granulariteit op basis van de methode.
        if granulariteit is None:
            granulariteit = int(1e7) if methode == "Monte Carlo" else int(1e5)

        # Valideer de granulariteit.
        if isinstance(granulariteit, bool) or not isinstance(granulariteit, int):
            raise TypeError("granulariteit moet een geheel getal zijn (geen boolean).")
        if granulariteit < 1:
            raise ValueError("granulariteit moet een geheel getal >= 1 zijn.")

        # Controleer dat de granulariteit niet extreem laag is t.o.v. het kleinste stratum.
        if methode != "Monte Carlo":
            laag_strata = steekproeven[steekproeven["waarde_laag"] > 0]
            if not laag_strata.empty:
                min_waarde_laag = laag_strata["waarde_laag"].min()
                totaal_waarde_laag = laag_strata["waarde_laag"].sum()
                dx = totaal_waarde_laag / granulariteit
                if dx >= min_waarde_laag:
                    min_benodigde_gran = math.ceil(
                        (totaal_waarde_laag / min_waarde_laag) * 10
                    )
                    raise ValueError(
                        f"De granulariteit ({granulariteit}) is te laag ten opzichte "
                        f"van het kleinste stratum (waarde: {min_waarde_laag}). De "
                        "berekening zou hierdoor crashen. Verhoog de granulariteit "
                        f"naar minimaal {min_benodigde_gran}."
                    )

        # Valideer de startwaarde voor de toevalsgenerator.
        if isinstance(start, bool) or not isinstance(start, (int, float)):
            raise TypeError("start moet een int of een float zijn (geen boolean).")

        # Valideer de vergelijkingsvlag.
        if not isinstance(vergelijk, bool):
            raise TypeError("vergelijk moet een boolean zijn.")

    # Bepaal de totale geldswaarde, inclusief het 100%-getoetste deel.
    totaalgeld_laag = steekproeven["waarde_laag"].sum()
    totaalgeld_fout_hoog = steekproeven["fout_hoog"].sum()
    totaalgeld_goed_hoog = (
        steekproeven["waarde_hoog"] - steekproeven["fout_hoog"]
    ).sum()
    totaalgeld_algeheel = totaalgeld_laag + totaalgeld_fout_hoog + totaalgeld_goed_hoog

    # Creëer het uitvoer-DataFrame en vul de afgeleide kolommen in.
    t_uit = steekproeven.copy()
    t_uit["goed_hoog"] = t_uit["waarde_hoog"] - t_uit["fout_hoog"]
    t_uit["waarde_populatie"] = t_uit["waarde_laag"] + t_uit["waarde_hoog"]

    # Trek de bekende fout in het hoogstratum af van het totale materialiteitsbudget.
    t_uit["materialiteit_in_geld"] = (
        t_uit["materialiteit"] * t_uit["waarde_populatie"]
    ) - t_uit["fout_hoog"]

    # Initialiseer de kolommen voor het laagstratum.
    t_uit["materialiteit_laag"] = None
    t_uit["extra_foutloze_posten"] = 0

    # Bereken materialiteit_laag en extra_foutloze_posten alleen waar waarde_laag > 0.
    masker = t_uit["waarde_laag"] > 0
    if masker.any():
        t_uit.loc[masker, "materialiteit_laag"] = (
            t_uit.loc[masker, "materialiteit_in_geld"]
            / t_uit.loc[masker, "waarde_laag"]
        )

        # Controleer dat materialiteit_laag strikt kleiner is dan 1.
        foute_strata = t_uit.loc[
            masker & (t_uit["materialiteit_laag"] >= 1), "naam"
        ].tolist()
        if foute_strata:
            raise ValueError(
                "Materialiteit voor het laagstratum mag niet >= 1 zijn. "
                f"Fout bij: {', '.join(foute_strata)}."
            )

        # Bereken het foutlozepostenequivalent voor elk laagstratum.
        t_uit.loc[masker, "extra_foutloze_posten"] = t_uit.loc[masker].apply(
            lambda row: foutloze_posten_equivalent(
                row["ihr"],
                row["ibr"],
                row["car"],
                row["materialiteit_laag"],
            ),
            axis=1,
        )

        # Controleer dat elk laagstratum bij het Poisson-model een positieve n_calc heeft.
        if model == "poisson":
            n_totaal_laag = (
                t_uit.loc[masker, "n_laag"] + t_uit.loc[masker, "extra_foutloze_posten"]
            )
            nul_strata = t_uit.loc[masker].loc[n_totaal_laag <= 0, "naam"].tolist()
            if nul_strata:
                raise ValueError(
                    "Bij het Poisson-model moet voor elk laagstratum het totale aantal "
                    "waarnemingen (n_laag + extra_foutloze_posten) groter zijn dan 0. "
                    f"Fout bij: {', '.join(nul_strata)}."
                )

    # Voer de gevraagde convolutiemethode uit.
    if methode == "FFT paarsgewijs":
        conv = convolutie_fft(
            t_uit,
            model,
            zekerheid,
            granulariteit,
            totaalgeld_laag,
            totaalgeld_fout_hoog,
            totaalgeld_algeheel,
        )
    elif methode == "FFT samen":
        conv = convolutie_fft_gelijktijdig(
            t_uit,
            model,
            zekerheid,
            granulariteit,
            totaalgeld_laag,
            totaalgeld_fout_hoog,
            totaalgeld_algeheel,
        )
    elif methode == "direct":
        conv = convolutie_direct(
            t_uit,
            model,
            zekerheid,
            granulariteit,
            totaalgeld_laag,
            totaalgeld_fout_hoog,
            totaalgeld_algeheel,
        )
    else:
        conv = convolutie_montecarlo(
            t_uit,
            model,
            zekerheid,
            granulariteit,
            start,
            totaalgeld_laag,
            totaalgeld_fout_hoog,
            totaalgeld_algeheel,
        )

    # Bereken desgewenst de vergelijkingsmethoden los en als1.
    vergelijk_met = {}
    if vergelijk:
        verg = vergelijk_los_en_als1(
            t_uit,
            model,
            zekerheid,
            totaalgeld_laag,
            totaalgeld_fout_hoog,
            totaalgeld_algeheel,
        )
        t_uit = verg["t_uit"]
        vergelijk_met = {
            "mw_fout_los": verg["mw_fout_los"],
            "mw_fout_los_geld": verg["mw_fout_los"] * totaalgeld_algeheel,
            "min_fout_los": verg["min_fout_los"],
            "min_fout_los_geld": verg["min_fout_los"] * totaalgeld_algeheel,
            "max_fout_los": verg["max_fout_los"],
            "max_fout_los_geld": verg["max_fout_los"] * totaalgeld_algeheel,
            "mw_fout_als1": verg["mw_fout_als1"],
            "mw_fout_als1_geld": verg["mw_fout_als1"] * totaalgeld_algeheel,
            "min_fout_als1": verg["min_fout_als1"],
            "min_fout_als1_geld": verg["min_fout_als1"] * totaalgeld_algeheel,
            "max_fout_als1": verg["max_fout_als1"],
            "max_fout_als1_geld": verg["max_fout_als1"] * totaalgeld_algeheel,
        }

    # Stel het uitvoerwoordenboek samen en retourneer het resultaat.
    return {
        "kanskromme": conv["d"],
        "populatie_totaal": totaalgeld_algeheel,
        "modus_fout_convolutie": conv["modus_fout"],
        "modus_fout_convolutie_geld": conv["modus_fout"] * totaalgeld_algeheel,
        "mediaan_fout_convolutie": conv["mediaan_fout"],
        "mediaan_fout_convolutie_geld": conv["mediaan_fout"] * totaalgeld_algeheel,
        "gemiddelde_fout_convolutie": conv["gemiddelde_fout"],
        "gemiddelde_fout_convolutie_geld": conv["gemiddelde_fout"]
        * totaalgeld_algeheel,
        "mw_fout_convolutie": conv["modus_fout"],
        "mw_fout_convolutie_geld": conv["modus_fout"] * totaalgeld_algeheel,
        "min_fout_convolutie": conv["min_fout"],
        "min_fout_convolutie_geld": conv["min_fout"] * totaalgeld_algeheel,
        "max_fout_convolutie": conv["max_fout"],
        "max_fout_convolutie_geld": conv["max_fout"] * totaalgeld_algeheel,
        "vergelijk_met": vergelijk_met,
        "steekproeven": t_uit,
        "invoer": {
            "model": model,
            "zekerheid": zekerheid,
            "methode": methode,
            "granulariteit": granulariteit,
            "start": start,
            "vergelijk": vergelijk,
        },
    }


def _resultaat_integraal(totaalgeld_fout_hoog: float, totaalgeld_algeheel: float):
    """Geef het exacte resultaat wanneer alle geldmassa integraal is gecontroleerd."""
    frac = totaalgeld_fout_hoog / totaalgeld_algeheel
    return {
        "d": {"x": np.array([frac]), "y": np.array([1.0])},
        "min_fout": frac,
        "max_fout": frac,
        "mediaan_fout": frac,
        "modus_fout": frac,
        "gemiddelde_fout": frac,
    }


def _bepaal_staartkans(zekerheid: float) -> float:
    """Bepaal de afkapkans in de rechterstaart op basis van de gevraagde zekerheid."""
    if 0.0 < zekerheid < 1.0:
        return min(1e-9, max(1e-12, (1.0 - zekerheid) / 1000.0))
    return 1e-9


def _stratum_bovengrens_geld(
    w_laag: float, n_calc: float, k_calc: float, model: str, p_tail: float
) -> float:
    """Bepaal de effectieve bovengrens van de fout in geld voor een laagstratum."""
    if model == "binomiaal":
        q_max = float(beta.ppf(1.0 - p_tail, k_calc + 1.0, n_calc - k_calc + 1.0))
        return min(1.0, q_max) * w_laag
    q_max = float(gamma.ppf(1.0 - p_tail, a=k_calc + 1.0, scale=1.0 / n_calc))
    return q_max * w_laag


def _discretiseer_strata_cdf(
    laag_strata: pd.DataFrame,
    model: str,
    zekerheid: float,
    granulariteit: int,
):
    """Discretiseer elk laagstratum via exacte CDF-verschillen op een adaptief rooster."""
    p_tail = _bepaal_staartkans(zekerheid)

    # Bepaal per stratum de effectieve bovengrens zodat het rooster de drager benut.
    stratum_info = []
    for i in range(len(laag_strata)):
        w_laag = float(laag_strata["waarde_laag"].iloc[i])
        n_calc = float(
            laag_strata["n_laag"].iloc[i] + laag_strata["extra_foutloze_posten"].iloc[i]
        )
        k_calc = float(laag_strata["k_laag"].iloc[i])
        x_max = _stratum_bovengrens_geld(w_laag, n_calc, k_calc, model, p_tail)
        stratum_info.append((w_laag, n_calc, k_calc, x_max))

    totaal_x_max = sum(info[3] for info in stratum_info)
    dx = totaal_x_max / granulariteit

    # Bereken per stratum de discrete celkansen uit de cumulatieve verdelingsfunctie.
    p_strata = []
    totale_offset = 0.0
    for w_laag, n_calc, k_calc, x_max in stratum_info:
        n_bins = int(math.ceil(x_max / dx))
        if n_bins <= 1:
            # Gebruik een moment-behoudende tweepuntsdiscretisatie binnen een enkele cel.
            mu_frac = (
                (k_calc + 1.0) / (n_calc + 2.0)
                if model == "binomiaal"
                else (k_calc + 1.0) / n_calc
            )
            frac = min(1.0, max(0.0, (mu_frac * w_laag) / dx))
            p_strata.append(np.array([1.0 - frac, frac], dtype=float))
        else:
            edges = np.arange(n_bins + 1, dtype=float) * dx
            if model == "binomiaal":
                cdf_vals = beta.cdf(edges / w_laag, k_calc + 1.0, n_calc - k_calc + 1.0)
            else:
                cdf_vals = gamma.cdf(edges / w_laag, a=k_calc + 1.0, scale=1.0 / n_calc)
            p = np.diff(cdf_vals)
            p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
            p = np.maximum(p, 0.0)
            p_som = float(np.sum(p))
            if p_som <= 0.0:
                p = np.array([1.0], dtype=float)
            else:
                p = p / p_som
            p_strata.append(p)
            totale_offset += 0.5 * dx

    return p_strata, dx, totale_offset


def _interpoleer_kwantiel_cdf(
    cum_p: np.ndarray, x_links: float, x_rechts: np.ndarray, target: float
) -> float:
    """Bereken een kwantiel via lineaire interpolatie over celranden met F(x_links) = 0."""
    if target <= 0.0:
        return float(x_links)
    if target >= 1.0:
        return float(x_rechts[-1])

    idx_boven_array = np.where(cum_p >= target)[0]
    if len(idx_boven_array) == 0:
        return float(x_rechts[-1])

    idx_boven = int(idx_boven_array[0])
    p_boven = float(cum_p[idx_boven])
    x_boven = float(x_rechts[idx_boven])

    if idx_boven == 0:
        p_onder = 0.0
        x_onder = float(x_links)
    else:
        p_onder = float(cum_p[idx_boven - 1])
        x_onder = float(x_rechts[idx_boven - 1])

    if p_boven == p_onder:
        return x_boven

    pct = (target - p_onder) / (p_boven - p_onder)
    return x_onder + pct * (x_boven - x_onder)


def _evalueer_enkel_stratum_analytisch(
    laag_strata: pd.DataFrame,
    model: str,
    zekerheid: float,
    granulariteit: int,
    totaalgeld_fout_hoog: float,
    totaalgeld_algeheel: float,
):
    """Bereken kengetallen voor een enkel laagstratum analytisch en bouw de kanskromme op."""
    w_laag = float(laag_strata["waarde_laag"].iloc[0])
    n_calc = float(
        laag_strata["n_laag"].iloc[0] + laag_strata["extra_foutloze_posten"].iloc[0]
    )
    k_calc = float(laag_strata["k_laag"].iloc[0])

    # Bereken de exacte kwantielen, het gemiddelde en de modus voor het laagstratum.
    if model == "binomiaal":
        a = k_calc + 1.0
        b = n_calc - k_calc + 1.0
        min_laag = float(beta.ppf(1.0 - zekerheid, a, b))
        max_laag = float(beta.ppf(zekerheid, a, b))
        med_laag = float(beta.ppf(0.5, a, b))
        gem_laag = a / (a + b)
        mod_laag = (k_calc / n_calc) if n_calc > 0 else 0.0
    else:
        a = k_calc + 1.0
        schaal = 1.0 / n_calc
        min_laag = float(gamma.ppf(1.0 - zekerheid, a=a, scale=schaal))
        max_laag = float(gamma.ppf(zekerheid, a=a, scale=schaal))
        med_laag = float(gamma.ppf(0.5, a=a, scale=schaal))
        gem_laag = a * schaal
        mod_laag = k_calc / n_calc

    # Schaal een foutfractie op het laagstratum naar de totale populatie.
    def naar_totaal(frac_laag: float) -> float:
        return (frac_laag * w_laag + totaalgeld_fout_hoog) / totaalgeld_algeheel

    # Bouw de kanskromme op via exacte celkansen op het adaptieve rooster.
    p_strata, dx, totale_offset = _discretiseer_strata_cdf(
        laag_strata, model, zekerheid, granulariteit
    )
    p_totaal = p_strata[0]
    x_mid_laag = np.arange(len(p_totaal), dtype=float) * dx + totale_offset
    x_mid_fractie = (x_mid_laag + totaalgeld_fout_hoog) / totaalgeld_algeheel
    dx_fractie = dx / totaalgeld_algeheel

    return {
        "d": {"x": x_mid_fractie, "y": p_totaal / dx_fractie},
        "min_fout": naar_totaal(min_laag),
        "max_fout": naar_totaal(max_laag),
        "mediaan_fout": naar_totaal(med_laag),
        "modus_fout": naar_totaal(mod_laag),
        "gemiddelde_fout": naar_totaal(gem_laag),
    }


def _vat_convolutie_samen(
    p_totaal: np.ndarray,
    dx: float,
    totale_offset: float,
    zekerheid: float,
    totaalgeld_fout_hoog: float,
    totaalgeld_algeheel: float,
):
    """Leid de kanskromme en kengetallen af uit een geconvolueerde kansmassavector."""
    # Bepaal de celmiddens voor de dichtheid en de celranden voor de cumulatieve verdeling.
    x_mid_laag = np.arange(len(p_totaal), dtype=float) * dx + totale_offset
    x_mid_fractie = (x_mid_laag + totaalgeld_fout_hoog) / totaalgeld_algeheel
    x_rechts_fractie = (
        x_mid_laag + 0.5 * dx + totaalgeld_fout_hoog
    ) / totaalgeld_algeheel
    x_links_fractie = (
        max(0.0, totale_offset - 0.5 * dx) + totaalgeld_fout_hoog
    ) / totaalgeld_algeheel

    dx_fractie = dx / totaalgeld_algeheel
    d = {"x": x_mid_fractie, "y": p_totaal / dx_fractie}
    cum_p = np.cumsum(p_totaal)

    min_fout = _interpoleer_kwantiel_cdf(
        cum_p, x_links_fractie, x_rechts_fractie, 1.0 - zekerheid
    )
    max_fout = _interpoleer_kwantiel_cdf(
        cum_p, x_links_fractie, x_rechts_fractie, zekerheid
    )
    mediaan_fout = _interpoleer_kwantiel_cdf(
        cum_p, x_links_fractie, x_rechts_fractie, 0.5
    )

    return {
        "d": d,
        "min_fout": min_fout,
        "max_fout": max_fout,
        "mediaan_fout": mediaan_fout,
        "modus_fout": float(x_mid_fractie[int(np.argmax(p_totaal))]),
        "gemiddelde_fout": float(np.sum(x_mid_fractie * p_totaal)),
    }


def convolutie_montecarlo(
    t_uit,
    model,
    zekerheid,
    granulariteit,
    start,
    totaalgeld_laag,
    totaalgeld_fout_hoog,
    totaalgeld_algeheel,
):
    """Convolutie via Monte Carlo simulatie."""
    # Handel het randgeval af zonder laagstratum (alles integraal gecontroleerd).
    if totaalgeld_laag < 0.01:
        return _resultaat_integraal(totaalgeld_fout_hoog, totaalgeld_algeheel)

    # Zorg voor reproduceerbaarheid via de seed.
    if start != 0:
        np.random.seed(start)

    # Simuleer foutfracties uitsluitend voor de strata met positieve waarde_laag.
    laag_strata = t_uit[t_uit["waarde_laag"] > 0]
    n_steekproeven = len(laag_strata)
    krommen = np.zeros((int(granulariteit), n_steekproeven))

    for i in range(n_steekproeven):
        n_calc = (
            laag_strata["n_laag"].iloc[i] + laag_strata["extra_foutloze_posten"].iloc[i]
        )
        k_calc = laag_strata["k_laag"].iloc[i]

        if model == "binomiaal":
            krommen[:, i] = beta.rvs(
                a=k_calc + 1, b=n_calc - k_calc + 1, size=int(granulariteit)
            )
        else:
            krommen[:, i] = gamma.rvs(
                a=k_calc + 1, scale=1.0 / n_calc, size=int(granulariteit)
            )

    # Combineer de gesimuleerde fracties en geldwaarden via een inproduct.
    convolutie = (
        np.dot(krommen, laag_strata["waarde_laag"].values) + totaalgeld_fout_hoog
    ) / totaalgeld_algeheel

    # Schat de kansdichtheid met een kernel density estimator.
    bovengrens = 1.0 if model == "binomiaal" else (np.max(convolutie) + 0.1)
    kde = gaussian_kde(convolutie)
    kde.set_bandwidth(bw_method=kde.factor * 1.5)

    x_grid = np.linspace(0, bovengrens, 512)
    y_vals = kde.evaluate(x_grid)

    # Normaliseer de geschatte kansdichtheid.
    dx = x_grid[1] - x_grid[0]
    oppervlakte = np.sum(y_vals) * dx
    y_vals = y_vals / oppervlakte

    return {
        "d": {"x": x_grid, "y": y_vals},
        "min_fout": np.percentile(convolutie, (1 - zekerheid) * 100),
        "max_fout": np.percentile(convolutie, zekerheid * 100),
        "mediaan_fout": np.percentile(convolutie, 50),
        "modus_fout": x_grid[np.argmax(y_vals)],
        "gemiddelde_fout": np.mean(convolutie),
    }


def convolutie_fft_gelijktijdig(
    t_uit,
    model,
    zekerheid,
    granulariteit,
    totaalgeld_laag,
    totaalgeld_fout_hoog,
    totaalgeld_algeheel,
):
    """Convolutie via gelijktijdige Fast Fourier Transform.

    Transformeert alle strata tegelijk naar het frequentiedomein.
    """
    # Handel het randgeval af zonder laagstratum (alles integraal gecontroleerd).
    if totaalgeld_laag < 0.01:
        return _resultaat_integraal(totaalgeld_fout_hoog, totaalgeld_algeheel)

    laag_strata = t_uit[t_uit["waarde_laag"] > 0]

    # Bereken een enkel laagstratum direct analytisch zonder discretisatiefout.
    if len(laag_strata) == 1:
        return _evalueer_enkel_stratum_analytisch(
            laag_strata,
            model,
            zekerheid,
            granulariteit,
            totaalgeld_fout_hoog,
            totaalgeld_algeheel,
        )

    # Discretiseer de laagstrata via exacte CDF-verschillen op het adaptieve rooster.
    p_strata, dx, totale_offset = _discretiseer_strata_cdf(
        laag_strata, model, zekerheid, granulariteit
    )

    # Voer gelijktijdige convolutie uit via zero-padding en FFT.
    totale_lengte = sum(len(p) for p in p_strata) - len(p_strata) + 1
    pad_lengte = next_fast_len(totale_lengte)

    fft_product = np.ones(pad_lengte, dtype=complex)
    for p in p_strata:
        p_padded = np.pad(p, (0, pad_lengte - len(p)))
        fft_product *= fft(p_padded)

    p_totaal = np.real(ifft(fft_product))[:totale_lengte]
    p_totaal[(p_totaal < 0) & (np.abs(p_totaal) < 1e-12)] = 0.0
    p_totaal = np.maximum(p_totaal, 0.0)
    p_totaal = p_totaal / np.sum(p_totaal)

    return _vat_convolutie_samen(
        p_totaal,
        dx,
        totale_offset,
        zekerheid,
        totaalgeld_fout_hoog,
        totaalgeld_algeheel,
    )


def convolutie_fft(
    t_uit,
    model,
    zekerheid,
    granulariteit,
    totaalgeld_laag,
    totaalgeld_fout_hoog,
    totaalgeld_algeheel,
):
    """Convolutie via paarsgewijze Fast Fourier Transformatie."""
    # Handel het randgeval af zonder laagstratum (alles integraal gecontroleerd).
    if totaalgeld_laag < 0.01:
        return _resultaat_integraal(totaalgeld_fout_hoog, totaalgeld_algeheel)

    laag_strata = t_uit[t_uit["waarde_laag"] > 0]

    # Bereken een enkel laagstratum direct analytisch zonder discretisatiefout.
    if len(laag_strata) == 1:
        return _evalueer_enkel_stratum_analytisch(
            laag_strata,
            model,
            zekerheid,
            granulariteit,
            totaalgeld_fout_hoog,
            totaalgeld_algeheel,
        )

    # Discretiseer de laagstrata via exacte CDF-verschillen op het adaptieve rooster.
    p_strata, dx, totale_offset = _discretiseer_strata_cdf(
        laag_strata, model, zekerheid, granulariteit
    )

    # Voer paarsgewijze convolutie uit in een lus.
    p_totaal = p_strata[0]
    for p_next in p_strata[1:]:
        p_totaal = fftconvolve(p_totaal, p_next, mode="full")
        p_totaal[(p_totaal < 0) & (np.abs(p_totaal) < 1e-12)] = 0.0
        p_totaal = np.maximum(p_totaal, 0.0)
        p_totaal = p_totaal / np.sum(p_totaal)

    return _vat_convolutie_samen(
        p_totaal,
        dx,
        totale_offset,
        zekerheid,
        totaalgeld_fout_hoog,
        totaalgeld_algeheel,
    )


def convolutie_direct(
    t_uit,
    model,
    zekerheid,
    granulariteit,
    totaalgeld_laag,
    totaalgeld_fout_hoog,
    totaalgeld_algeheel,
):
    """Convolutie via directe, naïeve berekening volgens de formele definitie.

    Berekent P(Z = z) = Som(P(X = x) * P(Y = z - x)) zonder gebruik van FFT
    of geoptimaliseerde convolutiefuncties zoals ``numpy.convolve``.
    """
    # Handel het randgeval af zonder laagstratum (alles integraal gecontroleerd).
    if totaalgeld_laag < 0.01:
        return _resultaat_integraal(totaalgeld_fout_hoog, totaalgeld_algeheel)

    laag_strata = t_uit[t_uit["waarde_laag"] > 0]

    # Bereken een enkel laagstratum direct analytisch zonder discretisatiefout.
    if len(laag_strata) == 1:
        return _evalueer_enkel_stratum_analytisch(
            laag_strata,
            model,
            zekerheid,
            granulariteit,
            totaalgeld_fout_hoog,
            totaalgeld_algeheel,
        )

    # Discretiseer de laagstrata via exacte CDF-verschillen op het adaptieve rooster.
    p_strata, dx, totale_offset = _discretiseer_strata_cdf(
        laag_strata, model, zekerheid, granulariteit
    )

    # Voer de directe convolutie stap voor stap uit met een dubbele lus.
    p_totaal = p_strata[0]
    for p_next in p_strata[1:]:
        lengte_huidig = len(p_totaal)
        lengte_volgend = len(p_next)
        lengte_nieuw = lengte_huidig + lengte_volgend - 1

        p_nieuw = np.zeros(lengte_nieuw)

        # Bereken P(Z = i + j) += P(X = i) * P(Y = j) en sla nullen over.
        for i in range(lengte_huidig):
            if p_totaal[i] > 0:
                for j in range(lengte_volgend):
                    p_nieuw[i + j] += p_totaal[i] * p_next[j]

        p_totaal = p_nieuw
        p_totaal[(p_totaal < 0) & (np.abs(p_totaal) < 1e-12)] = 0.0
        p_totaal = np.maximum(p_totaal, 0.0)
        p_totaal = p_totaal / np.sum(p_totaal)

    return _vat_convolutie_samen(
        p_totaal,
        dx,
        totale_offset,
        zekerheid,
        totaalgeld_fout_hoog,
        totaalgeld_algeheel,
    )


def vergelijk_los_en_als1(
    t_uit, model, zekerheid, totaalgeld_laag, totaalgeld_fout_hoog, totaalgeld_algeheel
):
    """Vergelijkingsmethoden: **los** (per stratum) en **als1** (alles samengevoegd)."""
    t_uit_werk = t_uit.copy()
    n_steekproeven = len(t_uit_werk)

    # Extrapoleer per stratum afzonderlijk en tel gewogen op.
    mw_fout_lijst, min_fout_lijst, max_fout_lijst = [], [], []

    for i in range(n_steekproeven):
        w_laag = t_uit_werk["waarde_laag"].iloc[i]
        n_calc = (
            t_uit_werk["n_laag"].iloc[i] + t_uit_werk["extra_foutloze_posten"].iloc[i]
        )
        k_calc = t_uit_werk["k_laag"].iloc[i]

        if w_laag <= 0:
            mw_fout_lijst.append(0.0)
            min_fout_lijst.append(0.0)
            max_fout_lijst.append(0.0)
            continue

        mw_fout_lijst.append(k_calc / n_calc if n_calc > 0 else 0.0)

        if model == "binomiaal":
            min_fout_lijst.append(
                beta.ppf(1 - zekerheid, k_calc + 1, n_calc - k_calc + 1)
            )
            max_fout_lijst.append(beta.ppf(zekerheid, k_calc + 1, n_calc - k_calc + 1))
        else:
            min_fout_lijst.append(
                gamma.ppf(1 - zekerheid, a=k_calc + 1, scale=1.0 / n_calc)
            )
            max_fout_lijst.append(
                gamma.ppf(zekerheid, a=k_calc + 1, scale=1.0 / n_calc)
            )

    t_uit_werk["mw_fout"] = mw_fout_lijst
    t_uit_werk["min_fout"] = min_fout_lijst
    t_uit_werk["max_fout"] = max_fout_lijst

    mw_fout_los = (
        np.sum(t_uit_werk["mw_fout"] * t_uit_werk["waarde_laag"]) + totaalgeld_fout_hoog
    ) / totaalgeld_algeheel
    min_fout_los = (
        np.sum(t_uit_werk["min_fout"] * t_uit_werk["waarde_laag"])
        + totaalgeld_fout_hoog
    ) / totaalgeld_algeheel
    max_fout_los = (
        np.sum(t_uit_werk["max_fout"] * t_uit_werk["waarde_laag"])
        + totaalgeld_fout_hoog
    ) / totaalgeld_algeheel

    # Voeg alle laagstrata samen alsof het één steekproef betreft.
    laag_mask = t_uit_werk["waarde_laag"] > 0
    if totaalgeld_laag < 0.01 or not laag_mask.any():
        frac = totaalgeld_fout_hoog / totaalgeld_algeheel
        return {
            "t_uit": t_uit_werk,
            "mw_fout_los": mw_fout_los,
            "min_fout_los": min_fout_los,
            "max_fout_los": max_fout_los,
            "mw_fout_als1": frac,
            "min_fout_als1": frac,
            "max_fout_als1": frac,
        }

    n_calc_als1 = (
        t_uit_werk.loc[laag_mask, "n_laag"].sum()
        + t_uit_werk.loc[laag_mask, "extra_foutloze_posten"].sum()
    )
    k_calc_als1 = t_uit_werk.loc[laag_mask, "k_laag"].sum()

    mw_fout_als1_laag = k_calc_als1 / n_calc_als1 if n_calc_als1 > 0 else 0.0
    if model == "binomiaal":
        min_fout_als1_laag = beta.ppf(
            1 - zekerheid, k_calc_als1 + 1, n_calc_als1 - k_calc_als1 + 1
        )
        max_fout_als1_laag = beta.ppf(
            zekerheid, k_calc_als1 + 1, n_calc_als1 - k_calc_als1 + 1
        )
    else:
        min_fout_als1_laag = gamma.ppf(
            1 - zekerheid, a=k_calc_als1 + 1, scale=1.0 / n_calc_als1
        )
        max_fout_als1_laag = gamma.ppf(
            zekerheid, a=k_calc_als1 + 1, scale=1.0 / n_calc_als1
        )

    return {
        "t_uit": t_uit_werk,
        "mw_fout_los": mw_fout_los,
        "min_fout_los": min_fout_los,
        "max_fout_los": max_fout_los,
        "mw_fout_als1": (
            (mw_fout_als1_laag * totaalgeld_laag + totaalgeld_fout_hoog)
            / totaalgeld_algeheel
        ),
        "min_fout_als1": (
            (min_fout_als1_laag * totaalgeld_laag + totaalgeld_fout_hoog)
            / totaalgeld_algeheel
        ),
        "max_fout_als1": (
            (max_fout_als1_laag * totaalgeld_laag + totaalgeld_fout_hoog)
            / totaalgeld_algeheel
        ),
    }


def interpolate_quantile(cum_p, x_vals, target):
    """Bereken de exacte fractiewaarde van een kwantiel via lineaire interpolatie."""
    idx_boven_array = np.where(cum_p >= target)[0]

    if len(idx_boven_array) == 0:
        return x_vals[-1]

    idx_boven = idx_boven_array[0]
    if idx_boven == 0:
        return x_vals[0]

    idx_onder = idx_boven - 1
    p_onder = cum_p[idx_onder]
    p_boven = cum_p[idx_boven]
    x_onder = x_vals[idx_onder]
    x_boven = x_vals[idx_boven]

    if p_boven == p_onder:
        return x_boven

    pct = (target - p_onder) / (p_boven - p_onder)
    return x_onder + pct * (x_boven - x_onder)
