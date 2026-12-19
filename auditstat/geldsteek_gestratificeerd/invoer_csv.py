"""CSV-uitwisseling van de invoertabel van de evaluatie en de projectie.

Eén bestand bevat de invoertabel van de app: een regel per stratum, kop met
de kolomnamen, scheidingsteken ``;`` en getallen in Nederlandse notatie
(punt als duizendtalscheiding, komma als decimaalteken), zodat het bestand
direct in een Nederlandse Excel opent en een export/import-ronde de tabel
ongewijzigd laat. Instellingen (zekerheid, model, granulariteit, ...) staan
niet in het bestand.

Modus ``"evaluatie"`` (``evalueer_geldsteek_gestratificeerd``):

- verplicht: ``naam``, ``waarde_laag``, ``n_laag``, ``k_laag``
- optioneel: ``ihr``, ``ibr``, ``car`` (standaard ``H``), ``waarde_hoog``,
  ``fout_hoog`` (standaard 0), ``materialiteit`` (standaard 0,01)

Modus ``"projectie"`` (``projecteer_geldsteek_gestratificeerd``):

- verplicht: ``naam``, ``waarde_laag``, ``n_laag``, ``n_tot_nu``, ``k_tot_nu``
- optioneel: ``p_rest`` (leeg = waargenomen fractie), ``ihr``, ``ibr``,
  ``car``, ``waarde_hoog``, ``fout_hoog``, ``materialiteit``

``materialiteit`` is een fractie (<= 1) of een bedrag in euro's (> 1).
"""

from __future__ import annotations

import csv
import io
import re

import pandas as pd

MODI = ("evaluatie", "projectie")

# Kolomvolgorde zoals in de tabel van de app.
KOLOMMEN = {
    "evaluatie": [
        "naam",
        "waarde_laag",
        "n_laag",
        "k_laag",
        "ihr",
        "ibr",
        "car",
        "waarde_hoog",
        "fout_hoog",
        "materialiteit",
    ],
    "projectie": [
        "naam",
        "waarde_laag",
        "n_laag",
        "n_tot_nu",
        "k_tot_nu",
        "p_rest",
        "ihr",
        "ibr",
        "car",
        "waarde_hoog",
        "fout_hoog",
        "materialiteit",
    ],
}
_VERPLICHT = {
    "evaluatie": ("naam", "waarde_laag", "n_laag", "k_laag"),
    "projectie": ("naam", "waarde_laag", "n_laag", "n_tot_nu", "k_tot_nu"),
}
_STANDAARD = {
    "ihr": "H",
    "ibr": "H",
    "car": "H",
    "waarde_hoog": "0",
    "fout_hoog": "0",
    "materialiteit": "0,01",
    "p_rest": "",
}
_RISICO = ("H", "M", "L")
_TEKSTKOLOMMEN = ("naam", "ihr", "ibr", "car")
_GEHEEL = ("n_laag", "n_tot_nu")
# Minimaal aantal decimalen in de weergave, zoals de tabelcallbacks van de app.
_DECIMALEN = {
    "waarde_laag": 2,
    "n_laag": 0,
    "k_laag": 2,
    "n_tot_nu": 0,
    "k_tot_nu": 2,
    "p_rest": 0,
    "waarde_hoog": 2,
    "fout_hoog": 2,
    "materialiteit": 2,
}

# Strikte NL-notatie; weigert bewust "1234.56" (zou anders als 123456 worden
# gelezen).
_NL_GETAL = re.compile(r"^(\d{1,3}(\.\d{3})+|\d+)(,\d+)?$")


def _modus_controle(modus: str) -> None:
    if modus not in MODI:
        raise ValueError(f"modus moet een van {MODI} zijn, kreeg {modus!r}.")


def _tekst(cel) -> str:
    if cel is None or (not isinstance(cel, str) and pd.isna(cel)):
        return ""
    return str(cel).strip()


def _naar_getal(tekst: str) -> float:
    return float(tekst.replace(".", "").replace(",", "."))


def _nl_tekst(getal: float, tekst: str, min_decimalen: int) -> str:
    """Getal in NL-notatie met minstens `min_decimalen` en de decimalen uit `tekst`."""
    decimalen = max(len(tekst.split(",")[1]) if "," in tekst else 0, min_decimalen)
    return (
        f"{getal:,.{decimalen}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    )


def maak_strata_invoer_csv(df: pd.DataFrame, modus: str) -> str:
    """Zet de invoertabel om in CSV-tekst (zie moduledocstring).

    Rijen zonder naam worden overgeslagen; kolommen die in `df` ontbreken
    worden leeg geschreven. Een euroteken voor de materialiteit
    (``"€ 75.000,00"``) valt weg.
    """
    _modus_controle(modus)
    kolommen = KOLOMMEN[modus]
    uit = io.StringIO(newline="")
    schrijver = csv.writer(uit, delimiter=";", lineterminator="\n")
    schrijver.writerow(kolommen)
    for _, rij in df.iterrows():
        cellen = [_tekst(rij.get(k)) for k in kolommen]
        if not cellen[0]:
            continue
        cellen = [c.lstrip("€").strip() if c.startswith("€") else c for c in cellen]
        schrijver.writerow(cellen)
    return uit.getvalue()


def lees_strata_invoer_csv(inhoud: str | bytes, modus: str) -> pd.DataFrame:
    """Lees een invoer-CSV strikt in en valideer.

    Geeft een DataFrame met de kolommen van de app-tabel (alle waarden als
    tekst in NL-notatie, ontbrekende optionele kolommen met de standaard
    ingevuld; een materialiteit boven 1 krijgt ``"€ "`` ervoor, zoals in de
    app).

    Raises
    ------
    ValueError
        Met één melding per gevonden probleem (met regelnummer). Er wordt
        dan niets teruggegeven, zodat de bestaande invoer ongemoeid blijft.
    """
    _modus_controle(modus)
    if isinstance(inhoud, bytes):
        try:
            inhoud = inhoud.decode("utf-8-sig")
        except UnicodeDecodeError as fout:
            raise ValueError("Het bestand is geen UTF-8-tekst.") from fout
    inhoud = inhoud.lstrip("\ufeff")
    regels = inhoud.splitlines()
    if not any(r.strip() for r in regels):
        raise ValueError("Het bestand is leeg.")
    kop_regel = next(r for r in regels if r.strip())
    scheiding = ";" if ";" in kop_regel else ","
    lezer = csv.reader(io.StringIO(inhoud), delimiter=scheiding)

    toegestaan = KOLOMMEN[modus]
    fouten: list[str] = []
    kop: list[str] | None = None
    rijen: list[dict[str, str]] = []
    gezien: dict[str, int] = {}

    for rij in lezer:
        regel = lezer.line_num
        if not any(c.strip() for c in rij):
            continue
        if kop is None:
            kop = [c.strip() for c in rij]
            onbekend = [k for k in kop if k not in toegestaan]
            if onbekend:
                fouten.append(
                    f"Regel {regel}: onbekende kolom(men) {', '.join(onbekend)}; "
                    f"toegestaan: {', '.join(toegestaan)}."
                )
            dubbel = sorted({k for k in kop if kop.count(k) > 1})
            if dubbel:
                fouten.append(f"Regel {regel}: dubbele kolom(men) {', '.join(dubbel)}.")
            ontbreekt = [k for k in _VERPLICHT[modus] if k not in kop]
            if ontbreekt:
                fouten.append(
                    f"Regel {regel}: verplichte kolom(men) ontbreken: "
                    f"{', '.join(ontbreekt)}."
                )
            if fouten:
                break
            continue
        if len(rij) != len(kop):
            fouten.append(
                f"Regel {regel}: {len(rij)} velden, verwacht {len(kop)} (kop)."
            )
            continue
        cellen = {k: c.strip() for k, c in zip(kop, rij, strict=True)}
        fouten.extend(_controleer_rij(cellen, regel, modus, gezien))
        rijen.append(cellen)

    if fouten:
        raise ValueError("\n".join(fouten))
    if not rijen:
        raise ValueError("Het bestand bevat geen strata onder de kop.")

    # Aanvullen met standaardwaarden en formatteren.
    uit = []
    for cellen in rijen:
        nieuw = {}
        for kolom in toegestaan:
            tekst = cellen.get(kolom, "")
            if tekst == "" and kolom in _STANDAARD:
                tekst = _STANDAARD[kolom]
            if kolom in _DECIMALEN and tekst != "":
                getal = _naar_getal(tekst)
                # Zoals de standaardtabel van de app: een nul in het
                # hoogstratum blijft "0".
                if kolom in ("waarde_hoog", "fout_hoog") and getal == 0:
                    tekst = "0"
                else:
                    tekst = _nl_tekst(getal, tekst, _DECIMALEN[kolom])
                if kolom == "materialiteit" and getal > 1:
                    tekst = "\u20ac " + tekst
            nieuw[kolom] = tekst
        uit.append(nieuw)
    return pd.DataFrame(uit, columns=toegestaan)


def _controleer_rij(cellen: dict, regel: int, modus: str, gezien: dict) -> list[str]:
    """Geef de fouten van één rij (leeg als de rij geldig is)."""
    fouten: list[str] = []
    naam = cellen.get("naam", "")
    label = f'Regel {regel} ("{naam}")' if naam else f"Regel {regel}"

    if not naam:
        return [f"Regel {regel}: naam ontbreekt."]
    if naam.lower() in gezien:
        fouten.append(f"{label}: naam komt al voor op regel {gezien[naam.lower()]}.")
    else:
        gezien[naam.lower()] = regel

    waarden: dict[str, float] = {}
    for kolom, tekst in cellen.items():
        if kolom in _TEKSTKOLOMMEN or kolom not in KOLOMMEN[modus]:
            continue
        if tekst == "":
            if kolom in _VERPLICHT[modus]:
                fouten.append(f"{label}: {kolom} ontbreekt.")
            continue
        if not _NL_GETAL.match(tekst):
            fouten.append(
                f'{label}: {kolom} "{tekst}" is geen geldig getal in Nederlandse '
                "notatie (punt als duizendtalscheiding, komma als decimaalteken)."
            )
            continue
        waarden[kolom] = _naar_getal(tekst)

    for kolom in ("ihr", "ibr", "car"):
        tekst = cellen.get(kolom, "")
        if tekst and tekst not in _RISICO:
            fouten.append(
                f'{label}: {kolom} "{tekst}" is ongeldig; toegestaan: H, M, L.'
            )

    for kolom, w in waarden.items():
        if kolom == "materialiteit":
            if w <= 0:
                fouten.append(f"{label}: materialiteit moet groter zijn dan 0.")
        elif kolom == "p_rest":
            if not 0 <= w <= 1:
                fouten.append(f"{label}: p_rest moet tussen 0 en 1 liggen.")
        elif w < 0:
            fouten.append(f"{label}: {kolom} mag niet negatief zijn.")
        elif kolom in _GEHEEL and not w.is_integer():
            fouten.append(f"{label}: {kolom} moet een geheel getal zijn.")

    def _groter(klein: str, groot: str) -> None:
        if klein in waarden and groot in waarden and waarden[klein] > waarden[groot]:
            fouten.append(f"{label}: {klein} mag niet groter zijn dan {groot}.")

    if modus == "evaluatie":
        _groter("k_laag", "n_laag")
    else:
        _groter("n_tot_nu", "n_laag")
        _groter("k_tot_nu", "n_tot_nu")
        if waarden.get("n_tot_nu") == 0 and "p_rest" not in waarden:
            fouten.append(f"{label}: p_rest is verplicht als n_tot_nu 0 is.")
    waarden.setdefault("waarde_hoog", 0.0)
    _groter("fout_hoog", "waarde_hoog")
    return fouten
