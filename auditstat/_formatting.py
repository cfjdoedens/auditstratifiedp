"""Gedeelde hulpfuncties voor Nederlandse getalnotatie in plots.

Nederlandse notatie gebruikt een komma als decimaalteken en een punt als
duizendtal-scheidingsteken (bijv. "1.234,56"), het omgekeerde van de
Engelse/Amerikaanse notatie die matplotlib standaard gebruikt voor
astabels, legenda's en titels.
"""

import math
import re

import matplotlib.pyplot as plt

# Strikte NL-notatie: punt alleen als duizendtalscheiding (groepen van precies
# drie cijfers), komma als decimaalteken. "0.5" en "1.25" zijn dus ongeldig.
_NL_GETAL_STRIKT = re.compile(r"-?(\d{1,3}(\.\d{3})+|\d*)(,\d+)?")


def parse_nl(waarde):
    """Parseer een getal in strikte NL-notatie naar een float, anders None.

    Getallen (int/float) gaan ongewijzigd door; None, NaN, een lege tekst en
    een tekst die niet in NL-notatie staat geven None. Een voorvoegsel "€" is
    toegestaan. Let op: "1.000" wordt gelezen als duizend.
    """
    if waarde is None:
        return None
    if isinstance(waarde, (int, float)):
        return None if math.isnan(waarde) else float(waarde)
    tekst = str(waarde).strip()
    if tekst.startswith("€"):
        tekst = tekst.lstrip("€").strip()
    if tekst in ("", "-", ",", "-,") or not _NL_GETAL_STRIKT.fullmatch(tekst):
        return None
    return float(tekst.replace(".", "").replace(",", "."))


def nl_getal(x, decimalen=2):
    """Formatteert een getal met Nederlandse notatie (vast aantal
    decimalen, komma als decimaalteken, punt als duizendtal-
    scheidingsteken)."""
    fmt = f"{x:,.{decimalen}f}"
    return fmt.replace(",", "X").replace(".", ",").replace("X", ".")


def nl_getal_variabel(x):
    """Formatteert een getal met een door Python zelf gekozen, compact
    aantal decimalen (zoals %g), maar met komma als decimaalteken.
    Geschikt voor labels waar de precisie per waarde sterk uiteenloopt
    (bijv. 0,5 / 0,05 / 0,005)."""
    return f"{x:g}".replace(".", ",")


def nl_tick_formatter(decimalen=2):
    """Geeft een matplotlib-tickformatter terug die getallen weergeeft
    met Nederlandse notatie (komma als decimaalteken, punt als
    duizendtal-scheidingsteken)."""
    return plt.FuncFormatter(lambda x, _pos=None: nl_getal(x, decimalen))
