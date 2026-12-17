"""Kruiscontrole van de vier convolutiemethoden in auditstat.

Deze module genereert deterministische en willekeurige gestratificeerde
steekproefscenario's en vergelijkt de geschatte maximale foutfractie
(bij gegeven zekerheid) tussen de methoden:

- "direct"
- "FFT paarsgewijs"
- "FFT samen"
- "Monte Carlo"

De drie exacte/deterministische methoden moeten nagenoeg exact overeenkomen;
Monte Carlo is stochastisch en wordt met een lossere tolerantie vergeleken.
Afwijkingen worden als bevinding gerapporteerd; bij een te grote afwijking
is het proces-afbreekcommando (exit-code) ongelijk aan nul.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from auditstat.geldsteek_gestratificeerd.evalueer_geldsteek_gestratificeerd import (
    evalueer_geldsteek_gestratificeerd,
)

METHODEN_EXACT = ["direct", "FFT paarsgewijs", "FFT samen"]
METHODE_STOCHASTISCH = "Monte Carlo"

TOLERANTIE_EXACT = 1e-9
TOLERANTIE_MONTE_CARLO = 5e-3
GRANULARITEIT_FFT = 10_000
AANTAL_MONTE_CARLO_STEKPROEVEN = 200_000
AANTAL_SCENARIOS = 8
Zekerheid_BASIS = 0.95


@dataclass
class Bevinding:
    scenario: str
    methode: str
    verwacht: float
    gevonden: float
    afwijking: float
    tolerantie: float


@dataclass
class Rapport:
    aantal_scenarios: int
    aantal_vergelijkingen: int = 0
    bevindingen: list[Bevinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.bevindingen

    def to_markdown(self) -> str:
        if self.ok:
            return (
                f"Kruiscontrole OK: {self.aantal_scenarios} scenario's, "
                f"{self.aantal_vergelijkingen} methodevergelijkingen, geen afwijkingen."
            )
        regels = [
            f"Kruiscontrole vond {len(self.bevindingen)} afwijking(en) "
            f"in {self.aantal_scenarios} scenario's:",
            "",
            "| Scenario | Methode | Verwacht | Gevonden | Afwijking | Tolerantie |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for b in self.bevindingen:
            regels.append(
                f"| {b.scenario} | {b.methode} | {b.verwacht:.6g} | {b.gevonden:.6g} "
                f"| {b.afwijking:.3g} | {b.tolerantie:.3g} |"
            )
        return "\n".join(regels)


def _maak_scenario(naam: str, rng: np.random.Generator) -> pd.DataFrame:
    """Genereer één gestratificeerd steekproefscenario."""
    aantal_strata = int(rng.integers(2, 6))
    namen = [f"Stratum {i + 1}" for i in range(aantal_strata)]
    waarde_laag = rng.uniform(1_000.0, 500_000.0, size=aantal_strata).round(2)
    n_laag = rng.integers(10, 200, size=aantal_strata)
    k_laag = rng.integers(0, max(2, int(n_laag.min()) // 4), size=aantal_strata).astype(float)
    return pd.DataFrame(
        {
            "naam": namen,
            "waarde_laag": waarde_laag,
            "n_laag": n_laag,
            "k_laag": k_laag,
            "ihr": rng.choice(["H", "M", "L"], size=aantal_strata),
            "ibr": rng.choice(["H", "M", "L"], size=aantal_strata),
            "car": rng.choice(["H", "M", "L"], size=aantal_strata),
            "materialiteit": rng.uniform(0.005, 0.05, size=aantal_strata).round(4),
            "waarde_hoog": np.zeros(aantal_strata),
            "fout_hoog": np.zeros(aantal_strata),
        }
    )


def _evalueer(data: pd.DataFrame, methode: str, seed: int) -> float:
    resultaat = evalueer_geldsteek_gestratificeerd(
        data,
        model="binomiaal",
        zekerheid=Zekerheid_BASIS,
        methode=methode,
        granulariteit=GRANULARITEIT_FFT if methode != METHODE_STOCHASTISCH else AANTAL_MONTE_CARLO_STEKPROEVEN,
        start=seed,
        vergelijk=False,
    )
    return float(resultaat["max_fout_convolutie"])


def kruiscontrole_convolutie(aantal_scenarios: int = AANTAL_SCENARIOS, seed: int = 42) -> Rapport:
    """Voer de kruiscontrole uit en geef een Rapport terug."""
    rng = np.random.default_rng(seed)
    rapport = Rapport(aantal_scenarios=aantal_scenarios)

    for i in range(aantal_scenarios):
        scenario_naam = f"scenario-{i + 1}"
        data = _maak_scenario(scenario_naam, rng)

        resultaten = {
            methode: _evalueer(data, methode, seed=seed + i)
            for methode in METHODEN_EXACT + [METHODE_STOCHASTISCH]
        }

        # Referentie: de exacte 'direct'-methode.
        referentie = resultaten["direct"]
        for methode in METHODEN_EXACT[1:]:
            rapport.aantal_vergelijkingen += 1
            afwijking = abs(resultaten[methode] - referentie)
            if afwijking > TOLERANTIE_EXACT:
                rapport.bevindingen.append(
                    Bevinding(scenario_naam, methode, referentie, resultaten[methode], afwijking, TOLERANTIE_EXACT)
                )

        rapport.aantal_vergelijkingen += 1
        afwijking_mc = abs(resultaten[METHODE_STOCHASTISCH] - referentie)
        if afwijking_mc > TOLERANTIE_MONTE_CARLO:
            rapport.bevindingen.append(
                Bevinding(
                    scenario_naam,
                    METHODE_STOCHASTISCH,
                    referentie,
                    resultaten[METHODE_STOCHASTISCH],
                    afwijking_mc,
                    TOLERANTIE_MONTE_CARLO,
                )
            )

    return rapport


def main() -> int:
    rapport = kruiscontrole_convolutie()
    print(rapport.to_markdown())
    return 0 if rapport.ok else 1


if __name__ == "__main__":
    sys.exit(main())
