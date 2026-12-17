"""Tests voor de kruiscontrole van de convolutiemethoden."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))

from kruiscontrole_convolutie import kruiscontrole_convolutie  # noqa: E402


def test_kruiscontrole_zonder_afwijkingen():
    rapport = kruiscontrole_convolutie(aantal_scenarios=2, seed=7)
    assert rapport.ok
    assert rapport.aantal_vergelijkingen == 2 * 3
    assert "OK" in rapport.to_markdown()


def test_kruiscontrole_pakt_foute_methode_op(monkeypatch):
    """Trap: een expres verkeerde 'FFT samen'-uitkomst moet een bevinding opleveren."""
    import kruiscontrole_convolutie as module

    origineel = module._evalueer

    def vervalste_evalueer(data, methode, seed):
        resultaat = origineel(data, methode, seed)
        if methode == "FFT samen":
            return resultaat + 0.01
        return resultaat

    monkeypatch.setattr(module, "_evalueer", vervalste_evalueer)
    rapport = module.kruiscontrole_convolutie(aantal_scenarios=2, seed=7)
    assert not rapport.ok
    assert all(b.methode == "FFT samen" for b in rapport.bevindingen)
    assert "Scenario" in rapport.to_markdown()


def test_kruiscontrole_pakt_afwijkende_monte_carlo_op(monkeypatch):
    """Trap: een veel te afwijkende Monte Carlo-schatting moet worden gepakt."""
    import kruiscontrole_convolutie as module

    origineel = module._evalueer

    def vervalste_evalueer(data, methode, seed):
        resultaat = origineel(data, methode, seed)
        if methode == "Monte Carlo":
            return resultaat + 0.5
        return resultaat

    monkeypatch.setattr(module, "_evalueer", vervalste_evalueer)
    rapport = module.kruiscontrole_convolutie(aantal_scenarios=1, seed=3)
    assert not rapport.ok
    assert any(b.methode == "Monte Carlo" for b in rapport.bevindingen)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
