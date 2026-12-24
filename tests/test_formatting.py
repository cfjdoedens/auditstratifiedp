import math

import pytest

from auditstat._formatting import parse_nl


@pytest.mark.parametrize(
    "tekst, verwacht",
    [
        ("1.000.000", 1_000_000),
        ("12.500,5", 12500.5),
        ("1.000", 1000),
        ("123", 123),
        ("0,5", 0.5),
        (",5", 0.5),
        ("-3,25", -3.25),
        ("€ 75.000", 75000),
        ("  42 ", 42),
        ("1234", 1234),
        ("1234,5", 1234.5),
    ],
)
def test_geldige_nl_notatie(tekst, verwacht):
    assert parse_nl(tekst) == pytest.approx(verwacht)


@pytest.mark.parametrize(
    "tekst",
    [
        "0.5",
        "1.25",
        "0.01",
        "12.5",
        "1.2345",
        "1.00.000",
        "1,2,3",
        "abc",
        "nan",
        "inf",
        "1e3",
        "",
        "  ",
        "-",
        ",",
        "1.000,",
        "1..000",
        ".5",
        "12.34.567",
    ],
)
def test_ongeldige_notatie_geeft_none(tekst):
    assert parse_nl(tekst) is None


def test_getallen_en_leeg():
    assert parse_nl(None) is None
    assert parse_nl(float("nan")) is None
    assert parse_nl(0.5) == 0.5
    assert parse_nl(3) == 3.0
    assert not math.isnan(parse_nl(2.5))
