"""Sizes and services read from pipe labels, as the text recognition really writes them."""

import pytest

from water.labels import (
    FIRE_SERVICE,
    HIGH_SERVICE,
    ORDINARY,
    Text,
    is_water_main,
    own_labels,
    parse_label,
)


@pytest.mark.parametrize(
    ("text", "size", "service"),
    [
        ('6"W. PIPE.', 6, ORDINARY),
        ("=12'W. PIPE", 12, ORDINARY),
        ('I2"W. PIPE.', 12, ORDINARY),
        ('IZ"W. PIPE.', 12, ORDINARY),
        ('g"W.PIPE', 8, ORDINARY),
        ('A"W.PIPE', 4, ORDINARY),
        ('G"W.PIPE: ==', 6, ORDINARY),
        ('12"W.PIPE (F.S.)', 12, FIRE_SERVICE),
        ('8"W.PIPE (ES.)', 8, FIRE_SERVICE),
        ('10" H.S. W. PIPE', 10, HIGH_SERVICE),
        ('.6"HS.M.PIPE', 6, HIGH_SERVICE),
        ("(F.S.)", None, FIRE_SERVICE),
    ],
)
def test_labels(text, size, service):
    label = parse_label(Text(0, 20, 1, text))
    assert (label.size, label.service) == (size, service)


@pytest.mark.parametrize("text", ['B"W. PIPE', 'S"W. PIPE.'])
def test_letters_that_may_be_an_8_or_a_6_are_not_guessed(text):
    assert parse_label(Text(0, 20, 1, text)) is None


@pytest.mark.parametrize("text", ["ROW", "27", "15 W.PIPE", "====", "50'", "M'LEAN ST."])
def test_other_lettering_says_nothing(text):
    assert parse_label(Text(0, 20, 1, text)) is None


def test_a_dash_before_the_number_is_not_a_digit():
    label = parse_label(Text(0, 20, 1, "||6'W. PIPE.O"))
    assert label is None or label.size == 6


def test_a_label_below_belongs_to_the_next_pipe():
    texts = [Text(100, 22, 1, '30"W. PIPE'), Text(100, -24, 1, '36"W. PIPE')]
    assert [label.size for label in own_labels(texts)] == [30]


def test_most_readings_win_and_places_stay_apart():
    texts = [
        Text(100, 22, 1, '8"W. PIPE'),
        Text(104, 20, 1, '8"W PIPE'),
        Text(98, 21, 0.3, '6"W. P'),
    ]
    texts.append(Text(500, 20, 1, '12"W. PIPE'))
    assert [label.size for label in own_labels(texts)] == [8, 12]


def test_oil_pipes_are_not_water_mains():
    assert not is_water_main([Text(200, 20, 1, '5" OIL SUPPLY'), Text(210, -18, 1, "PIPE")])
    assert is_water_main([Text(200, 20, 1, '6"W. PIPE'), Text(300, 48, 1, "OIL")])
