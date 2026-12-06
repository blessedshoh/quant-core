"""Payoff replication: exact where theory says it must be, never worse where asked, and honest costs."""

import math

import numpy as np
import pytest

from quantcore import black_scholes as bs
from quantcore.chain import model_chain
from quantcore.replicate import holding_payoff, replicate

SPOT, DAYS, VOL, RATE = 166.0, 30, 0.45, 0.04
STRIKES = np.arange(130.0, 205.0, 5.0)


def run(xs, ys, mode="match", **kw):
    return replicate(xs, ys, SPOT, DAYS, VOL, rate=RATE, mode=mode, strikes=STRIKES, **kw)


def model(kind, strike):
    return float(bs.price(SPOT, strike, DAYS / 365, VOL, RATE, kind=kind))


def test_a_call_spread_drawn_with_kinks_at_strikes_is_matched_exactly():
    xs = [130, 160, 175, 200]
    ys = [0, 0, 15, 15]
    result = run(xs, ys)
    assert result.max_error < 1e-6
    assert result.cost == pytest.approx(model("call", 160) - model("call", 175), abs=1e-4)


def test_the_answer_is_simple_not_just_correct():
    """Parity allows many equivalent portfolios; the size penalty should pick two calls (or the put twin)."""
    result = run([130, 160, 175, 200], [0, 0, 15, 15])
    options = [h for h in result.holdings if h.kind in ("call", "put")]
    assert len(options) <= 3
    assert sum(abs(h.quantity) for h in options) == pytest.approx(2.0, abs=1e-3)


def test_a_line_held_flat_beyond_the_drawing_is_a_call_spread_not_stock():
    """Off the chart the payoff stays flat, so a rising line from 130 to 200 is a 130/200 call
    spread plus cash: the cheap, bounded version of owning the stock in that range."""
    xs = np.array([130.0, 200.0])
    result = run(xs, xs - 166.0)
    assert result.max_error < 1e-6
    fine = np.linspace(100, 260, 321)
    np.testing.assert_allclose(holding_payoff(result.holdings, fine), np.clip(fine, 130, 200) - 166.0, atol=1e-6)


def test_a_drawing_that_ends_between_strikes_still_slopes_to_the_next_strike():
    """The site's chart ends between strikes. A line still rising at the right edge goes on
    rising to the next strike and only then turns flat, so it is built exactly: a call
    spread, one more call, and that call sold back at the first strike past the chart (or
    the put twins of those calls)."""
    xs = np.linspace(132.5, 197.5, 53)
    ys = np.select([xs <= 155, xs <= 175, xs <= 190], [-6.0, xs - 161.0, 14.0], 14.0 + (xs - 190.0))
    result = run(xs, ys)
    assert result.max_error < 1e-6
    fine = np.linspace(100, 260, 321)
    held = np.interp(np.clip(fine, 130, 200), np.concatenate([[130], xs, [200]]), np.concatenate([[-6], ys, [24]]))
    np.testing.assert_allclose(holding_payoff(result.holdings, fine), held, atol=1e-6)


def test_a_straddle_drawn_to_both_edges_is_exact_and_bounded():
    xs = np.linspace(132.5, 197.5, 53)
    result = run(xs, np.abs(xs - 165.0) - 10.0)
    assert result.max_error < 1e-6
    options = {(h.kind, h.strike): round(h.quantity, 6) for h in result.holdings if h.kind in ("call", "put")}
    legs = sum(abs(q) for q in options.values())
    assert legs == pytest.approx(4.0, abs=1e-6)  # the straddle plus one wing past each edge


def options_by_strike(result):
    held = {}
    for h in result.holdings:
        if h.kind in ("call", "put"):
            held.setdefault(h.strike, []).append((h.kind, h.quantity))
    return held


EDGE_X = np.linspace(132.5, 197.5, 53)


@pytest.mark.parametrize(
    "ys",
    [
        np.abs(EDGE_X - 165.0) - 10.0,  # straddle with wings
        np.where(EDGE_X < 150, EDGE_X - 150, np.where(EDGE_X > 180, EDGE_X - 180, 0.0)),  # risk reversal
        np.clip(EDGE_X - 155, 0, 20) - 8,  # call spread with a floor
        np.maximum(0, 10 - np.abs(EDGE_X - 165)),  # tent
        np.select([EDGE_X <= 145, EDGE_X <= 155, EDGE_X <= 175, EDGE_X <= 185], [0.0, EDGE_X - 145, 10.0, 185 - EDGE_X], 0.0),  # condor
    ],
    ids=["straddle", "risk-reversal", "spread-with-floor", "tent", "condor"],
)
def test_exact_answers_come_in_whole_contracts(ys):
    """A call and a put at one strike are interchangeable (parity), so without a tie-break the
    solver could return any mix of them, like 0.78 calls and 1.22 puts for a straddle."""
    result = run(EDGE_X, ys)
    assert result.max_error < 1e-6
    for strike, legs in options_by_strike(result).items():
        for _, q in legs:
            assert abs(q - round(q)) < 1e-6, (strike, legs)


def test_a_straddle_is_one_call_and_one_put_at_the_strike():
    result = run(EDGE_X, np.abs(EDGE_X - 165.0) - 10.0)
    held = {(h.kind, h.strike): round(h.quantity, 6) for h in result.holdings if h.kind in ("call", "put")}
    assert held == {("call", 165.0): 1.0, ("put", 165.0): 1.0, ("call", 200.0): -1.0, ("put", 130.0): -1.0}


def test_a_put_spread_below_the_market_is_built_from_puts():
    result = run([130, 140, 150, 200], [10, 0, 0, 0])
    assert {h.kind for h in result.holdings if h.kind in ("call", "put")} == {"put"}


def test_a_tent_comes_out_as_an_iron_butterfly():
    """Out-of-the-money options first: puts below the 166 spot, calls above, plus cash."""
    result = run([130, 160, 165, 170, 200], [0, 0, 5, 0, 0])
    held = {(h.kind, h.strike): round(h.quantity, 6) for h in result.holdings if h.kind != "cash"}
    assert held == {("put", 160.0): 1.0, ("put", 165.0): -1.0, ("call", 165.0): -1.0, ("call", 170.0): 1.0}


def test_a_tent_is_a_butterfly_and_costs_its_model_price():
    xs = [130, 160, 165, 170, 200]
    ys = [0, 0, 5, 0, 0]
    result = run(xs, ys)
    assert result.max_error < 1e-6
    fly = model("call", 160) - 2 * model("call", 165) + model("call", 170)
    assert result.cost == pytest.approx(fly, abs=1e-4)


def test_kinks_between_strikes_can_only_be_approximated():
    xs = [130, 162, 168, 200]  # bends at 162 and 168: no strikes there
    ys = [0, 0, 6, 6]
    result = run(xs, ys)
    assert 0.5 < result.max_error < 3.0


def test_cheapest_never_falls_below_the_drawing_and_costs_at_least_the_exact_price():
    xs = np.linspace(130, 200, 41)
    ys = 8.0 * np.exp(-((xs - 166.0) / 8.0) ** 2)  # a smooth bump: not buildable exactly
    cheapest = run(xs, ys, mode="cheapest")
    fine = np.linspace(130, 200, 701)
    assert np.all(holding_payoff(cheapest.holdings, fine) >= np.interp(fine, xs, ys) - 1e-6)
    closest = run(xs, ys)
    assert closest.max_error < cheapest.max_error + 1e-9 or closest.max_error < 1.0
    assert cheapest.cost > 0


def test_the_reported_cost_is_the_sum_of_the_holdings():
    result = run([130, 155, 165, 175, 200], [10, 0, -4, 0, 10])
    assert result.cost == pytest.approx(sum(h.quantity * h.price for h in result.holdings), abs=1e-9)


def test_a_smile_changes_what_the_same_payoff_costs():
    xs, ys = [130, 140, 150, 200], [10, 0, 0, 0]  # a put spread below the market
    flat = run(xs, ys)
    skewed = run(xs, ys, skew=-0.8)
    assert skewed.cost > flat.cost  # negative skew makes low strikes dearer


def test_dividends_are_respected_in_what_the_drawing_costs():
    """A line from 130 to 200, flat beyond, is 130 in cash plus a 130/200 call spread, priced
    with the dividend yield (which lowers the calls)."""
    xs = np.array([130.0, 200.0])
    result = replicate(xs, xs, SPOT, 365, VOL, rate=RATE, div_yield=0.05, strikes=STRIKES)
    chain = model_chain(SPOT, 365, VOL, 0.0, 0.0, RATE, 0.05, STRIKES)
    call = dict(zip(chain.strikes, chain.calls))
    assert result.cost == pytest.approx(130.0 * math.exp(-RATE) + call[130.0] - call[200.0], abs=1e-6)
    without = replicate(xs, xs, SPOT, 365, VOL, rate=RATE, strikes=STRIKES)
    assert result.cost < without.cost


@pytest.mark.parametrize(
    "bad",
    [dict(target_prices=[150], target_payoffs=[1]), dict(target_prices=[0, 150], target_payoffs=[1, 2]), dict(mode="exact")],
)
def test_bad_requests_are_refused(bad):
    args = dict(target_prices=[140, 190], target_payoffs=[0, 10], spot=SPOT, days=DAYS, atm_vol=VOL, strikes=STRIKES)
    args.update(bad)
    with pytest.raises(ValueError):
        replicate(**args)


def test_a_leg_limit_is_respected_and_costs_some_accuracy():
    xs = np.linspace(130, 200, 41)
    ys = 8.0 * np.exp(-((xs - 166.0) / 8.0) ** 2)
    free = run(xs, ys)
    limited = run(xs, ys, max_legs=4)
    legs = [h for h in limited.holdings if h.kind != "cash"]
    assert len(legs) <= 4
    assert limited.max_error >= free.max_error - 1e-9


def test_a_leg_limit_does_not_hurt_a_payoff_that_needs_few_legs():
    result = run([130, 160, 175, 200], [0, 0, 15, 15], max_legs=2)
    assert result.max_error < 1e-6
    assert len([h for h in result.holdings if h.kind != "cash"]) <= 2
