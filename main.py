"""Washout dip buyer for hourly Solana bars, long-only, cash by default.

The final window is a future 72 hours with no warm-up, so the bot is
built for robustness rather than for the dev window: it only buys a
symbol that has washed out over the trailing 8 hourly closes, sizes
inside the 25% weight cap, and leaves through a take-profit, a
trailing stop, a hard stop, or a maximum hold -- whichever comes
first. Regime brakes shrink new buys (never force sales) when the
whole universe is falling, after losing exits, or in drawdown. A
small pace sleeve guarantees the minimum-trades guardrail even in a
flat window. Deterministic: no clock, environment, or randomness.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

DIP_BARS = 8          # trailing closes for the washout measure
DIP_MIN = -0.030      # buy only down at least 3% over DIP_BARS
SIZE = 0.245          # fraction of equity per dip position
MAX_POS = 4
TAKE_PROFIT = 0.036
TRAIL_ARM = 0.020
TRAIL = 0.010
STOP = -0.060
MAX_HOLD = 24
COOLDOWN = 3
PACE_FROM = 36        # bar where the pace sleeve may start
PACE_SIZE = 0.08
PACE_HOLD = 12
SLIPPAGE_BPS = 300

closes = {}       # symbol -> [close, ...] in quote units (float)
entry = {}        # symbol -> dict(price, bar, peak, max_hold)
cooldown = {}     # symbol -> first bar it may be bought again
pending = {}      # symbol -> max_hold of a buy not yet filled
filled = 0        # filled buys so far
loss_streak = 0
peak_equity = 0


def _price(state, symbol):
    raw = state.close(symbol)
    if raw is None:
        return None
    return raw / 10 ** state.symbols[symbol]["price_scale"]


def _ret(hist, bars):
    if len(hist) <= bars or hist[-1 - bars] <= 0:
        return None
    return hist[-1] / hist[-1 - bars] - 1.0


def _brake(state):
    """Scale factor for new dip buys in bad regimes."""
    factor = 1.0
    rets = []
    for hist in closes.values():
        r = _ret(hist, 24) if len(hist) > 24 else _ret(hist, 12)
        if r is not None:
            rets.append(r)
    if rets:
        rets.sort()
        median = rets[len(rets) // 2]
        if median <= -0.04:
            factor *= 0.4
    if loss_streak >= 2:
        factor *= 0.5
    if peak_equity > 0:
        dd = state.equity / peak_equity - 1.0
        if dd <= -0.06:
            factor *= 0.25
        elif dd <= -0.03:
            factor *= 0.5
    return factor


def on_batch(state, batch):
    global filled, loss_streak, peak_equity
    bar = state.seq
    peak_equity = max(peak_equity, state.equity)
    for b in batch["bars"]:
        sym = b["symbol"]
        closes.setdefault(sym, []).append(
            int(b["c"]) / 10 ** state.symbols[sym]["price_scale"])
    for fill in batch["fills"]:
        sym = fill["symbol"]
        if fill["status"] != "filled":
            pending.pop(sym, None)
            continue
        if fill["side"] == "buy":
            filled += 1
            price = int(fill["price"]) / 10 ** state.symbols[sym]["price_scale"]
            entry[sym] = {"price": price, "bar": bar, "peak": price,
                          "max_hold": pending.pop(sym, MAX_HOLD)}
        else:
            held = entry.pop(sym, None)
            cooldown[sym] = bar + COOLDOWN
            if held is not None:
                price = int(fill["price"]) / 10 ** state.symbols[sym]["price_scale"]
                loss_streak = loss_streak + 1 if price < held["price"] else 0
    if state.warming_up:
        return []

    orders = []
    # Exits first: take-profit, trailing stop, hard stop, max hold.
    for sym in sorted(state.positions):
        held = entry.get(sym)
        price = _price(state, sym)
        if held is None or price is None:
            continue
        held["peak"] = max(held["peak"], price)
        ret = price / held["price"] - 1.0
        trail_hit = (held["peak"] / held["price"] - 1.0 >= TRAIL_ARM
                     and price / held["peak"] - 1.0 <= -TRAIL)
        if (ret >= TAKE_PROFIT or ret <= STOP or trail_hit
                or bar - held["bar"] >= held["max_hold"]):
            orders.append({"side": "sell", "symbol": sym,
                           "qty": state.positions[sym].qty,
                           "max_slippage_bps": SLIPPAGE_BPS})
    selling = {o["symbol"] for o in orders}
    open_count = len(state.positions) - len(selling) + len(pending)
    cash = state.cash

    def buy(sym, fraction, max_hold):
        nonlocal cash, open_count
        amount = int(state.equity * fraction)
        amount = min(amount, int(state.weight_room(sym) * 0.99),
                     int(cash * 0.98))
        if amount < int(state.hello["fees"]["min_notional_quote_units"]):
            return
        orders.append({"side": "buy", "symbol": sym,
                       "notional_quote_units": amount,
                       "max_slippage_bps": SLIPPAGE_BPS})
        pending[sym] = max_hold
        cash -= amount
        open_count += 1

    # Dip buys, deepest washout first.
    factor = _brake(state)
    dips = []
    for sym, hist in closes.items():
        if sym in state.positions or sym in pending or sym in selling:
            continue
        if bar < cooldown.get(sym, 0):
            continue
        r = _ret(hist, DIP_BARS)
        if r is not None and r <= DIP_MIN:
            dips.append((r, sym))
    for _, sym in sorted(dips):
        if open_count >= MAX_POS:
            break
        buy(sym, SIZE * factor, MAX_HOLD)

    # Pace sleeve: project filled trades; top up with small positions
    # in the most oversold (or strongest) names so the guardrail holds.
    if bar >= PACE_FROM:
        projected = filled + len(pending) + len(state.positions)
        want = min(8, (bar + 8) // 8)
        if projected < want:
            ranked = []
            for sym, hist in closes.items():
                if sym in state.positions or sym in pending or sym in selling:
                    continue
                if bar < cooldown.get(sym, 0):
                    continue
                r8 = _ret(hist, DIP_BARS)
                r12 = _ret(hist, 12)
                if r8 is not None and r8 <= -0.01:
                    ranked.append((0, r8, sym))
                elif r12 is not None:
                    ranked.append((1, -r12, sym))
            for _, _, sym in sorted(ranked)[:2]:
                if open_count >= MAX_POS + 2:
                    break
                buy(sym, PACE_SIZE, PACE_HOLD)
    # Never exceed the harness order cap, whatever the caps say.
    return orders[:state.hello["caps"]["max_orders_per_bar"]]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
