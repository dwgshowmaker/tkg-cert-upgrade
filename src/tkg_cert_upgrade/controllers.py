"""Online preventive certification controllers and causal audit utilities.

Implements:
- Guarded S2 (`prev_S2_obs`, Section 4.1) with isotonic `pool64` missing-score
  adviser (Supplementary Section S3) and Proposition S2 Bernstein probe.
- Contract I / I-strict delayed certification (`delay_partial`, `delay_strict1`).
- In-protocol query comparators (Table 1):
  - `LA-Query` (`la_query_0`, `la_query_25`, `la_query_50`, `la_query_75`, `la_query_100`)
  - `cbm_query` (guarded Bernoulli variance) and `cbm_lazy` (lazy Bernoulli variance)
  - `rand_hedge` (prediction-free random query ordering)
  - `prev_L_obs` (earlier preventive controller)
  - `lazy_cap_fifo`, `prev_U_obs`, `prev_U_prior`, `prev_R_obs`, `prev_R_prior`
- Sequential streaming execution and unpaid-label / future-cutoff / score-erasure
  causal audits (Supplementary Section S6).
- 48-stream synthetic score-reversal stress test (Section 5.2, Supplementary Section S3).
"""

from __future__ import annotations

import hashlib
import heapq
from itertools import product
from math import ceil, floor, log, sqrt
from random import Random
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from .certificate import (
    certify_schedule,
    hash_arrays,
    relevant_classes,
    single_release_depth,
)

DEFAULT_S2_CONFIG: dict[str, Any] = {
    "z": 1.0,
    "delta": 1,
    "ratio": 0.4,
    "active": 0,
    "dgoal": 0,
    "extra": 2,
}
PROBE_EPS: float = 0.01
LA_WEIGHTS: dict[str, float] = {f"la_query_{k}": k / 100.0 for k in (0, 25, 50, 75, 100)}
_LEGACY_HEDGE_SEEDS = (17, 43, 97, 131, 173, 211, 257, 307)


def _child_seed(*fields: Any) -> int:
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, fields)).encode("utf-8")).digest()[:8],
        "big",
    )


def _pair_array(keys: Sequence[tuple[int, int]]) -> np.ndarray:
    return np.asarray(keys, dtype="<i4").reshape(-1, 2)


def bernstein_lcb(
    mu: float, var: float, tier: str = "bern", eps: float = PROBE_EPS
) -> float:
    """Conditional Bernoulli lower confidence bound (Proposition S2)."""
    if tier == "z3":
        return mu - 3.0 * sqrt(var)
    assert tier == "bern", f"Unsupported probe tier: {tier}"
    x = log(1.0 / eps)
    return mu - x / 3.0 - sqrt((x / 3.0) ** 2 + 2.0 * var * x)


def batch_features(
    items: Sequence[tuple[tuple[int, int], int, float, bool]]
) -> Iterator[tuple[tuple[int, int], int, float, bool, float, float]]:
    """Attach within-class birth-order quantile and overall batch fraction."""
    counts = [sum(x[1] == s for x in items) for s in range(3)]
    ranks = [0, 0, 0]
    total = len(items)
    for j, (idx, s, p, known) in enumerate(items):
        rel = (ranks[s] + 0.5) / counts[s]
        ranks[s] += 1
        assert known or s == 1
        yield idx, s, p, bool(known), rel, (j + 0.5) / total


class IsotonicAdviser:
    """Online Beta(1, 19) PAVA estimator for missing first-interaction-only scores."""

    def __init__(self, mode: str = "pool64") -> None:
        self.mode = mode
        self.n = [[0] * 8 for _ in range(3)]
        self.z = [[0] * 8 for _ in range(3)]

    def update(self, support: int, quantile: float, bit: int) -> None:
        bucket = int(quantile * 8)
        self.n[support][bucket] += 1
        self.z[support][bucket] += int(bit)

    def curve(self, support: int) -> list[float]:
        """Pool-adjacent-violators nonincreasing fit over eight quantile bins."""
        blocks: list[tuple[int, int, int]] = []
        for j in range(8):
            blocks.append((1 + self.z[support][j], 20 + self.n[support][j], 1))
            while len(blocks) > 1:
                a, b, k = blocks[-2]
                u, vv, l_len = blocks[-1]
                if a * vv > u * b:
                    break
                blocks[-2:] = [(a + u, b + vv, k + l_len)]
        return [min(0.499999999, a / b) for a, b, k in blocks for _ in range(k)]

    def birth(
        self, items: Sequence[tuple[tuple[int, int], int, float, bool]]
    ) -> Iterator[tuple[tuple[int, int], int, float, bool, float, float]]:
        curve = self.curve(1)
        for idx, s, p, known, q, r in batch_features(items):
            if not known:
                if self.mode == "fix_neutral":
                    p = 0.499999999999
                elif self.mode == "rank_quantile":
                    p = (1.0 - q) * 0.5
                elif self.mode == "online_bayes":
                    p = curve[int(q * 8)]
                elif self.mode.startswith("pool"):
                    size = int(self.mode[4:])
                    p = (
                        0.499999999999
                        if sum(self.n[s]) < size
                        else curve[int(q * 8)] * (1.0 - q * 1e-6)
                    )
                else:
                    assert self.mode in ("fifo", "pred_v13", "oracle_missing")
            assert 0.0 <= p <= 1.0
            yield idx, s, p, known, q, r


def _warm_budget(
    warm: Sequence[tuple[Any, ...]],
    history: Sequence[Sequence[tuple[int, float, int]]],
    final: bool,
) -> tuple[int, int]:
    mean = sum(x[2] for x in warm)
    var = sum(x[2] * (1.0 - x[2]) for x in warm)
    upper = min(len(warm), ceil(mean + sqrt(var)))
    shock = 0.0
    for paid in history:
        net = sum(bit * ((s == 0) - (s == 1)) for s, _, bit in paid)
        shock = max(0.75 * shock, float(net))
    reserve = 0 if final else 1 + ceil(shock)
    return upper, reserve


def delayed_skip_plan(
    mode: str,
    items: Sequence[tuple[Any, ...]],
    n: int,
    c: int,
    a_old: int,
    b_old: int,
    peak: Sequence[int],
    t: int,
    T: int,
    history: Sequence[Sequence[tuple[int, float, int]]],
) -> set[tuple[int, int]]:
    """Delayed-feedback omission plan under Contract I / I-strict."""
    assert mode in ("delay_strict1", "delay_partial")
    if t >= T - 1:
        return {x[0] for x in items}
    warm = [x for x in items if x[1] == 0]
    cold = [x for x in items if x[1] == 1]
    gap = c - n
    final = t == T - 2
    if not a_old and gap >= len(warm):
        return {x[0] for x in cold}
    if final and not b_old and -gap >= len(cold):
        return {x[0] for x in warm}
    if mode == "delay_strict1" or a_old:
        return set()
    if t == 0:
        if not all(x[3] for x in cold):
            return set()
        mu = var = 0.0
        order = sorted(cold, key=lambda x: (-x[2], x[0]))
        target = len(warm) - gap + int(not final)
        for j, x in enumerate(order, 1):
            mu += x[2]
            var += x[2] * (1.0 - x[2])
            if mu - 3.0 * sqrt(var) >= target:
                return {y[0] for y in order[j:]}
        return set()
    upper, reserve = _warm_budget(warm, history, final)
    left = gap - upper - reserve
    if left < 0:
        return set()
    order = sorted(cold, key=lambda x: (x[2], x[0]))
    skip: set[tuple[int, int]] = set()
    for j in range(0, len(order), 4):
        group = order[j : j + 4]
        charge = sum(x[2] for x in group)
        if charge > left:
            break
        left -= charge
        skip.update(x[0] for x in group)
    return skip


def simulate_s2(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]],
    receipt: Callable[[tuple[int, int]], int],
    mode: str = "pool64",
    rule: str = "S",
    cap: str = "I",
    prior: int | None = None,
    monitor: Callable[[str, int, Any], None] | None = None,
    tier: str = "bern",
    cushion: str = "base",
    **settings: Any,
) -> tuple[list[dict[str, Any]], list[tuple[tuple[int, int], ...]], dict[tuple[int, int], Any]]:
    """Run Guarded S2 (`prev_S2_obs`) or delayed/ablated variants (Section 4.1)."""
    assert tier in ("off", "bern", "z3") and cushion in ("base", "smooth")
    cfg = DEFAULT_S2_CONFIG | settings
    assert rule in ("A", "B", "C", "AB", "S", "delay_strict1", "delay_partial")
    split = rule in ("A", "AB", "S")
    reserve = rule in ("B", "AB", "S")
    pad = rule in ("C", "S")
    lag = rule.startswith("delay")

    T = len(trace)
    n, c = 8, 0
    w = [0, 0, 0]
    obs = 10**9
    adviser = IsotonicAdviser(mode)
    pending: dict[tuple[int, int], tuple[Any, ...]] = {}
    hp: list[list[Any]] = [[], [], []]
    scores: dict[tuple[int, int], tuple[Any, ...]] = {}
    peak = [0, 0]
    received: dict[tuple[int, int], int] = {}
    high = [0, 0]
    history: list[list[tuple[int, float, int]]] = []
    steps: list[dict[str, Any]] = []
    bills: list[tuple[tuple[int, int], ...]] = []
    failure = False

    def pay(key: tuple[int, int]) -> None:
        nonlocal n, c
        x = pending.pop(key)
        s = x[1]
        w[s] -= 1
        paid.append(key)
        bit = int(receipt(key))
        assert bit in (0, 1)
        adviser.update(s, x[4], bit)
        n += bit * int(s != 1)
        c += bit * int(s != 0)
        if s != 2:
            origin_key = (key[0], s)
            received[origin_key] = received.get(origin_key, 0) + bit
            high[s] = max(high[s], received[origin_key])
        if key[0] == t:
            arrivals.append((s, x[2], bit))

    def pick(h_val: int) -> tuple[int, int]:
        flag = relevant_classes(n, c, h_val, *w)
        side = int(n > c or (n == c and w[1] < w[0]))
        opts = []
        for s in (side, 2):
            if w[s] and flag[s]:
                while hp[s][0][-1] not in pending:
                    heapq.heappop(hp[s])
                key = hp[s][0]
                opts.append((key[0], -int(s == 2 and max(n, c) < h_val), *key[1:]))
        return min(opts)[-1]

    def fixed() -> bool:
        return min(n, c, h) == min(n + w[0] + w[2], c + w[1] + w[2], h)

    def rem() -> int:
        return limit - len(paid)

    def depth0() -> int:
        return single_release_depth(n, c, n + c + sum(w) + 1, *w)

    def gap() -> int:
        return c - n if trig == 0 else n - c

    def qkey(x: tuple[Any, ...]) -> tuple[float, tuple[int, int]]:
        return (-x[2], x[0])

    def original_guard(j: int) -> int:
        return (high[j] + cfg["extra"]) if pad and (new[j] or (peak[j] and t < T - 2)) else 0

    def groups() -> list[list[tuple[Any, ...]]]:
        return [[x for x in pending.values() if x[1] == j and x[0][0] < t] for j in range(3)]

    def l_need() -> tuple[tuple[bool, bool, bool], int]:
        a, b, _d = w
        eff = list(w)
        for s in (0, 1):
            if w[s] and w[s] <= rem():
                probs = [x[2] for x in new[s]]
                eff[s] -= max(
                    0,
                    len(probs)
                    - max(1, ceil(sum(probs) + 2.0 * sqrt(sum(x * (1.0 - x) for x in probs)))),
                )
        f = (n < c + eff[1] + original_guard(1), c < n + eff[0] + original_guard(0), True)
        need = max(0, sum(i * int(k_flag) for i, k_flag in zip(w, f)) - floor_val)
        if eff[0] < a and not f[1] and c < n + a + original_guard(0):
            need = max(need, a)
        if eff[1] < b and not f[0] and n < c + b + original_guard(1):
            need = max(need, b)
        return f, need

    def old_l() -> None:
        g = groups()
        for j, block in enumerate(g):
            asc = (j == 0 and c >= n) or (j == 1 and n > c)
            block.sort(key=lambda x: (-x[2] if asc else x[2], x[0]), reverse=True)
        while rem():
            mask, need = l_need()
            if not need:
                break
            s0 = int(n > c or (n == c and w[0] > w[1]))

            def utility(x: tuple[Any, ...]) -> tuple[Any, ...]:
                i_key, j, p = x[:3]
                aa, bb, dd = [k_cnt - int(l_idx == j) for l_idx, k_cnt in enumerate(w)]

                def after(z: int) -> int:
                    nn = n + z * int(j != 1)
                    cc = c + z * int(j != 0)
                    return aa * int(nn < cc + bb) + bb * int(cc < nn + aa) + dd

                loss = after(0) + p * (after(1) - after(0))
                opp = (1.0 - p if j == 0 else p if j == 1 else 0.0) * w[1] / max(1, n + w[0] - c)
                sym = (1.0 - p if j == 1 else p if j == 0 else 0.0) * w[0] / max(1, c + w[1] - n)
                return loss, -opp - sym, j != s0, -p, i_key

            cand = [x for j in (s0, 1 - s0, 2) if mask[j] and g[j] for x in (g[j][0], g[j][-1])]
            if not cand:
                break
            chosen_key = min(map(utility, cand))[-1]
            j_idx = pending[chosen_key][1]
            g[j_idx].pop(0 if g[j_idx][0][0] == chosen_key else -1)
            pay(chosen_key)

    def plan() -> list[tuple[int, int]]:
        nonlocal probe, short, requested, spent, oldpad, margin, guard_val
        nonlocal trigger_old, probe_lcb, miss, room0
        nonlocal guard_base, guard_cut, record_high, high_probe, probe_k
        nonlocal probe_mean, probe_var, probe_known, probe_target, probe_exposure, probe_attempt
        if lag:
            skip = delayed_skip_plan(
                rule, batch, n, c, w[0] - len(new[0]), w[1] - len(new[1]), peak, t, T, history
            )
            return [x[0] for x in batch if x[0] not in skip]
        if not reserve:
            old_l()
        if not reserve and not split:
            flags, need = l_need()
            j = int(n > c or (n == c and w[0] > w[1]))
            order = sorted(
                (x for x in batch if flags[x[1]]),
                key=lambda x: (x[1] != j, x[1] != 2, -x[2], x[0]),
            )
            short = max(0, need - rem())
            return [x[0] for x in order[: min(need, rem())]]

        pool_side = 1 - trig
        g = groups()
        dkeep = min(cfg["dgoal"], len(new[2])) if split else 0
        mandatory = new[trig] + new[2][: len(new[2]) - dkeep]
        if reserve:
            for x in sorted(g[trig], key=lambda x: (x[2], x[0])):
                if not rem():
                    break
                pay(x[0])
                trigger_old += 1
            requested = len(mandatory)
            room0 = rem()
            for x in sorted(g[2], key=qkey):
                if rem() <= requested:
                    break
                pay(x[0])
            record_high = high[trig]
            guard_base = original_guard(trig) if w[pool_side] > floor_val else 0
            guard_cut = int(
                rule == "S"
                and cushion == "smooth"
                and guard_base > 0
                and record_high > 0
                and not new[trig]
                and w[trig] == 0
            )
            guard_val = guard_base - guard_cut
            old_need = max(0, w[trig] - len(new[trig]))
            for x in sorted(g[pool_side], key=qkey):
                if rem() <= requested:
                    break
                if split:
                    if gap() >= old_need + guard_val:
                        break
                elif not l_need()[1]:
                    break
                pay(x[0])
                oldpad += 1
            spent = room0 - rem()
            assert spent <= max(0, room0 - requested)

        tail = new[pool_side]
        if not split:
            flags, need = l_need()
            take = max(0, need - len(mandatory)) if flags[pool_side] else 0
        else:
            prior_active = w[trig] - len(new[trig])
            margin = gap() - prior_active
            debt = w[pool_side] - len(tail) + max(0, w[2] - len(new[2])) + dkeep + prior_active
            allowed = max(0, floor_val - debt)
            take = max(0, len(tail) - allowed)
            if margin >= len(new[trig]) + guard_val or (
                margin >= guard_val and margin >= 0 and not failure
            ):
                take = 0
            elif not failure and tail and debt <= shock:
                probe_attempt = 1
                probe_target = len(new[trig]) - margin + guard_val + cfg["delta"]
                mu = var = 0.0
                curve = adviser.curve(pool_side)
                known_prefix = True
                for k_cnt, x in enumerate(tail, 1):
                    p_val = x[2] if x[3] else curve[int(x[4] * 8)]
                    mu += p_val
                    var += p_val * (1.0 - p_val)
                    probe_lcb = mu - cfg["z"] * sqrt(var)
                    known_prefix = known_prefix and x[3]
                    width = debt + len(tail) - k_cnt
                    low_ok = probe_lcb >= probe_target and width <= shock
                    eligible = rule == "S" and tier != "off" and known_prefix and width > shock
                    lcb = bernstein_lcb(mu, var, tier) if eligible else -float("inf")
                    if low_ok or lcb >= probe_target:
                        if k_cnt < take and len(mandatory) + k_cnt <= rem():
                            take = k_cnt
                            probe = 1
                            high_probe = int(not low_ok)
                            if high_probe:
                                probe_lcb = lcb
                            probe_k = k_cnt
                            probe_mean = mu
                            probe_var = var
                            probe_known = int(known_prefix)
                            probe_exposure = width
                        break

        chosen_items = (mandatory + tail[:take])[: rem()]
        short = max(0, len(mandatory) + take - rem())
        miss = max(0, len(mandatory) - rem())
        if reserve:
            assert miss == max(0, requested - room0)
        return [x[0] for x in chosen_items]

    for t, (h, B, raw) in enumerate(trace):
        limit = B if cap == "B" else len(raw) if cap == "I" else 10**9
        obs = min(obs, limit)
        if prior is not None:
            assert prior <= limit
        shock = prior if prior is not None else int(cfg["ratio"] * obs)
        floor_val = (
            min(cfg["active"], obs)
            if split
            else prior
            if prior is not None
            else max(0, int(obs - 2.5 * sqrt(obs)))
        )
        paid: list[tuple[int, int]] = []
        arrivals: list[tuple[int, float, int]] = []
        start = tuple(w)
        initial = (n, c)
        dinf = depth0()
        dep = single_release_depth(n, c, h, *w)
        if not lag:
            while not fixed() and rem():
                pay(pick(h))
        k = min(n, c, h)
        stop = not fixed()
        r = len(paid)
        state1 = (n, c, *w)
        d1 = depth0()
        if monitor:
            monitor("decision", t, tuple(paid))

        probe = short = requested = spent = oldpad = margin = guard_val = 0
        trigger_old = miss = room0 = guard_base = guard_cut = record_high = 0
        high_probe = probe_k = probe_known = probe_target = probe_exposure = 0
        probe_attempt = trig_count = trig_success = 0
        probe_lcb = probe_mean = probe_var = 0.0
        trig = -1
        chosen: list[tuple[int, int]] = []
        state2 = state1

        if not stop:
            n -= k
            c -= k
            state2 = (n, c, *w)
            if t < T - 1:
                batch = list(adviser.birth(raw))
                new: list[list[tuple[Any, ...]]] = [[], [], []]
                for x in batch:
                    idx, s, p_val = x[:3]
                    assert idx not in scores and idx[0] == t
                    w[s] += 1
                    pending[idx] = scores[idx] = x
                    new[s].append(x)
                    heapq.heappush(hp[s], (-int(p_val >= 0.5), -p_val, len(scores), idx))
                for g_list in new:
                    g_list.sort(key=qkey)
                trig = int(w[0] > w[1] or (w[0] == w[1] and n > c))
                trig_count = len(new[trig])
                chosen = plan()
                state2 = (n, c, *w)
                assert len(chosen) <= rem() and len(set(chosen)) == len(chosen)
                if monitor:
                    monitor("commit", t, (tuple(paid), tuple(chosen), tuple(x[2] for x in batch)))
                for idx in chosen:
                    pay(idx)
                trig_success = sum(bit for s, _, bit in arrivals if s == trig)
                peak = [max(pk, len(new[j])) for j, pk in enumerate(peak)]
                history.append(arrivals)
                failure = bool(probe and gap() < w[trig] and w[1 - trig])
                if probe:
                    assert probe_exposure == sum(w) and not miss and probe_lcb >= probe_target
                    assert (probe_exposure > shock) == bool(high_probe)
                    if high_probe:
                        assert probe_known and tier != "off"

        assert min(n, c, *w, rem()) >= 0
        bills.append(tuple(paid))
        row = {
            "step": t,
            "h": h,
            "B": B,
            "I": len(raw),
            "limit": limit,
            "k": -1 if stop else k,
            "n": initial[0],
            "c": initial[1],
            "a": start[0],
            "b": start[1],
            "d": start[2],
            "depth": dep,
            "Rinf": dinf,
            "old_needed": r,
            "cost": len(paid),
            "old_paid": len(paid) - len(chosen),
            "pending": sum(w),
            "floor": floor_val,
            "shock": shock,
            "trig": trig,
            "trigger_old": trigger_old,
            "reserve": requested,
            "room": room0,
            "spent": spent,
            "pad_paid": oldpad,
            "guard": guard_val,
            "margin": margin,
            "probe": probe,
            "probe_lcb": probe_lcb,
            "failed": int(failure and probe),
            "unfunded": miss,
            "short": short,
            "aborted": int(stop),
            "probe_attempt": probe_attempt,
            "high_probe": high_probe,
            "low_probe": probe - high_probe,
            "fallback": int(probe and not high_probe and tier != "off"),
            "probe_k": probe_k,
            "probe_mean": probe_mean,
            "probe_var": probe_var,
            "probe_known": probe_known,
            "probe_target": probe_target,
            "probe_exposure": probe_exposure,
            "probe_excess": max(0, probe_exposure - shock),
            "guard_base": guard_base,
            "guard_cut": guard_cut,
            "record_high": record_high,
            "trig_count": trig_count,
            "trig_success": trig_success,
            "after_decision": d1,
            "before_batch": single_release_depth(*state2[:2], sum(state2) + 1, *state2[2:]),
            "after_batch": depth0(),
            "pay_sha": hash_arrays(_pair_array(paid)),
        }
        for name_prefix, state in (("dec", state1), ("pre", state2)):
            for letter, val in zip("ncabd", state):
                row[f"{name_prefix}_{letter}"] = val
        steps.append(row)
        if stop:
            break
    return steps, bills, scores


def simulate_query_policy(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]],
    receipt: Callable[[tuple[int, int]], int],
    policy: str,
    seed: int = 0,
    monitor: Callable[[str, int, Any], None] | None = None,
    cap: str | None = "I",
) -> tuple[list[dict[str, Any]], list[tuple[tuple[int, int], ...]], dict[tuple[int, int], Any]]:
    """Run LA-Query, guarded/lazy variance (`cbm_query`/`cbm_lazy`), or `rand_hedge`."""
    cbm = policy in ("cbm_query", "cbm_lazy")
    randomized = policy == "rand_hedge"
    lazy = policy == "cbm_lazy" or cap is None
    assert cbm or randomized or policy in LA_WEIGHTS, f"Unknown query policy: {policy}"
    weight = LA_WEIGHTS.get(policy, 0.0 if randomized else 1.0)
    rng = Random(seed)
    rank: dict[tuple[int, int], tuple[float, float]] = {}

    cfg = DEFAULT_S2_CONFIG
    tier = "bern"
    cushion = "base"
    rule = "S"
    split = reserve = pad = True
    mode = "pool64"
    T = len(trace)
    n, c = 8, 0
    w = [0, 0, 0]
    obs = 10**9
    adviser = IsotonicAdviser(mode)
    pending: dict[tuple[int, int], tuple[Any, ...]] = {}
    hp: list[list[Any]] = [[], [], []]
    scores: dict[tuple[int, int], tuple[Any, ...]] = {}
    peak = [0, 0]
    received: dict[tuple[int, int], int] = {}
    high = [0, 0]
    history: list[list[tuple[int, float, int]]] = []
    steps: list[dict[str, Any]] = []
    bills: list[tuple[tuple[int, int], ...]] = []
    failure = False

    def keys(x: tuple[Any, ...]) -> tuple[float, float]:
        idx, _s, p_val, _known, _q, frac = x
        if randomized:
            z = rng.random()
            return -z, -z
        if cbm:
            return -p_val * (1.0 - p_val), -p_val * (1.0 - p_val)
        age = 1.0 - (idx[0] + frac) / T
        return -(weight * p_val + (1.0 - weight) * age), -(
            weight * (1.0 - p_val) + (1.0 - weight) * age
        )

    def qkey(x: tuple[Any, ...]) -> tuple[float, tuple[int, int]]:
        return (rank[x[0]][0], x[0])

    def trigger_key(x: tuple[Any, ...]) -> tuple[float, tuple[int, int]]:
        return (x[2] if policy == "la_query_100" else rank[x[0]][1], x[0])

    def pay(key: tuple[int, int]) -> None:
        nonlocal n, c
        x = pending.pop(key)
        s = x[1]
        w[s] -= 1
        paid.append(key)
        bit = int(receipt(key))
        assert bit in (0, 1)
        adviser.update(s, x[4], bit)
        n += bit * int(s != 1)
        c += bit * int(s != 0)
        if s != 2:
            origin_key = (key[0], s)
            received[origin_key] = received.get(origin_key, 0) + bit
            high[s] = max(high[s], received[origin_key])
        if key[0] == t:
            arrivals.append((s, x[2], bit))

    def pick(h_val: int) -> tuple[int, int]:
        flag = relevant_classes(n, c, h_val, *w)
        side = int(n > c or (n == c and w[1] < w[0]))
        opts = []
        for s in (side, 2):
            if w[s] and flag[s]:
                while hp[s][0][-1] not in pending:
                    heapq.heappop(hp[s])
                key = hp[s][0]
                opts.append((key[0], -int(s == 2 and max(n, c) < h_val), *key[1:]))
        return min(opts)[-1]

    def fixed() -> bool:
        return min(n, c, h) == min(n + w[0] + w[2], c + w[1] + w[2], h)

    def rem() -> int:
        return limit - len(paid)

    def depth0() -> int:
        return single_release_depth(n, c, n + c + sum(w) + 1, *w)

    def gap() -> int:
        return c - n if trig == 0 else n - c

    def original_guard(j: int) -> int:
        return (high[j] + cfg["extra"]) if pad and (new[j] or (peak[j] and t < T - 2)) else 0

    def groups() -> list[list[tuple[Any, ...]]]:
        return [[x for x in pending.values() if x[1] == j and x[0][0] < t] for j in range(3)]

    def plan() -> list[tuple[int, int]]:
        nonlocal probe, short, requested, spent, oldpad, margin, guard_val
        nonlocal trigger_old, probe_lcb, miss, room0
        nonlocal guard_base, guard_cut, record_high, high_probe, probe_k
        nonlocal probe_mean, probe_var, probe_known, probe_target, probe_exposure, probe_attempt
        if lazy:
            return []
        pool_side = 1 - trig
        g = groups()
        dkeep = min(cfg["dgoal"], len(new[2])) if split else 0
        mandatory = new[trig] + new[2][: len(new[2]) - dkeep]
        if reserve:
            for x in sorted(g[trig], key=trigger_key):
                if not rem():
                    break
                pay(x[0])
                trigger_old += 1
            requested = len(mandatory)
            room0 = rem()
            for x in sorted(g[2], key=qkey):
                if rem() <= requested:
                    break
                pay(x[0])
            record_high = high[trig]
            guard_base = original_guard(trig) if w[pool_side] > floor_val else 0
            guard_cut = int(
                rule == "S"
                and cushion == "smooth"
                and guard_base > 0
                and record_high > 0
                and not new[trig]
                and w[trig] == 0
            )
            guard_val = guard_base - guard_cut
            old_need = max(0, w[trig] - len(new[trig]))
            for x in sorted(g[pool_side], key=qkey):
                if rem() <= requested:
                    break
                if gap() >= old_need + guard_val:
                    break
                pay(x[0])
                oldpad += 1
            spent = room0 - rem()
            assert spent <= max(0, room0 - requested)

        tail = new[pool_side]
        prior_active = w[trig] - len(new[trig])
        margin = gap() - prior_active
        debt = w[pool_side] - len(tail) + max(0, w[2] - len(new[2])) + dkeep + prior_active
        allowed = max(0, floor_val - debt)
        take = max(0, len(tail) - allowed)
        if margin >= len(new[trig]) + guard_val or (
            margin >= guard_val and margin >= 0 and not failure
        ):
            take = 0
        elif weight and not failure and tail and debt <= shock:
            probe_attempt = 1
            probe_target = len(new[trig]) - margin + guard_val + cfg["delta"]
            mu = var = 0.0
            curve = adviser.curve(pool_side)
            known_prefix = True
            for k_cnt, x in enumerate(tail, 1):
                p_val = weight * (x[2] if x[3] else curve[int(x[4] * 8)])
                mu += p_val
                var += p_val * (1.0 - p_val)
                probe_lcb = mu - cfg["z"] * sqrt(var)
                known_prefix = known_prefix and x[3]
                width = debt + len(tail) - k_cnt
                low_ok = probe_lcb >= probe_target and width <= shock
                eligible = rule == "S" and tier != "off" and known_prefix and width > shock
                lcb = bernstein_lcb(mu, var, tier) if eligible else -float("inf")
                if low_ok or lcb >= probe_target:
                    if k_cnt < take and len(mandatory) + k_cnt <= rem():
                        take = k_cnt
                        probe = 1
                        high_probe = int(not low_ok)
                        if high_probe:
                            probe_lcb = lcb
                        probe_k = k_cnt
                        probe_mean = mu
                        probe_var = var
                        probe_known = int(known_prefix)
                        probe_exposure = width
                    break

        chosen_items = (mandatory + tail[:take])[: rem()]
        short = max(0, len(mandatory) + take - rem())
        miss = max(0, len(mandatory) - rem())
        assert miss == max(0, requested - room0)
        return [x[0] for x in chosen_items]

    for t, (h, B, raw) in enumerate(trace):
        limit = len(raw) if cap == "I" else B if cap == "B" else 10**9
        obs = min(obs, limit)
        shock = int(cfg["ratio"] * obs)
        floor_val = min(cfg["active"], obs)
        paid: list[tuple[int, int]] = []
        arrivals: list[tuple[int, float, int]] = []
        start = tuple(w)
        initial = (n, c)
        dinf = depth0()
        dep = single_release_depth(n, c, h, *w)
        while not fixed() and rem():
            pay(pick(h))
        k = min(n, c, h)
        stop = not fixed()
        r = len(paid)
        state1 = (n, c, *w)
        d1 = depth0()
        if monitor:
            monitor("decision", t, tuple(paid))

        probe = short = requested = spent = oldpad = margin = guard_val = 0
        trigger_old = miss = room0 = guard_base = guard_cut = record_high = 0
        high_probe = probe_k = probe_known = probe_target = probe_exposure = 0
        probe_attempt = trig_count = trig_success = 0
        probe_lcb = probe_mean = probe_var = 0.0
        trig = -1
        chosen: list[tuple[int, int]] = []
        state2 = state1

        if not stop:
            n -= k
            c -= k
            state2 = (n, c, *w)
            if t < T - 1:
                if weight:
                    batch = list(adviser.birth(raw))
                else:
                    batch = [
                        (idx, s, 0.0, False, 0.5, (j + 0.5) / len(raw))
                        for j, (idx, s, _, _) in enumerate(raw)
                    ]
                new: list[list[tuple[Any, ...]]] = [[], [], []]
                for x in batch:
                    idx, s, p_val = x[:3]
                    assert idx not in scores and idx[0] == t
                    w[s] += 1
                    pending[idx] = scores[idx] = x
                    new[s].append(x)
                    rank[idx] = keys(x)
                    heap_key = (
                        (-int(p_val >= 0.5), -p_val)
                        if policy == "la_query_100"
                        else (rank[idx][0], 0.0)
                    )
                    heapq.heappush(hp[s], (*heap_key, len(scores), idx))
                for g_list in new:
                    g_list.sort(key=qkey)
                trig = int(w[0] > w[1] or (w[0] == w[1] and n > c))
                trig_count = len(new[trig])
                chosen = plan()
                state2 = (n, c, *w)
                assert len(chosen) <= rem() and len(set(chosen)) == len(chosen)
                if monitor:
                    monitor("commit", t, (tuple(paid), tuple(chosen), tuple(x[2] for x in batch)))
                for idx in chosen:
                    pay(idx)
                trig_success = sum(bit for s, _, bit in arrivals if s == trig)
                peak = [max(pk, len(new[j])) for j, pk in enumerate(peak)]
                history.append(arrivals)
                failure = bool(probe and gap() < w[trig] and w[1 - trig])
                if probe:
                    assert probe_exposure == sum(w) and not miss and probe_lcb >= probe_target
                    assert (probe_exposure > shock) == bool(high_probe)
                    if high_probe:
                        assert probe_known and tier != "off"

        assert min(n, c, *w, rem()) >= 0
        bills.append(tuple(paid))
        row = {
            "step": t,
            "h": h,
            "B": B,
            "I": len(raw),
            "limit": limit,
            "k": -1 if stop else k,
            "n": initial[0],
            "c": initial[1],
            "a": start[0],
            "b": start[1],
            "d": start[2],
            "depth": dep,
            "Rinf": dinf,
            "old_needed": r,
            "cost": len(paid),
            "old_paid": len(paid) - len(chosen),
            "pending": sum(w),
            "floor": floor_val,
            "shock": shock,
            "trig": trig,
            "trigger_old": trigger_old,
            "reserve": requested,
            "room": room0,
            "spent": spent,
            "pad_paid": oldpad,
            "guard": guard_val,
            "margin": margin,
            "probe": probe,
            "probe_lcb": probe_lcb,
            "failed": int(failure and probe),
            "unfunded": miss,
            "short": short,
            "aborted": int(stop),
            "probe_attempt": probe_attempt,
            "high_probe": high_probe,
            "low_probe": probe - high_probe,
            "fallback": int(probe and not high_probe and tier != "off"),
            "probe_k": probe_k,
            "probe_mean": probe_mean,
            "probe_var": probe_var,
            "probe_known": probe_known,
            "probe_target": probe_target,
            "probe_exposure": probe_exposure,
            "probe_excess": max(0, probe_exposure - shock),
            "guard_base": guard_base,
            "guard_cut": guard_cut,
            "record_high": record_high,
            "trig_count": trig_count,
            "trig_success": trig_success,
            "after_decision": d1,
            "before_batch": single_release_depth(*state2[:2], sum(state2) + 1, *state2[2:]),
            "after_batch": depth0(),
            "pay_sha": hash_arrays(_pair_array(paid)),
        }
        for name_prefix, state in (("dec", state1), ("pre", state2)):
            for letter, val in zip("ncabd", state):
                row[f"{name_prefix}_{letter}"] = val
        steps.append(row)
        if stop:
            break
    return steps, bills, scores


def _prevent_legacy(
    kind: str,
    n: int,
    c: int,
    width: Sequence[int],
    peak: Sequence[int],
    floor_val: int,
) -> tuple[list[bool], int]:
    a, b, d = width
    if kind == "U":
        return [True, True, True], max(0, a + b + d - floor_val)
    na, cb = n + a, c + b
    harmless_n = n >= cb + 2 * max(b, peak[1], 1)
    harmless_c = c >= na + 2 * max(a, peak[0], 1)
    mask = [not harmless_n, not harmless_c, True]
    active = sum(int(x) * y for x, y in zip(mask, width))
    return mask, max(0, active - floor_val)


def simulate_prev_l(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]],
    receipt: Callable[[tuple[int, int]], int],
    mode: str = "pool64",
    rule: str = "L3",
    cap: str | None = "I",
    prior: int | None = None,
    fraction: float = -2.5,
    risk: float = 0.0,
    monitor: Callable[[str, int, Any], None] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[tuple[int, int], ...]], dict[tuple[int, int], Any]]:
    """Run the earlier preventive controller (`prev_L_obs`, Table 2) or `pool64` free mode."""
    T = len(trace)
    n, c = 8, 0
    w = [0, 0, 0]
    peak = [0, 0]
    obs = 10**9
    adviser = IsotonicAdviser(mode)
    pending: dict[tuple[int, int], tuple[Any, ...]] = {}
    heaps: list[list[Any]] = [[], [], []]
    all_scores: dict[tuple[int, int], tuple[Any, ...]] = {}
    steps: list[dict[str, Any]] = []
    bills: list[tuple[tuple[int, int], ...]] = []
    seq = 0

    def next_item(h_val: int) -> tuple[int, int]:
        mask = relevant_classes(n, c, h_val, *w)
        side = int(n > c or (mode != "fifo" and n == c and w[1] < w[0]))
        cand = []
        for s in (side, 2):
            if w[s] and (mode == "fifo" or mask[s]):
                hp = heaps[s]
                while hp[0][-1] not in pending:
                    heapq.heappop(hp)
                key = hp[0]
                cand.append(
                    (key[0], -int(s == 2 and max(n, c) < h_val and mode != "fifo"), *key[1:])
                )
        return min(cand)[-1]

    def pay(idx: tuple[int, int]) -> None:
        nonlocal n, c
        _, s, _p, _k, q, _u = pending.pop(idx)
        w[s] -= 1
        paid.append(idx)
        bit = int(receipt(idx))
        adviser.update(s, q, bit)
        n += bit * int(s != 1)
        c += bit * int(s != 0)

    def same() -> bool:
        return min(n, c, h) == min(n + w[0] + w[2], c + w[1] + w[2], h)

    def target() -> tuple[list[bool], int]:
        if rule == "R":
            return _prevent_legacy("R", n, c, w, peak, floor_val)
        a, b, _d = w
        if rule in ("L2", "L3"):
            for s in (0, 1):
                if w[s] and w[s] <= limit - len(paid):
                    probs = [x[2] for idx, x in pending.items() if idx[0] == t and x[1] == s]
                    amt = max(
                        1, ceil(sum(probs) + 2.0 * sqrt(sum(p * (1.0 - p) for p in probs)))
                    )
                    if s == 0:
                        a -= max(0, len(probs) - amt)
                    else:
                        b -= max(0, len(probs) - amt)
        flags = [n < c + b + guard_vec[1], c < n + a + guard_vec[0], True]
        need = max(0, sum(int(x) * y for x, y in zip(flags, w)) - floor_val)
        if rule in ("L2", "L3"):
            if a < w[0] and not flags[1] and c < n + w[0] + guard_vec[0]:
                need = max(need, w[0])
            if b < w[1] and not flags[0] and n < c + w[1] + guard_vec[1]:
                need = max(need, w[1])
        return flags, need

    def reactive() -> tuple[list[bool], int]:
        nonlocal turns, lever
        mask, need = target()
        if not need:
            return mask, 0
        groups_list: list[list[tuple[Any, ...]]] = [[], [], []]
        for idx, x in pending.items():
            if idx[0] < t and mask[x[1]]:
                groups_list[x[1]].append(x)
        for s, g_list in enumerate(groups_list):
            high_flag = rule in ("L", "L2", "L3") and s != 2 and (
                (s == 0 and c >= n) or (s == 1 and n > c)
            )
            g_list.sort(key=lambda x: (-x[2] if high_flag else x[2], x[0]), reverse=True)
        while need and len(paid) < limit:
            s0 = int(n > c)
            s1 = 1 - s0
            if n == c and w[0] > w[1]:
                s0, s1 = s1, s0
            options = [s for s in (s0, s1, 2) if mask[s] and groups_list[s]]
            if not options:
                break
            s = options[0]
            before = need
            if rule == "L3":

                def utility(x: tuple[Any, ...]) -> tuple[Any, ...]:
                    idx, j, p_val = x[:3]
                    aa, bb, dd = [cnt - int(l_idx == j) for l_idx, cnt in enumerate(w)]

                    def after(z: int) -> int:
                        nn = n + z * int(j != 1)
                        cc = c + z * int(j != 0)
                        return aa * int(nn < cc + bb) + bb * int(cc < nn + aa) + dd

                    loss = after(0) + p_val * (after(1) - after(0))
                    opp = (
                        (1.0 - p_val if j == 0 else p_val if j == 1 else 0.0)
                        * w[1]
                        / max(1, n + w[0] - c)
                    )
                    sym = (
                        (1.0 - p_val if j == 1 else p_val if j == 0 else 0.0)
                        * w[0]
                        / max(1, c + w[1] - n)
                    )
                    return loss, -opp - sym, j != s0, -p_val, idx

                _, _, _, _, chosen_key = min(
                    utility(x) for j in options for x in (groups_list[j][0], groups_list[j][-1])
                )
                s = pending[chosen_key][1]
                groups_list[s].pop(0 if groups_list[s][0][0] == chosen_key else -1)
            else:
                chosen_key = groups_list[s].pop()[0]
            pay(chosen_key)
            turns += int(s == s0)
            mask, need = target()
            lever += max(0, before - need - 1)
        return mask, need

    for t, (h, B, raw) in enumerate(trace):
        limit = B if cap == "B" else len(raw) if cap == "I" else 10**9
        obs = min(obs, limit)
        floor_val = (
            prior
            if prior is not None
            else (
                min(1, obs)
                if fraction == float("inf")
                else int(obs * fraction)
                if fraction >= 0
                else max(0, floor(obs + fraction * sqrt(obs)))
            )
        )
        if rule == "R1":
            floor_val = min(1, obs)
        if prior is not None:
            assert prior <= limit
        start = tuple(w)
        lo = (n, c)
        paid: list[tuple[int, int]] = []
        turns = lever = short = 0
        dinf = single_release_depth(n, c, n + c + sum(w) + 1, *w)
        dep = single_release_depth(n, c, h, *w)
        while not same() and len(paid) < limit:
            pay(next_item(h))
        k = min(n, c, h)
        stop = not same()
        r = len(paid)
        if monitor:
            monitor("decision", t, tuple(paid))
        if not stop:
            n -= k
            c -= k
            if t < T - 1:
                batch = list(adviser.birth(raw))
                m_counts = [sum(x[1] == s for x in batch) for s in range(2)]
                guard_vec = [
                    ceil(risk * max(1, pk, z_cnt)) if t < T - 2 else 0
                    for z_cnt, pk in zip(m_counts, peak)
                ]
                for x in batch:
                    idx, s, p_val, _known, _q, u_frac = x
                    assert idx not in all_scores and idx[0] == t
                    pending[idx] = all_scores[idx] = x
                    w[s] += 1
                    key = (
                        (0, 0, seq, idx)
                        if mode == "fifo"
                        else (
                            -int(p_val >= 0.5),
                            -p_val,
                            u_frac if mode == "rank_quantile" else 0,
                            seq,
                            idx,
                        )
                    )
                    heapq.heappush(heaps[s], key)
                    seq += 1
                chosen: list[tuple[int, int]] = []
                if rule in ("R", "R1", "L", "L2", "L3"):
                    if rule in ("L", "L2", "L3"):
                        flags, need = reactive()
                    else:
                        flags, need = _prevent_legacy("R", n, c, w, peak, floor_val)
                        if need:
                            older = [
                                x for idx, x in pending.items() if idx[0] < t and flags[x[1]]
                            ]
                            older.sort(key=lambda x: (x[1] == 2, -x[2], x[0]))
                            for x in older:
                                if not need or len(paid) >= limit:
                                    break
                                if flags[x[1]]:
                                    pay(x[0])
                                    flags, need = _prevent_legacy("R", n, c, w, peak, floor_val)
                    short = max(0, need - (limit - len(paid)))
                    if need and len(paid) < limit:
                        cand = [x for x in pending.values() if flags[x[1]]]
                        if rule in ("L", "L2", "L3"):
                            trig_side = int(n > c or (n == c and w[0] > w[1]))
                            cand.sort(key=lambda x: (x[1] != trig_side, x[1] != 2, -x[2], x[0]))
                        else:
                            cand.sort(key=lambda x: (x[1] != 2, -x[2], x[0]))
                        chosen = [x[0] for x in cand[: min(need, limit - len(paid))]]
                if monitor:
                    monitor("commit", t, (tuple(paid), tuple(chosen), tuple(x[2] for x in batch)))
                for idx in chosen:
                    pay(idx)
                peak = [max(x, y) for x, y in zip(peak, m_counts)]

        assert len(paid) <= limit and min(n, c, *w) >= 0
        bills.append(tuple(paid))
        steps.append(
            {
                "step": t,
                "h": h,
                "B": B,
                "I": len(raw),
                "k": -1 if stop else k,
                "n": lo[0],
                "c": lo[1],
                "a": start[0],
                "b": start[1],
                "d": start[2],
                "depth": dep,
                "Rinf": dinf,
                "old_needed": r,
                "cost": len(paid),
                "old_paid": sum(idx[0] < t for idx in paid),
                "pending": sum(w),
                "floor": floor_val if cap else -1,
                "trigger_paid": turns,
                "extra_deactivated": lever,
                "short": short,
                "aborted": int(stop),
                "pay_sha": hash_arrays(_pair_array(paid)),
            }
        )
        if stop:
            break
    return steps, bills, all_scores


def simulate_legacy_certificate(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]],
    outcomes: Mapping[tuple[int, int], int],
    policy: str,
    cap: str | None = None,
    prior: int | None = None,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[tuple[int, int], ...]]]:
    """Run FIFO/U/R/delayed reference certification baselines."""
    T = len(trace)
    n, c = 8, 0
    width = [0, 0, 0]
    peak = [0, 0]
    obs = 10**9
    pool: dict[tuple[int, int], tuple[Any, ...]] = {}
    heaps: list[list[Any]] = [[], [], []]
    details: list[dict[str, Any]] = []
    bills: list[tuple[tuple[int, int], ...]] = []
    seq = 0
    rng = Random(seed)
    order = (
        "pred"
        if policy.startswith("prev_") or policy == "lazy_free_pred"
        else "fifo"
        if policy.endswith("fifo")
        else "rel"
    )
    if seed is not None:
        order = "pred" if _LEGACY_HEDGE_SEEDS.index(seed) % 2 == 0 else "uniform"

    def add(item: tuple[Any, ...]) -> None:
        nonlocal seq
        idx, s, p_val, _known = item
        assert idx not in pool
        key = (
            (-int(p_val >= 0.5), -p_val, seq)
            if order == "pred"
            else (rng.random(), *idx)
            if order == "uniform"
            else (seq, *idx)
        )
        pool[idx] = item
        heapq.heappush(heaps[s], (key, idx))
        width[s] += 1
        seq += 1

    def buy(idx: tuple[int, int]) -> None:
        nonlocal n, c
        item = pool.pop(idx)
        s = item[1]
        width[s] -= 1
        paid.append(idx)
        bit = int(outcomes[idx])
        n += int(s != 1) * bit
        c += int(s != 0) * bit

    def next_bit(h_val: int) -> tuple[int, int]:
        mask = relevant_classes(n, c, h_val, *width)
        if order == "fifo":
            mask = (n <= c, c < n, True)
        if order in ("rel", "pred"):
            side = int((n == c and width[1] < width[0]) or n > c)
            if order == "rel":
                side = int(n > c)
            mask = (mask[0] and side == 0, mask[1] and side == 1, mask[2])
        choices = []
        for s in range(3):
            if mask[s] and width[s]:
                queue = heaps[s]
                while queue[0][1] not in pool:
                    heapq.heappop(queue)
                k_val, idx = queue[0]
                if order == "pred":
                    k_val = (k_val[0], -int(s == 2 and max(n, c) < h_val), *k_val[1:])
                choices.append((k_val, idx))
        return min(choices)[1]

    def same(h_val: int) -> bool:
        return min(n, c, h_val) == min(h_val, n + width[0] + width[2], c + width[1] + width[2])

    for t, (h, B, items) in enumerate(trace):
        q = len(items)
        limit = B if cap == "B" else q if cap == "I" else 10**8
        obs = min(obs, limit)
        floor_val = obs if prior is None else prior
        paid: list[tuple[int, int]] = []
        r0 = single_release_depth(n, c, h, *width)
        start = sum(width)
        delayed = policy == "delayed_bidir"
        if not delayed:
            while not same(h) and len(paid) < limit:
                buy(next_bit(h))
        r = len(paid)
        extra_old = 0
        stop = not same(h)
        k = min(n, c, h)
        short = 0
        if not stop:
            n -= k
            c -= k
            if t < T - 1:
                m_counts = [sum(x[1] == s for x in items) for s in range(2)]
                skip: set[tuple[int, int]] = set()
                if delayed:
                    u_items = [x for x in items if x[1] == 0]
                    v_items = [x for x in items if x[1] == 1]
                    rem_steps = T - 1 - t
                    if rem_steps > 0:
                        reserve_m = max(len(u_items), peak[0]) + int(rem_steps > 1)
                        if not width[0] and c >= n + reserve_m:
                            skip.update(x[0] for x in v_items)
                        elif t == 0 and all(x[3] for x in v_items):
                            mu = var = 0.0
                            ordered_v = sorted(v_items, key=lambda x: (-x[2], x[0]))
                            for i_idx, x in enumerate(ordered_v):
                                mu += x[2]
                                var += x[2] * (1.0 - x[2])
                                if mu - 3.0 * sqrt(var) >= n - c + reserve_m:
                                    skip.update(y[0] for y in ordered_v[i_idx + 1 :])
                                    break
                        if (
                            not width[1]
                            and n > c
                            and n >= c + len(v_items) + (rem_steps - 1) * max(len(v_items), peak[1], 1)
                        ):
                            skip.update(x[0] for x in u_items)
                for item in items:
                    add(item)
                chosen: list[tuple[int, int]] = []
                if delayed:
                    chosen = [x[0] for x in items if x[0] not in skip]
                if policy.startswith("prev_"):
                    kind = policy.split("_")[1]
                    if kind == "R" and prior is None:
                        floor_val = min(1, obs)
                    active, need = _prevent_legacy(kind, n, c, width, peak, floor_val)
                    if kind == "R" and need and len(paid) < limit:
                        old_items = [x for x in pool.values() if x[0][0] < t and active[x[1]]]
                        old_items.sort(key=lambda x: (x[1] == 2, -x[2], x[0]))
                        for x in old_items:
                            if not need or len(paid) >= limit:
                                break
                            if active[x[1]]:
                                buy(x[0])
                                active, need = _prevent_legacy(kind, n, c, width, peak, floor_val)
                    short = max(0, need - (limit - len(paid)))
                    candidates = [x for x in pool.values() if active[x[1]]]
                    candidates.sort(key=lambda x: (x[1] != 2, -x[2], x[0]))
                    chosen = [x[0] for x in candidates[: min(need, limit - len(paid))]]
                extra_old = len(paid) - r
                for idx in chosen:
                    buy(idx)
                if policy == "prev_U_prior":
                    assert sum(width) <= floor_val and short == 0
                peak = [max(x, y) for x, y in zip(peak, m_counts)]
        assert len(paid) <= limit and min(n, c, *width) >= 0
        bills.append(tuple(paid))
        details.append(
            {
                "step": t,
                "B": B,
                "I": q,
                "h": h,
                "k": k if not stop else -1,
                "before": start,
                "depth": r0,
                "old_needed": r,
                "reactive": extra_old,
                "old_paid": sum(s < t for s, _ in paid),
                "cost": len(paid),
                "pending": sum(width),
                "short": short,
                "aborted": int(stop),
                "floor": floor_val if policy.startswith("prev") else -1,
                "pay_sha": hash_arrays(_pair_array(paid)),
            }
        )
        if stop:
            break
    return details, bills


def execute_causal_stream(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]],
    outcomes: Mapping[tuple[int, int], int],
    policy: str,
    cap: str | None = "I",
    seed: int = 0,
    blocked: bool = True,
    stop_after: int | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[tuple[int, int], ...]], list[list[Any]]]:
    """Execute a certificate policy behind a sequential access iterator (Appendix S6)."""
    total = len(trace)
    advanced = -1
    ledger: list[tuple[int, int]] = []
    stages: list[list[Any]] = []
    announced: tuple[tuple[int, int], ...] = ()
    debit = 0
    fixed_before = 0

    class SequentialStream:
        def __len__(self) -> int:
            return total

        def __iter__(self) -> Iterator[Any]:
            nonlocal advanced, debit, announced, fixed_before
            visible = [(0, 0, ())] * total if blocked else list(trace)
            for t in range(total):
                if t:
                    assert len(stages) == t and stages[-1][1] is not None
                    assert announced == tuple(ledger[debit:])
                if stop_after is not None and t == stop_after:
                    break
                advanced = t
                announced = ()
                fixed_before = len(ledger)
                if blocked:
                    assert visible[t] == (0, 0, ())
                    visible[t] = trace[t]
                yield visible[t]

    def receipt(idx: tuple[int, int]) -> int:
        assert idx[0] <= advanced
        if idx[0] == advanced:
            assert len(stages) == advanced + 1 and stages[-1][1] is not None
            assert idx == announced[len(ledger) - debit]
        else:
            assert len(stages) == advanced or stages[-1][1] is None
        ledger.append(idx)
        return int(outcomes[idx])

    def monitor(kind: str, t: int, value: Any) -> None:
        nonlocal debit, announced
        assert t == advanced
        if kind == "decision":
            assert len(stages) == t and value == tuple(ledger[fixed_before:])
            stages.append([value, None])
        else:
            assert kind == "commit" and len(stages) == t + 1 and stages[-1][1] is None
            oldkeys, announced, _ = value
            assert oldkeys == tuple(ledger[fixed_before:])
            assert all(i[0] < t for i in oldkeys) and all(i[0] == t for i in announced)
            debit = len(ledger)
            stages[-1][1] = value

    stream: Any = SequentialStream()
    if policy == "prev_S2_obs":
        st, b, _ = simulate_s2(stream, receipt, cap=cap or "I", monitor=monitor)
    elif policy == "prev_L_obs":
        st, b, _ = simulate_prev_l(
            stream, receipt, mode="pool64", rule="L3", cap=cap, prior=None, fraction=-2.5, risk=0.0, monitor=monitor
        )
    elif policy == "delay_partial":
        st, b, _ = simulate_s2(stream, receipt, mode="pool64", rule="delay_partial", cap="I", monitor=monitor)
    elif policy == "pool64":
        st, b, _ = simulate_prev_l(stream, receipt, mode="pool64", rule="free", cap=None, monitor=monitor)
    else:
        st, b, _ = simulate_query_policy(stream, receipt, policy, seed=seed, monitor=monitor, cap=cap)

    assert len(st) == len(b) == len(stages)
    assert ledger == [i for block in b for i in block]
    assert len(set(ledger)) == len(ledger)
    for t, (row, bb) in enumerate(zip(st, b)):
        cap_lim = len(trace[t][2]) if cap == "I" else trace[t][1] if cap == "B" else 10**9
        assert row["cost"] == len(bb) <= cap_lim
        assert row["old_needed"] == len(stages[t][0])
        if stages[t][1]:
            prev_keys, new_keys, _ = stages[t][1]
            assert prev_keys + new_keys == bb
        else:
            assert t == total - 1 or row["aborted"]
    return st, b, stages


def audit_certificate_causality(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]],
    outcomes: Mapping[tuple[int, int], int],
    ref_releases: Sequence[Mapping[str, int]],
    policy: str,
    cap: str | None = "I",
    seed: int = 0,
    full_cuts: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[tuple[int, int], ...]], dict[str, int]]:
    """Verify release validity, unpaid-label flip invariance, future cutoffs, and score erasure."""
    base = execute_causal_stream(trace, outcomes, policy, cap=cap, seed=seed, blocked=False)
    st, bills, commits = base
    passed = certify_schedule(trace, outcomes, st, bills, ref_releases, cap_mode=cap)
    assert passed == bool(not st[-1]["aborted"])

    used = {i for bill in bills for i in bill}
    unpaid = [i for i in outcomes if i not in used]
    rng = Random(_child_seed("perturb", seed, policy))
    random_keys = [i for i in unpaid if rng.getrandbits(1)]
    for flip_keys in (unpaid, random_keys):
        alt = dict(outcomes)
        for k in flip_keys:
            alt[k] ^= 1
        assert execute_causal_stream(trace, alt, policy, cap=cap, seed=seed, blocked=True) == base

    T = len(trace)
    attempt = len(st)
    cuts = list(range(1, min(attempt + 1, T))) if full_cuts else ([min(attempt, T // 2)] if T >= 2 else [])
    for cut in cuts:
        altered = list(trace[:cut]) + [(0, 0, ())] * (T - cut)
        new_run = execute_causal_stream(altered, outcomes, policy, cap=cap, seed=seed, blocked=False)
        assert all(q[:cut] == z[:cut] for q, z in zip(new_run, base, strict=True))

    if policy in ("rand_hedge", "la_query_0"):
        erased = [
            (h, B, [(i, s, 0.0, False) for i, s, _, _ in items])
            for h, B, items in trace
        ]
        assert execute_causal_stream(erased, outcomes, policy, cap=cap, seed=seed, blocked=True) == base

    return st, bills, {
        "attempted": attempt,
        "unpaid_flipped": len(unpaid),
        "random_flipped": len(random_keys),
        "suffix_cuts": len(cuts),
        "commits": sum(q[1] is not None for q in commits),
        "audit_violations": 0,
    }


def reverse_scores(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]]
) -> list[tuple[int, int, list[tuple[tuple[int, int], int, float, bool]]]]:
    """Reverse known certificate scores p -> 1 - p while keeping outcomes fixed (Section 5.2)."""
    return [
        (h, B, [(i, s, 1.0 - p if known else p, known) for i, s, p, known in items])
        for h, B, items in trace
    ]


def build_synthetic_stress_streams() -> Iterator[
    tuple[
        str,
        list[tuple[int, int, list[tuple[tuple[int, int], int, float, bool]]]],
        dict[tuple[int, int], int],
    ]
]:
    """Generate the 48 two-step synthetic score-reversal streams (Supplementary Section S3)."""
    for width, pattern, last_cap in product((24, 40, 64, 96), ("none", "all", "even", "late"), (1, 8, 16)):
        raw: list[tuple[tuple[int, int], int, float, bool]] = []
        y: dict[tuple[int, int], int] = {}
        for j in range(width):
            active = (
                pattern == "all"
                or (pattern == "even" and j % 2 == 0)
                or (pattern == "late" and j >= width // 2)
            )
            raw.append(((0, j), 1, 0.99 if active else 0.01, True))
            y[(0, j)] = int(active)
        terminal = [((1, j), 2, 0.5, True) for j in range(last_cap)]
        for key, *_ in terminal:
            y[key] = 0
        yield f"width{width}_{pattern}_cap{last_cap}", [(0, width, raw), (1, last_cap, terminal)], y
