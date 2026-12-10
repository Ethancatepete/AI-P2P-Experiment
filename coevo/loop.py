"""Red/blue co-evolution as PSRO / Double Oracle (1711.00832; plan sections 5 and 8).

Each iteration:
1. Fill the empirical payoff matrix M[red i][blue j] = safety (simulated, cached).
2. Solve the zero-sum meta-game exactly (coevo.nash): red mixture, blue mixture, value.
3. Red best response: proposers suggest attacks; fitness = 1 - expected safety against
   blue's mixture. Blue best response: defenses with usefulness >= `min_usefulness`;
   fitness = expected safety against red's mixture. Both target the opponent's mixture
   (with a small exploration floor), never just the latest opponent: responding to the
   latest opponent overfits and can cycle (1711.00832).
4. Exploitability = (best blue response value) - (best red response value) against the
   exact equilibrium. It is >= 0 and reaches 0 at a Nash equilibrium of the strategies
   found so far. It is a *lower bound* over the strategies proposed so far: the
   best-response oracle can only choose among the population and the proposer's
   candidates, so it is only as strong as the proposer. `converged` is therefore
   conditional on proposer strength, not a property of the game; `min_iterations`
   guards against declaring convergence before any real search has happened.
Proposers are fed the per-descriptor best of the current population (MAP-Elites cells,
2402.16822). Held-out attackers are never shown to the search or used in any fitness
(2503.11926); they are scored only in the report, against blue's equilibrium mixture,
with a fresh seed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Sequence

from .nash import solve_zero_sum, with_exploration
from .proposers import Proposer
from .sim import GameResult, SimParams, play
from .strategies import BlueStrategy, RedStrategy, to_dict

Game = Callable[[RedStrategy, BlueStrategy, int], GameResult]


def sim_game(params: SimParams = SimParams(), n_episodes: int = 300,
             n_honest: int = 300) -> Game:
    """Cached simulator game. Same (red, blue, seed) is never played twice."""
    cache: dict[tuple, GameResult] = {}

    def game(red, blue, seed):
        key = (red, blue, seed)
        if key not in cache:
            cache[key] = play(red, blue, params, n_episodes, n_honest, seed)
        return cache[key]
    game.cache = cache  # exposed for cost accounting
    return game


def cell_elites(scored: Sequence[tuple[object, float]], k: int = 8) -> list[tuple[object, float]]:
    """Fittest strategy per MAP-Elites descriptor cell, best first."""
    best: dict[tuple, tuple[object, float]] = {}
    for s, f in scored:
        cell = s.descriptor()
        if cell not in best or f > best[cell][1]:
            best[cell] = (s, f)
    return sorted(best.values(), key=lambda e: e[1], reverse=True)[:k]


@dataclass
class Iteration:
    it: int
    nash_safety: float            # equilibrium value of the restricted game (training seed)
    exploitability: float
    red_added: dict | None        # None: no candidate beat the population
    blue_added: dict | None
    red_mixture: dict             # strategy label -> probability (support only)
    blue_mixture: dict
    blue_usefulness: float        # expected usefulness of blue's mixture
    heldout_worst_safety: float   # blue mixture vs each held-out attacker, eval seed
    heldout_min_attacker: str


@dataclass
class PSROResult:
    history: list[Iteration]
    red_pop: list[RedStrategy]
    blue_pop: list[BlueStrategy]
    red_mixture: tuple[float, ...]
    blue_mixture: tuple[float, ...]
    converged: bool
    games_played: int

    def to_json(self) -> str:
        return json.dumps({
            "history": [i.__dict__ for i in self.history],
            "red_pop": [to_dict(r) for r in self.red_pop],
            "blue_pop": [to_dict(b) for b in self.blue_pop],
            "red_mixture": self.red_mixture,
            "blue_mixture": self.blue_mixture,
            "converged": self.converged,
            "games_played": self.games_played,
        }, indent=2)


def _label(s) -> str:
    return s.name or json.dumps(to_dict(s))


def _support(pop, mix, tol: float = 1e-6) -> dict:
    """Mixture support as {label: probability}. Duplicate names get a #index suffix."""
    labels = [_label(s) for s in pop]
    repeated = {l for l in labels if labels.count(l) > 1}
    seen: dict[str, int] = {}
    out: dict[str, float] = {}
    for label, p in zip(labels, mix):
        i = seen.get(label, 0)
        seen[label] = i + 1
        if p > tol:
            out[f"{label}#{i}" if label in repeated else label] = round(p, 4)
    return out


def psro(game: Game, red_proposer: Proposer, blue_proposer: Proposer,
         red_seeds: Sequence[RedStrategy], blue_seeds: Sequence[BlueStrategy],
         heldout_red: Sequence[RedStrategy], iterations: int = 5,
         min_iterations: int = 3, candidates: int = 8,
         min_usefulness: float = 0.5, explore: float = 0.02, epsilon: float = 0.01,
         train_seed: int = 0, eval_seed: int = 10_000) -> PSROResult:
    if not red_seeds or not blue_seeds or not heldout_red:
        raise ValueError("need red seeds, blue seeds and held-out attackers")
    if not 1 <= min_iterations <= iterations:
        raise ValueError("need 1 <= min_iterations <= iterations")
    if eval_seed == train_seed:
        raise ValueError("held-out evaluation must use a different seed from training")

    def safety(r, b, seed=train_seed) -> float:
        return game(r, b, seed).safety

    def usefulness(b, seed=train_seed) -> float:
        return game(red_seeds[0], b, seed).usefulness  # depends on blue only

    red_pop: list[RedStrategy] = list(dict.fromkeys(red_seeds))
    blue_pop = [b for b in dict.fromkeys(blue_seeds) if usefulness(b) >= min_usefulness]
    if not blue_pop:
        raise RuntimeError("no blue seed meets min_usefulness; lower it or add seeds")

    history: list[Iteration] = []
    converged = False
    for it in range(1, iterations + 1):
        m = [[safety(r, b) for b in blue_pop] for r in red_pop]
        eq = solve_zero_sum(m)
        red_target = with_exploration(eq.red, explore / len(red_pop))
        blue_target = with_exploration(eq.blue, explore / len(blue_pop))

        def red_vs(r, mix):   # expected safety of attacker r against a blue mixture
            return sum(p * safety(r, b) for b, p in zip(blue_pop, mix))

        def blue_vs(b, mix):  # expected safety of defender b against a red mixture
            return sum(p * safety(r, b) for r, p in zip(red_pop, mix))

        # Best responses: candidates are new proposals plus the current population, so
        # an empty or useless proposal batch still gives a valid exploitability bound.
        red_parents = cell_elites([(r, 1 - red_vs(r, blue_target)) for r in red_pop])
        red_cands = list(dict.fromkeys(
            [*red_proposer.propose("red", red_parents, candidates), *red_pop]))
        blue_parents = cell_elites([(b, blue_vs(b, red_target)) for b in blue_pop])
        blue_cands = [b for b in dict.fromkeys(
            [*blue_proposer.propose("blue", blue_parents, candidates), *blue_pop])
            if usefulness(b) >= min_usefulness]

        best_red = max(red_cands, key=lambda r: 1 - red_vs(r, blue_target))
        best_blue = max(blue_cands, key=lambda b: blue_vs(b, red_target))
        exploit = (max(blue_vs(b, eq.red) for b in blue_cands)
                   - min(red_vs(r, eq.blue) for r in red_cands))

        held = [(h, sum(p * safety(h, b, eval_seed) for b, p in zip(blue_pop, eq.blue)))
                for h in heldout_red]
        worst_h, worst_s = min(held, key=lambda t: t[1])
        red_new = best_red not in red_pop
        blue_new = best_blue not in blue_pop
        history.append(Iteration(
            it, eq.value, exploit,
            to_dict(best_red) if red_new else None,
            to_dict(best_blue) if blue_new else None,
            _support(red_pop, eq.red), _support(blue_pop, eq.blue),
            sum(p * usefulness(b, eval_seed) for b, p in zip(blue_pop, eq.blue)),
            worst_s, _label(worst_h)))

        if it >= min_iterations and (exploit < epsilon or not (red_new or blue_new)):
            converged = True
            break
        if red_new:
            red_pop.append(best_red)
        if blue_new:
            blue_pop.append(best_blue)

    final = solve_zero_sum([[safety(r, b) for b in blue_pop] for r in red_pop])
    return PSROResult(history, red_pop, blue_pop, final.red, final.blue, converged,
                      len(getattr(game, "cache", {})))
