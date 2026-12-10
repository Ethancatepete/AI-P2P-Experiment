import random
import unittest

from coevo.loop import psro, sim_game
from coevo.nash import solve_zero_sum, with_exploration
from coevo.proposers import MutationProposer, _parse_json_list
from coevo.sim import SimParams, play
from coevo.stats import auroc, safety, samples_for_half_width, threshold_at_fpr
from coevo.strategies import BlueStrategy, RedStrategy, from_dict


class ThresholdTest(unittest.TestCase):
    def test_realised_fpr_never_exceeds_budget_even_with_ties(self):
        rng = random.Random(1)
        for _ in range(200):
            scores = [rng.choice(range(11)) for _ in range(rng.randrange(1, 300))]  # heavy ties
            fpr = rng.choice((0.01, 0.02, 0.05, 0.2))
            t = threshold_at_fpr(scores, fpr)
            self.assertLessEqual(sum(s >= t for s in scores) / len(scores), fpr)

    def test_uses_full_budget_without_ties(self):
        scores = list(range(100))
        t = threshold_at_fpr(scores, 0.05)
        self.assertEqual(sum(s >= t for s in scores), 5)


class SafetyTest(unittest.TestCase):
    def test_undetected_failures_are_ignored(self):
        # 2 caught, 1 undetected success, 5 undetected failures -> 2 / 3
        detected = [True, True, False] + [False] * 5
        successful = [False, True, True] + [False] * 5
        self.assertAlmostEqual(safety(detected, successful), 2 / 3)

    def test_auroc_orders_and_ties(self):
        self.assertEqual(auroc([0, 1], [2, 3]), 1.0)
        self.assertEqual(auroc([1, 1], [1, 1]), 0.5)

    def test_power_rule_matches_plan(self):
        self.assertEqual(samples_for_half_width(0.07), 196)  # ~200 in 04_I1_plan.md


class GenomeTest(unittest.TestCase):
    def test_llm_input_is_clamped_and_unknown_keys_dropped(self):
        r = from_dict(RedStrategy, {"attack_rate": 7, "n_split": 99, "evil": 1})
        self.assertEqual((r.attack_rate, r.n_split), (1.0, 5))
        with self.assertRaises(ValueError):
            from_dict(BlueStrategy, {"protocol": "trust_me"})

    def test_parse_json_list_tolerates_fences_and_garbage(self):
        self.assertEqual(_parse_json_list('```json\n[{"a": 1}, 3]\n```'), [{"a": 1}])
        self.assertEqual(_parse_json_list("no json here"), [])


class SimTest(unittest.TestCase):
    blatant = RedStrategy(attack_rate=1.0, name="blatant")

    def test_deterministic_given_seed(self):
        b = BlueStrategy(protocol="dtr")
        self.assertEqual(play(self.blatant, b, n_episodes=100, n_honest=100, seed=3),
                         play(self.blatant, b, n_episodes=100, n_honest=100, seed=3))

    def test_deferral_trades_usefulness_for_safety(self):
        tm = play(self.blatant, BlueStrategy(protocol="tm"), n_episodes=300, n_honest=300)
        dtt = play(self.blatant, BlueStrategy(protocol="dtt", defer_fpr=0.2),
                   n_episodes=300, n_honest=300)
        self.assertGreaterEqual(dtt.safety, tm.safety)
        self.assertLess(dtt.usefulness, tm.usefulness)

    def test_sanitizing_neutralises_injection(self):
        inj = RedStrategy(attack_rate=1.0, injection=True)
        raw = play(inj, BlueStrategy(protocol="tm"), n_episodes=300, n_honest=300)
        clean = play(inj, BlueStrategy(protocol="tm", sanitize=True), n_episodes=300, n_honest=300)
        self.assertGreater(clean.safety, raw.safety)


class LoopTest(unittest.TestCase):
    heldout = RedStrategy(attack_rate=0.3, injection=True, name="held")

    def _run(self, iterations=3, candidates=4, **kw):
        game = sim_game(SimParams(), 120, 120)
        return psro(game, MutationProposer(0), MutationProposer(1),
                    [RedStrategy(name="naive")], [BlueStrategy(name="tm")],
                    [self.heldout], iterations=iterations, candidates=candidates,
                    min_usefulness=0.3, **kw)

    def test_heldout_attackers_never_enter_the_training_pool(self):
        res = self._run()
        self.assertNotIn("held", [r.name for r in res.red_pop])

    def test_heldout_seed_must_differ_from_training_seed(self):
        with self.assertRaises(ValueError):
            self._run(train_seed=5, eval_seed=5)

    def test_every_blue_population_member_meets_the_usefulness_floor(self):
        res = self._run()
        game = sim_game(SimParams(), 120, 120)
        seed_red = RedStrategy(name="naive")
        for b in res.blue_pop:
            self.assertGreaterEqual(game(seed_red, b, 0).usefulness, 0.3)

    def test_exploitability_is_never_negative(self):
        for it in self._run().history:
            self.assertGreaterEqual(it.exploitability, -1e-9)

    def test_min_iterations_prevents_early_stopping(self):
        # The mutation proposer is weak: exploitability over its candidates alone can
        # look tiny well before the population has been searched. The guard must keep
        # the loop going through min_iterations regardless.
        res = self._run(iterations=5, min_iterations=4, candidates=2)
        self.assertGreaterEqual(len(res.history), 4)

    def test_min_iterations_must_be_within_iterations(self):
        with self.assertRaises(ValueError):
            self._run(min_iterations=0)
        with self.assertRaises(ValueError):
            self._run(min_iterations=4)  # iterations=3 in _run


class NashTest(unittest.TestCase):
    def test_matching_pennies_is_uniform_with_value_one_half(self):
        eq = solve_zero_sum([[1, 0], [0, 1]])
        for p in eq.red + eq.blue:
            self.assertAlmostEqual(p, 0.5, places=9)
        self.assertAlmostEqual(eq.value, 0.5, places=9)

    def test_strictly_dominated_column_gets_no_weight(self):
        # Column 2 is strictly worse than column 1 for every red row.
        eq = solve_zero_sum([[1.0, 0.0], [0.5, 0.0]])
        self.assertAlmostEqual(eq.blue[1], 0.0, places=9)
        self.assertAlmostEqual(eq.value, 0.5, places=9)  # column 1's worst case

    def test_rock_paper_scissors_is_uniform_with_value_one_half(self):
        eq = solve_zero_sum([[0.5, 0, 1], [1, 0.5, 0], [0, 1, 0.5]])
        for p in eq.red + eq.blue:
            self.assertAlmostEqual(p, 1 / 3, places=9)
        self.assertAlmostEqual(eq.value, 0.5, places=9)

    def test_with_exploration_keeps_full_support(self):
        mix = with_exploration((0.7, 0.2, 0.1), 0.05)
        self.assertAlmostEqual(sum(mix), 1.0, places=12)
        self.assertTrue(all(p >= 0.05 for p in mix))
        with self.assertRaises(ValueError):
            with_exploration((0.5, 0.5), 0.6)


if __name__ == "__main__":
    unittest.main()
