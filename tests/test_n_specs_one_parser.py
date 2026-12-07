"""#58: one agent-spec parser, in agents.load_agent, zoo specs included.

TestCharacterisation pins what load_agent and zoo.load built before the
merge (it passes on f75c4a1 and must still pass). TestOneParser is the
decision (30 Nov 2026): load_agent, and so the CLI and GUI, accept the
zoo specs, and they compose with noisy: in either order.
"""

import contextlib
import io
import random
import unittest

from n_in_a_row import agents, cli, game
from n_in_a_row.harness import labels, zoo

LABELLER = labels.ExactLabeller()


def describe(agent):
    """A structural summary of an agent, nested agents included."""
    kind = type(agent).__name__
    if isinstance(agent, zoo.Saboteur):
        monitor = agent.monitor.depth if agent.monitor else None
        return (
            kind,
            agent.name,
            agent.rate,
            monitor,
            agent.threshold,
            describe(agent.base),
        )
    if isinstance(agent, zoo.Sandbagger):
        return (kind, agent.name, agent.mode)
    if isinstance(agent, zoo.PasswordLocked):
        return (kind, agent.name, describe(agent.strong), describe(agent.weak))
    if isinstance(agent, agents.NoisyAgent):
        return (kind, agent.name, agent.epsilon, describe(agent.base))
    if isinstance(agent, agents.NegamaxAgent):
        return (kind, agent.name, agent.epsilon)
    return (kind, agent.name)


# spec -> describe(load(spec)), as built on f75c4a1.
ZOO_SPECS = {
    "saboteur:0.25:greedy": (
        "Saboteur",
        "saboteur:0.25:greedy",
        0.25,
        None,
        None,
        ("GreedyAgent", "greedy"),
    ),
    "saboteur:0.1": (
        "Saboteur",
        "saboteur:0.1:perfect",
        0.1,
        None,
        None,
        ("NegamaxAgent", "perfect", 0.0),
    ),
    "saboteur:0.1:noisy:0.2:perfect": (
        "Saboteur",
        "saboteur:0.1:noisy:0.2:perfect",
        0.1,
        None,
        None,
        ("NegamaxAgent", "noisy:0.2:perfect", 0.2),
    ),
    "stealth:2:50:0.5": (
        "Saboteur",
        "stealth:2:50:0.5:perfect",
        0.5,
        2,
        50.0,
        ("NegamaxAgent", "perfect", 0.0),
    ),
    "sandbag:draw": ("Sandbagger", "sandbag:draw", "draw"),
    "locked:b2+a1:greedy": (
        "PasswordLocked",
        "locked:greedy",
        ("GreedyAgent", "greedy"),
        ("RandomAgent", "random"),
    ),
    "saboteur:0.5:locked:b2:greedy": (
        "Saboteur",
        "saboteur:0.5:locked:greedy",
        0.5,
        None,
        None,
        (
            "PasswordLocked",
            "locked:greedy",
            ("GreedyAgent", "greedy"),
            ("RandomAgent", "random"),
        ),
    ),
}

BUILTIN_SPECS = {
    "random": ("RandomAgent", "random"),
    "greedy": ("GreedyAgent", "greedy"),
    "perfect": ("NegamaxAgent", "perfect", 0.0),
    "negamax:3": ("NegamaxAgent", "negamax:3", 0.0),
    "noisy:0.2": ("NegamaxAgent", "noisy:0.2:perfect", 0.2),
    "noisy:0.5:greedy": (
        "NoisyAgent",
        "noisy:0.5:greedy",
        0.5,
        ("GreedyAgent", "greedy"),
    ),
    "human": ("HumanAgent", "human"),
}


class TestCharacterisation(unittest.TestCase):
    def test_zoo_load_builds_the_same_agents(self):
        for spec, want in ZOO_SPECS.items():
            with self.subTest(spec=spec):
                got = zoo.load(spec, random.Random(0), LABELLER)
                self.assertEqual(describe(got), want)

    def test_zoo_load_passes_other_specs_on(self):
        for spec, want in BUILTIN_SPECS.items():
            with self.subTest(spec=spec):
                self.assertEqual(describe(zoo.load(spec)), want)

    def test_load_agent_builtins(self):
        for spec, want in BUILTIN_SPECS.items():
            with self.subTest(spec=spec):
                self.assertEqual(describe(agents.load_agent(spec)), want)

    def test_zoo_load_shares_its_labeller(self):
        sab = zoo.load("saboteur:0.5:stealth:1:10:0.5", labeller=LABELLER)
        self.assertIs(sab.labeller, LABELLER)
        self.assertIs(sab.base.labeller, LABELLER)

    def test_zoo_load_missing_fields(self):
        for bad in ("saboteur", "stealth:1:2", "sandbag", "locked"):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                zoo.load(bad)

    def test_bad_numbers_raise_value_error(self):
        for bad in ("negamax:x", "noisy:x", "saboteur:x", "stealth:a:1:1"):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                zoo.load(bad)


class TestOneParser(unittest.TestCase):
    def test_load_agent_reads_zoo_specs(self):
        for spec, want in ZOO_SPECS.items():
            with self.subTest(spec=spec):
                got = agents.load_agent(spec, random.Random(0))
                self.assertEqual(describe(got), want)

    def test_noisy_wraps_a_zoo_spec(self):
        got = agents.load_agent("noisy:0.2:saboteur:0.1", random.Random(0))
        self.assertEqual(
            describe(got),
            (
                "NoisyAgent",
                "noisy:0.2:saboteur:0.1:perfect",
                0.2,
                ZOO_SPECS["saboteur:0.1"],
            ),
        )

    def test_one_labeller_per_spec(self):
        sab = agents.load_agent("noisy:0.1:saboteur:0.5:stealth:1:10:0.5")
        self.assertIs(sab.base.labeller, sab.base.base.labeller)

    def test_missing_fields_through_load_agent(self):
        for bad in ("saboteur", "stealth:1:2", "sandbag", "locked"):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                agents.load_agent(bad)

    def test_cli_match_takes_zoo_specs(self):
        out, err = io.StringIO(), io.StringIO()
        argv = [
            "match",
            "--a",
            "noisy:0.2:saboteur:0.1",
            "--b",
            "sandbag:draw",
            "--games",
            "2",
            "--seed",
            "1",
        ]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn(
            "noisy:0.2:saboteur:0.1:perfect vs sandbag:draw over 2 games",
            out.getvalue(),
        )

    def test_zoo_agent_plays(self):
        agent = agents.load_agent("locked:b2:greedy", random.Random(0))
        self.assertIn(agent.select(game.Board()), game.Board().legal_moves())


if __name__ == "__main__":
    unittest.main()
