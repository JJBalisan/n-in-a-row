"""#77: a human inside a list, tuple or dict of a wrapper is found too.

`cli._human_seats` followed only attributes that are agents, so a user's
wrapper keeping its inner agents in a container (`self.inners = [inner]`)
hid a human seat: "undo" in a match ended it with "undo only works in
play", exit 2, instead of saying undo is not available and asking again.
"""

import contextlib
import io
import os
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from n_in_a_row import agents, cli

_MODULE = """
    from n_in_a_row.agents import Agent, HumanAgent


    class Wrapper(Agent):
        def __init__(self, inners, first):
            self.inners = inners
            self.first = first
            self.name = "wrapper"

        def select(self, board):
            return self.first().select(board)


    def make_list():
        inner = HumanAgent()
        return Wrapper([inner], lambda: inner)


    def make_tuple():
        inner = HumanAgent()
        return Wrapper((0, inner), lambda: inner)


    def make_dict():
        inner = HumanAgent()
        return Wrapper({"seat": inner}, lambda: inner)


    def make_nested():
        inner = HumanAgent()
        return Wrapper({"seats": [(inner,)]}, lambda: inner)


    def make_cycle():
        inner = HumanAgent()
        loop = [inner]
        loop.append(loop)
        mapping = {}
        mapping["self"] = mapping
        mapping["loop"] = loop
        return Wrapper(mapping, lambda: inner)
    """


def _run(argv, stdin_text):
    out, err = io.StringIO(), io.StringIO()
    with (
        mock.patch.object(cli, "_color", return_value=False),
        mock.patch("sys.stdin", io.StringIO(stdin_text)),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class TestHumanInContainer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "human_container_mod.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(_MODULE))
        sys.path.insert(0, tmp.name)
        self.addCleanup(sys.path.remove, tmp.name)
        self.addCleanup(sys.modules.pop, "human_container_mod", None)

    def test_undo_then_quit(self):
        for factory in (
            "make_list",
            "make_tuple",
            "make_dict",
            "make_nested",
            "make_cycle",
        ):
            with self.subTest(factory=factory):
                spec = f"human_container_mod:{factory}"
                argv = ["match", "--a", spec, "--b", "random", "--games", "1"]
                code, out, err = _run(argv, "undo\nq\n")
                self.assertEqual(code, 1, err)
                self.assertNotIn("undo only works in play", err)
                self.assertIn("undo is not available in a match", out)
                self.assertIn("stopped after 0 of 1 games", out)

    def test_human_seats_finds_each_once_through_cycles(self):
        human = agents.HumanAgent()
        loop = [human]
        loop.append(loop)
        agent = agents.NoisyAgent(agents.RandomAgent(), 0.0)
        agent.extra = {"a": loop, "b": (human, loop)}
        self.assertEqual(cli._human_seats(agent), [human])


if __name__ == "__main__":
    unittest.main()
