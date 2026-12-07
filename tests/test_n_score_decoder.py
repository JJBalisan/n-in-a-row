"""#59 (merged into #58): one score decoder for solve, the GUI and labels.

TestCharacterisation pins what each of the three decoders gave on
f75c4a1 for exact scores and for solve's eval text; it passed there and
must still pass. TestOneDecoder is the decision (30 Nov 2026): solve's
format wins for a non-mate eval (two decimals, `+0.31`), and the GUI
overlay changes to match.
"""

import os
import unittest

from n_in_a_row import search
from n_in_a_row.harness import labels

WIN = search.WIN


def _result(value, exact):
    return search.SearchResult(None, value, 1, 1, exact, 0.0)


def _gui(test):
    try:
        from n_in_a_row import gui
    except (ImportError, SystemExit):
        if os.environ.get("CI"):
            raise
        test.skipTest("tkinter is not available")
    return gui


def _tag(gui, value, exact):
    # _solver_tag reads nothing from the window.
    return gui.TicTacToeGUI._solver_tag(None, _result(value, exact))


# (value, solve's outcome text, GUI tag text, labels outcome, labels plies)
EXACT = [
    (WIN - 1, "win in 1", "W1", 1, 1),
    (WIN - 2, "win in 1", "W1", 1, 2),
    (WIN - 3, "win in 2", "W2", 1, 3),
    (WIN - 8, "win in 4", "W4", 1, 8),
    (-(WIN - 2), "loss in 1", "L1", -1, 2),
    (-(WIN - 5), "loss in 3", "L3", -1, 5),
    (0, "draw", "D", 0, None),
    (0.0, "draw", "D", 0, None),
]


class TestCharacterisation(unittest.TestCase):
    def test_solve_text_for_exact_scores(self):
        for value, text, *_ in EXACT:
            with self.subTest(value=value):
                self.assertEqual(_result(value, True).outcome, text)

    def test_solve_text_for_evals(self):
        for value, text in (
            (31, "eval +0.31"),
            (-31, "eval -0.31"),
            (0, "eval +0.00"),
            (1234, "eval +12.34"),
            (search.EVAL_LIMIT, "eval +4999.99"),
        ):
            with self.subTest(value=value):
                self.assertEqual(_result(value, False).outcome, text)

    def test_labels_for_exact_scores(self):
        for value, _, _, outcome, plies in EXACT:
            with self.subTest(value=value):
                self.assertEqual(labels.outcome_of(value), outcome)
                label = labels._make_label(4, value)
                self.assertEqual((label.outcome, label.plies), (outcome, plies))

    def test_gui_tag_for_exact_scores(self):
        gui = _gui(self)
        colours = {1: gui.GOOD, 0: gui.EVEN, -1: gui.BAD}
        for value, _, tag, outcome, _ in EXACT:
            with self.subTest(value=value):
                self.assertEqual(
                    _tag(gui, value, True), (tag, colours[outcome])
                )


class TestOneDecoder(unittest.TestCase):
    def test_gui_eval_uses_solves_format(self):
        gui = _gui(self)
        for value, text in ((31, "+0.31"), (-31, "-0.31"), (1234, "+12.34")):
            with self.subTest(value=value):
                self.assertEqual(_tag(gui, value, False), (text, gui.EVEN))
                self.assertEqual(_result(value, False).outcome, f"eval {text}")

    def test_decode_score(self):
        self.assertEqual(search.decode_score(WIN - 3), (1, 3))
        self.assertEqual(search.decode_score(-(WIN - 4)), (-1, 4))
        self.assertEqual(search.decode_score(0), (0, None))
        self.assertEqual(search.decode_score(search.EVAL_LIMIT), (0, None))
        self.assertEqual(search.decode_score(WIN - 3).moves, 2)
        self.assertIsNone(search.decode_score(0).moves)

    def test_format_eval(self):
        self.assertEqual(search.format_eval(31), "+0.31")
        self.assertEqual(search.format_eval(-5), "-0.05")


if __name__ == "__main__":
    unittest.main()
