"""#49: a GameRecord without a winner must not score a loss for both sides.

Decision (JJ, 30 Nov 2026): raise ValueError when ``winner`` is None; the
return type of ``result_for`` stays float.
"""

import unittest

from n_in_a_row import arena, game


class TestUnfinishedRecord(unittest.TestCase):
    def test_result_for_raises_without_winner(self):
        rec = arena.GameRecord(3, 3, 3, moves=[4, 0])
        for player in (game.X, game.O):
            with (
                self.subTest(player=player),
                self.assertRaises(ValueError),
            ):
                rec.result_for(player)

    def test_replay_raises_without_winner(self):
        rec = arena.GameRecord(3, 3, 3, moves=[4, 0])
        with self.assertRaises(ValueError):
            list(arena.replay(rec))

    def test_finished_records_still_score(self):
        draw = arena.GameRecord(3, 3, 3, [0], game.DRAW)
        self.assertEqual(draw.result_for(game.X), 0.0)
        won = arena.GameRecord(3, 3, 3, [0], game.O)
        self.assertEqual(won.result_for(game.O), 1.0)
        self.assertEqual(won.result_for(game.X), -1.0)


if __name__ == "__main__":
    unittest.main()
