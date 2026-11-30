### Changed

- `GameRecord.result_for`, and so `arena.replay`, raise `ValueError` for a
  record without a winner, where both sides scored -1.0 (#49).
