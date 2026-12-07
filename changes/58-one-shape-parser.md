### Added

- `examples/train_policy.py` takes `--rows` and `--cols`, like the CLI,
  the GUI and `examples/learn_from_solver.py` (#58, from #61).

### Changed

- One board-shape rule, `game.resolve_shape`, for the CLI, the GUI, the
  environments, the trainer and both examples: 0 for rows, cols or k is
  an error everywhere. `examples/learn_from_solver.py` and
  `examples/train_policy.py` used to read 0 as "the default" and now
  exit 2 with a usage error, and `trainer.distil` raises `ValueError`
  (#58, from #61).
