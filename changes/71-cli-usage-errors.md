### Fixed

- A bad depth (`solve --depth 0`, `negamax:0`), an unknown agent spec, a
  spec whose module will not import, a `module:attribute` spec whose
  attribute is missing or is not an agent, a board an agent cannot play
  (such as weights for another board size) or an impossible `-k` now print
  one `error: ...` line and exit 2, instead of a traceback with exit 1.
  `solve` checks `--depth` before printing the board (#71).
