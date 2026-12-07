### Added

- `agents.BoardMismatchError`, a `ValueError` an agent raises when asked
  to move on a board it cannot play; the bundled policy agent raises it
  for weights trained for another board (#71).

### Fixed

- A bad depth (`solve --depth 0`, `negamax:0`), an unknown agent spec, a
  spec whose module will not import, a `module:attribute` spec whose
  attribute is missing or is not an agent, a board an agent cannot play
  (such as weights for another board size) or an impossible `-k` now print
  one `error: ...` line and exit 2, instead of a traceback with exit 1.
  `solve` and `bench` check `--depth` before printing anything. Only the
  command's setup is checked this way: any other error raised while a game
  is played, such as a bug in your own agent, still gives a traceback
  (#71).
