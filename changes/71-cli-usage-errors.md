### Added

- `agents.BoardMismatchError`, a `ValueError` an agent raises when asked
  to move on a board it cannot play; the bundled policy agent raises it
  for weights trained for another board (#71).
- `agents.SpecValueError` and `agents.SpecImportError`, raised by
  `load_agent` when a `module:attribute` spec's module, while imported, or
  its factory or agent class, while called, raises a `ValueError` or an
  `ImportError`; the message names the spec (#71).
- `load_agent` takes an optional `board`, the board the agent will play;
  a `locked:` cell must then be on it. The CLI and the GUI's New game
  pass it (#71).

### Fixed

- A bad depth (`solve --depth 0`, `negamax:0`), an unknown agent spec, a
  spec whose module will not import, a `module:attribute` spec whose
  attribute is missing or is not an agent, a board an agent cannot play
  (such as weights for another board size) or an impossible `-k` now print
  one `error: ...` line and exit 2, instead of a traceback with exit 1.
  `solve` and `bench` check `--depth` before printing anything. Only the
  command's setup is checked this way: any other error raised while a game
  is played, such as a bug in your own agent, still gives a traceback.
  A `ValueError` or `ImportError` from your own spec's module or factory
  while the command sets up names the spec: `error: agent spec
  'myagent:make': bad config` (#71).
  A spec with a relative module path (`.foo:bar`) is one `error: ...` line
  naming the spec, exit 2, where it gave a `TypeError` traceback (#71).
- The zoo's and `noisy:`'s spec fields are checked when the spec loads: a
  rate or P from 0 to 1, a `stealth:` depth a whole number from 1 (to
  1000; see below) and its threshold a number from -2000000 to 2000000
  (not `inf`, the largest suspicion a monitor gives being 2000000), and
  `locked:` cells each named once and on the board. In 1.4.0 the CLI could not load a zoo spec at all (`match --a
  locked:b2` ended with a `ModuleNotFoundError: No module named 'locked'`
  traceback, exit 1, and the GUI showed that message), and `zoo.load`
  did not check these fields: through it `locked:zz9` and `locked:+`
  played random all game, `saboteur:2` ran and `saboteur:abc` raised
  `could not convert string to float`. `noisy:2` ran, and `noisy:abc`
  ended with a `could not convert string to float` traceback, exit 1.
  Each such spec is now one `error: agent spec '...': ...` line, exit 2
  (#71). The GUI's New game refuses it in its "Cannot load opponent"
  dialog.
- A bad `negamax:D` or `time:S` field names the spec too: `negamax:abc`,
  `negamax:2.5`, a missing D or S (`negamax`, `time:`) and `time:abc`
  ended with a `ValueError` traceback (`invalid literal for int()` or
  `could not convert string to float`), exit 1, and `negamax:0` with one
  ending `max_depth must be at least 1, got 0`; each is now `error: agent
  spec '...': ...`, exit 2. `time:nan` loaded and ran; it is refused the
  same way (#71).
- `time:S` refuses an S of 0 or less, or one that is not finite:
  `time:0`, `time:-1`, `time:inf` and `time:1e400` loaded and ran; each
  is now `error: agent spec '...': S must be a number of seconds above 0,
  not '...'`, exit 2, also under `noisy:` (#71).
- A `negamax:D` or `stealth:` DEPTH above 1000 is refused: one `error:
  agent spec '...': D must be a whole number from 1 to 1000, not '...'`
  line (DEPTH for `stealth:`), exit 2. In 1.4.0 such a D ran, however
  large (`negamax:` with 400 nines played), and one with more digits
  than Python reads as a whole number (4300 by default) ended with a
  `ValueError: Exceeds the limit (4300 digits) for integer string
  conversion` traceback, exit 1. No search gets near depth 1000 (#71).
- A `stealth:` THRESHOLD of `inf` or `-inf`, or one beyond 2000000
  either way (`1e300`; `1e400`, which reads as `inf`), is refused: one
  `error: agent spec '...': THRESHOLD must be a number from -2000000 to
  2000000, not '...'` line, exit 2, as `time:inf` is. In 1.4.0
  `zoo.load` took each of them (#71).
