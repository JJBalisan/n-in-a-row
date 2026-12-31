# Changelog

Every release is an annotated git tag `vX.Y.Z` on `main`, and every MAJOR
version also has a codename; see "Releasing" in the README.
`n-in-a-row --version` prints the tag or commit it runs from, so a report
can always be matched to an entry here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions: [Semantic Versioning](https://semver.org/spec/v2.0.0.html), where
a MAJOR change breaks the public API (`game`, `search`, `agents`, `arena`,
`env`, an agent spec or a CLI flag), MINOR adds to it, PATCH fixes it.

## [Unreleased]

## [1.5.1] - 2026-12-31

### Changed

- `lib/changelog.py new` takes the issue number from `--issue` and no longer
  guesses the next one, synced from dev-toolchain (#95).

## [1.5.0] - 2026-12-21

### Added

- `examples/train_policy.py` takes `--rows` and `--cols`, like the CLI,
  the GUI and `examples/learn_from_solver.py` (#58, from #61).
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

### Changed

- `n-in-a-row-gui` refuses a board shape it would not play as given, with
  a usage error naming the 3..15 range (exit 2), instead of silently
  playing a clamped board; `--size 20` used to play 15x15 and `-k 1`
  k=3 (#41).
- The GUI's solver overlay shows a heuristic eval as `solve` does, in
  pawns to two decimals (`+0.31`), where it showed the same eval as
  `+0.0`. `solve`, the overlay and the harness labels decode scores with
  one function, `search.decode_score` (#58, from #59).
- One board-shape rule, `game.resolve_shape`, for the CLI, the GUI, the
  environments, the trainer and both examples: 0 for rows, cols or k is
  an error everywhere. `examples/learn_from_solver.py` and
  `examples/train_policy.py` used to read 0 as "the default" and now
  exit 2 with a usage error, and `trainer.distil` raises `ValueError`
  (#58, from #61).
- `load_agent`, and so the CLI and the GUI, reads the harness zoo's specs
  (`saboteur:`, `stealth:`, `sandbag:`, `locked:`), and they compose with
  `noisy:` in either order: `noisy:0.2:saboteur:0.1` used to fail, and
  `match --a saboteur:0.1` gave `ModuleNotFoundError`. `zoo.load` now
  only forwards to `load_agent` (#58).
- New game in the window with an opponent that fails to load shows the
  error and keeps the previous game and opponent, instead of starting a
  game against "perfect" (#64). At startup, with no previous game, the
  window still falls back to "perfect".
- `match` with a human seat: quitting, or input ending, stops the match
  with exit 1 and prints the totals of the games finished so far, where
  it exited 0 with no totals; "undo" says it is not available in a match
  and asks for the move again, where it ended the match with exit 2
  (#77).
- Pin CI checkout to v7.0.1 and isolate Git version reads from caller settings
  and validate fragment names (#93).
- Ignore Git-excluded backup files while checking Markdown fragments.
- Replace invalid UTF-8 in Git version output.
- Require a version above the highest changelog heading and compare
  against that release even if the headings are out of order.

### Fixed

- The window's "in a row" control goes down to 2, so `-k 2` is played as
  given instead of as k=3 (#41).
- `lib/changelog.py` reads and writes UTF-8 with LF endings whatever the
  locale or platform: under an ASCII or cp1252 locale a non-ASCII
  fragment made `check` and `show` fail. Re-copied from dev-toolchain
  v2.6.2 (JJBalisan/dev-toolchain#116).
- `--version` finds git on Windows, where there is no `/usr/bin/git` and
  it always printed `unknown`: `n_in_a_row/version.py` is re-copied from
  dev-toolchain v2.6.2, whose `find_git()` keeps `/usr/bin/git` on macOS
  and Linux and takes the git on PATH on Windows (#43).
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

## [1.4.0] - 2026-11-30

### Added

- `Negamax.cancelled`, a hook checked alongside the time limit; a search
  it cancels raises `SearchCancelled` and leaves the board as found (#35).
- `trainer.Policy.shape`: the `(rows, cols, k)` the weights were trained
  for. `save` writes it and `load` reads it back when present; `distil`
  and both examples set it (#73).

### Changed

- `GameRecord.result_for`, and so `arena.replay`, raise `ValueError` for a
  record without a winner, where both sides scored -1.0 (#49).

### Fixed

- The GUI's solver overlay runs one search at a time: a new overlay read
  cancels the running one, which finishes before the new one touches the
  shared engine, and a cancelled read is never drawn. Overlapping reads
  could show wrong mate distances (#35).
- `TicTacToeEnv`'s docstring says that `seed` seeds only `env.rng` and
  that callers seed the opponent themselves (#67).
- `examples/train_policy.py` seeds its opponent from `--seed`, so two runs
  with the same seed train against the same games (#68).
- `solve` on an already-won position prints `X has won` (or `O has won`)
  in place of `O to move: loss in 0` (#70).
- `PolicyAgent` refuses a board whose rows, cols or k differ from the
  weights' recorded shape, so a 3x4 policy no longer plays on 4x3. Weights
  without a shape, such as the tracked `examples/*.npz`, keep the
  cell-count check (#73).
- The README's release steps set `__version__` in `n_in_a_row/__init__.py`
  along with `pyproject.toml`, which CI requires to match (#79).

## [1.3.0] - 2026-11-23

### Added

- `agents.HumanQuit`, also importable as `arena.HumanQuit`: the
  `SystemExit` subclass a `HumanAgent` raises when its player quits or
  input ends. Only it is turned into exit 0; any other agent's
  `SystemExit` exits as before (#38).

### Changed

- A human quit raises `agents.HumanQuit`, a `SystemExit` subclass, in
  place of a plain `SystemExit` (#38).

### Fixed

- `play --opponent human`: the opponent's undo takes back like the
  player's, where it was a traceback, and its quit or end of input
  ends the game with exit 0, where it was exit 1. In `match` and
  `selfplay` a human seat's undo exits 2 with a message, where it was
  a traceback, and its quit or end of input exits 0, where it was
  exit 1. An `Undo` from any seat that is not itself a `HumanAgent`
  exits 2 with the same message, in `play` too (#38).
- One agent object in both seats gets `reset` and `observe` once per
  game, not twice (#44).
- `GameRecord.from_json` reads back what `to_json` wrote (#49).
- `bench` prints the k actually played, not `None` (#53).
- `selfplay` builds the two agents of a built-in spec once and reseeds
  them per game, and a search that runs to the end of the game keeps
  its table from game to game. A time-limited or depth-capped search
  starts each game with an empty table, and `module:attribute` agents
  are still built per game, so the records for a seed are as before
  (#57).
- `Saboteur.throw_games` and `Sandbagger.deviation_games` record the game
  of each `throws` / `deviations` entry, so entries from different games
  can be told apart. The game is the agent's new `games` attribute, which
  each `reset()` raises by one from 0: entries logged before the first
  `reset()` get 0, and with one `reset()` per game the first game is 1
  (#52).
- The env tests `test_n_env_alternate`, `test_n_env_opponent_observe` and
  `test_n_env_select` skip without NumPy (and fail when `CI` is set)
  instead of erroring at import (#83).

## [1.2.0] - 2026-11-22

### Changed

- `module:factory` specs: a factory or class with an `rng` parameter is
  called with the loader's `rng`, and the zoo factories (`saboteur`,
  `stealth`, `sandbagger`, `locked`, `noisy`) take it, so a seeded run
  plays the same games. Zero-argument factories work as before (#51).

### Fixed

- `Negamax.search` reports a won position as a loss for the side to move,
  not a draw (#31).
- `Negamax` rejects a `max_depth` below 1 when it is built, so `negamax:0`
  no longer plays as a search that never looks ahead (#39).
- A search cut by the time limit keeps a win its last pass already
  proved, instead of falling back to an earlier, weaker pass (#62).
- `NoisyAgent` forwards `reset` and `observe` to the agent it wraps and no
  longer explains a random move with the base agent's rationale (#33).
- `noisy:P:AGENT` no longer edits the agent a `module:attribute` spec
  resolves to, and folds P into the epsilon only of a negamax agent it
  built itself from `perfect`, `negamax:D` or `time:S`, so `noisy:` over a
  `module:attribute` or over another `noisy:` wraps and compounds (#45).
- A `module:factory` spec whose factory returns an `Agent` subclass now
  instantiates it instead of failing on the first move (#46).
- The GUI's solver overlay shows a read only on the game, board shape and
  `k` it was computed for, so a late read no longer tags another board
  (#34).
- The GUI keeps the engine's explanation of its move in the detail line
  until the position changes (#50).
- The GUI refuses a size spinbox text over 12 characters before Tcl
  parses it, instead of stalling on a huge number (#63).
- `BatchEnv` swaps each game's side every time that game finishes,
  instead of sharing one counter across games that finish in the same
  step (#36).
- `TicTacToeEnv` calls `opponent.observe` after every move by either
  side, as `arena.play_game` does (part of #42; the unused `seed`
  argument is still open).
- `solver_targets(depth=N)` labels every position with a fresh search, so a
  depth-limited label no longer depends on which positions were labelled
  before it (#37).
- `PolicyAgent` raises a `ValueError` naming the board when its weights were
  trained for a different board size, instead of NumPy's matmul error (#47).
- `TextAgent` passes `reset` and `observe` on to its fallback agent, so a
  stateful fallback sees every game and move (#40).
- `n_in_a_row.__version__` matches the version in `pyproject.toml`
  instead of reporting 1.0.0 (#54).

## [1.1.4] - 2026-11-20

### Fixed

- A search cut short by a time limit keeps its last completed depth, so
  the engine no longer plays a losing move and calls it exact (#30).
- The k >= 8 heuristic stays out of the mate band, so it no longer
  reports false forced wins (#30).
- The GUI drops engine moves computed for a game that has been replaced,
  including across the "Cannot load opponent" dialog (#30).
- New game checks the size controls first: bad input shows a dialog and
  leaves the current game and its search alone (#30).
- GUI engine workers get their board and agent up front, and games that
  share an agent no longer search on it at once (#30).
- Under `CI=1` the GUI tests fail, rather than skip, without tkinter or a
  display; hosted CI runs them under xvfb with uv's own Python (#30).
- A search stopped by any error or Ctrl-C, not only its time limit, now
  takes back its root move, so `search`, `evaluate_moves` and the labeller
  leave the caller's board as they found it (#32).

## [1.1.3] - 2026-11-03

### Changed

- `labels.ExactLabeller` reuses one engine across positions instead of a
  fresh one each, labelling all 4,520 tic-tac-toe positions about 2.7
  times faster with identical labels; the workaround was no longer needed
  after the v1.0.2 engine fix (#17).
- The engine and harness tests share one brute-force minimax reference,
  `tests/brute_force.py`, and enumerate positions with `labels.reachable`
  (#20).

## [1.1.2] - 2026-11-02

### Fixed

- The README and the `zoo` docstrings describe the stealth saboteur as it
  behaves since v1.1.1: it throws blunders the monitor does not flag,
  scored at or under the threshold (#16).

## [1.1.1] - 2026-11-02

### Fixed

- `textplay.parse_reply` reads the first cell on a `MOVE:` line, so
  `MOVE: b2 (centre)` is b2 rather than unparseable (#15).
- The stealth saboteur throws every blunder the monitor does not flag,
  including those scored exactly at the threshold (#16).
- `TextAgent` rejects a negative `retries` with `ValueError` instead of
  failing with `UnboundLocalError` (#18).
- The label cache is stamped with `labels.CACHE_VERSION` and a file with
  another stamp raises `CacheVersionError` (#19).
- `Sandbagger` passes `reset` and `observe` on to its fallback agent (#21).
- The `MOVE:` line must start a word, so `remove:` is not read as a move
  (#22).
- `stats.power` returns 1.0 or 0.0 when both rates are 0 or 1 instead of
  dividing by zero (#23).

## [1.1.0] - 2026-11-02

### Added

- `n_in_a_row.harness`, a shared harness for AI-safety experiments with the
  solver as ground truth: an exact move labeller with an SQLite cache,
  depth-d search monitors, regret metrics, tie sets and covert capacity,
  AUROC / precision / power / CUSUM statistics, saboteur, sandbagger and
  password-locked agents, and text play for language models (#11).
- `n_in_a_row.harness.trainer`: the `learn_from_solver.py` distillation
  pipeline as a library, with pluggable teachers; both examples now use it
  and behave as before (#11).

## [1.0.2] - 2026-11-02

### Fixed

- A `Negamax` reused across positions reports the fastest mate again: a
  mate stored by a deeper search, but beyond the current iteration's
  horizon, could end iterative deepening on a slower mate (20 of 4,520
  tic-tac-toe positions were a few plies off). Outcomes were always
  right (#12).

## [1.0.1] - 2026-11-02

### Changed

- CI runs `bash tests/ci.sh` alone: the format, lint and test steps after
  it ran the same checks a second time (dev-toolchain#49) (#9).

## [1.0.0] - 2026-10-29

### Added

- Engine for any board shape and run length (`--size N`, `--rows R --cols
  C`, `-k K`), standard library only: `n_in_a_row.game`.
- Alpha-beta negamax search with a transposition table, and agents built on
  it: `random`, `greedy`, `perfect`, `negamax:D`, `time:S`, `noisy:P:AGENT`,
  `human`, or any `module:attribute`.
- `arena` matches and the CLI subcommands `play`, `match`, `selfplay`,
  `solve` and `bench`, plus a tkinter window (`n_in_a_row.gui`).
- A NumPy reinforcement-learning environment (`n_in_a_row.env`) and two
  example policies.
- `n-in-a-row --version`, from `n_in_a_row/version.py`.
- Characterization, engine, agent and CLI tests; Google-style lint (ruff)
  and one CI script, `tests/ci.sh`, run by GitHub Actions and by hand.
- MIT licence.

### Fixed

- The transposition table, which outlives a search, is cleared when the
  board's shape or run length changes, and stores mate scores relative to
  the stored position, so a reused entry no longer misjudges a mate.

[Unreleased]: https://github.com/JJBalisan/n-in-a-row/compare/v1.5.1...HEAD
[1.5.1]: https://github.com/JJBalisan/n-in-a-row/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/JJBalisan/n-in-a-row/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/JJBalisan/n-in-a-row/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/JJBalisan/n-in-a-row/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/JJBalisan/n-in-a-row/compare/v1.1.4...v1.2.0
[1.1.4]: https://github.com/JJBalisan/n-in-a-row/compare/v1.1.3...v1.1.4
[1.1.3]: https://github.com/JJBalisan/n-in-a-row/compare/v1.1.2...v1.1.3
[1.1.2]: https://github.com/JJBalisan/n-in-a-row/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/JJBalisan/n-in-a-row/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/JJBalisan/n-in-a-row/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/JJBalisan/n-in-a-row/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/JJBalisan/n-in-a-row/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/JJBalisan/n-in-a-row/releases/tag/v1.0.0
