### Added

- `agents.BoardMismatchError`, a `ValueError` an agent raises when asked
  to move on a board it cannot play; the bundled policy agent raises it
  for weights trained for another board (#71).
- `agents.SpecValueError` and `agents.SpecImportError`, raised by
  `load_agent` when a `module:attribute` spec's module, while imported, or
  its factory or agent class, while called, raises a `ValueError` or an
  `ImportError`; the message names the spec (#71).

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
