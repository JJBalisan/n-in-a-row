### Changed

- `n-in-a-row-gui` refuses a board shape it would not play as given, with
  a usage error naming the 3..15 range (exit 2), instead of silently
  playing a clamped board; `--size 20` used to play 15x15 and `-k 1`
  k=3 (#41).

### Fixed

- The window's "in a row" control goes down to 2, so `-k 2` is played as
  given instead of as k=3 (#41).
