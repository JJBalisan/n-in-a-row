### Fixed

- `--version` finds git on Windows, where there is no `/usr/bin/git` and
  it always printed `unknown`: `n_in_a_row/version.py` is re-copied from
  dev-toolchain v2.6.2, whose `find_git()` keeps `/usr/bin/git` on macOS
  and Linux and takes the git on PATH on Windows (#43).
