### Fixed

- `lib/changelog.py` reads and writes UTF-8 with LF endings whatever the
  locale or platform: under an ASCII or cp1252 locale a non-ASCII
  fragment made `check` and `show` fail. Re-copied from dev-toolchain
  v2.6.2 (JJBalisan/dev-toolchain#116).
