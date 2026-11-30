### Fixed

- The GUI's solver overlay runs one search at a time: a new overlay read
  cancels the running one, which finishes before the new one touches the
  shared engine, and a cancelled read is never drawn. Overlapping reads
  could show wrong mate distances (#35).

### Added

- `Negamax.cancelled`, a hook checked alongside the time limit; a search
  it cancels raises `SearchCancelled` and leaves the board as found (#35).
