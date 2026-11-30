### Added

- `trainer.Policy.shape`: the `(rows, cols, k)` the weights were trained
  for. `save` writes it and `load` reads it back when present; `distil`
  and both examples set it (#73).

### Fixed

- `PolicyAgent` refuses a board whose rows, cols or k differ from the
  weights' recorded shape, so a 3x4 policy no longer plays on 4x3. Weights
  without a shape, such as the tracked `examples/*.npz`, keep the
  cell-count check (#73).
