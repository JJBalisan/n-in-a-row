### Changed

- The GUI's solver overlay shows a heuristic eval as `solve` does, in
  pawns to two decimals (`+0.31`), where it showed the same eval as
  `+0.0`. `solve`, the overlay and the harness labels decode scores with
  one function, `search.decode_score` (#58, from #59).
