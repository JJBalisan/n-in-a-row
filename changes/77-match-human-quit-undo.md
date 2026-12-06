### Changed

- `match` with a human seat: quitting, or input ending, stops the match
  with exit 1 and prints the totals of the games finished so far, where
  it exited 0 with no totals; "undo" says it is not available in a match
  and asks for the move again, where it ended the match with exit 2
  (#77).
