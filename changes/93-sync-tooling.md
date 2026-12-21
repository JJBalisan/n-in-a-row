### Changed

- Pin CI checkout to v7.0.1 and isolate Git version reads from caller settings
  and validate fragment names (#93).
- Ignore Git-excluded backup files while checking Markdown fragments.
- Replace invalid UTF-8 in Git version output.
- Require a version above the highest changelog heading and compare
  against that release even if the headings are out of order.
