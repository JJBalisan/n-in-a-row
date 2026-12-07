### Changed

- `load_agent`, and so the CLI and the GUI, reads the harness zoo's specs
  (`saboteur:`, `stealth:`, `sandbag:`, `locked:`), and they compose with
  `noisy:` in either order: `noisy:0.2:saboteur:0.1` used to fail, and
  `match --a saboteur:0.1` gave `ModuleNotFoundError`. `zoo.load` now
  only forwards to `load_agent` (#58).
