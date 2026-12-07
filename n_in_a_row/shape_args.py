"""The board-shape options every command line shares (#58).

``--size N`` for N x N, ``--rows``/``--cols`` for a rectangle (they beat
``--size``; unset rows fall back to ``--size``, and unset cols follow
rows), and ``-k`` (default: the shorter side). The shape is resolved and
checked by :func:`n_in_a_row.game.resolve_shape`, so 0 is an error
everywhere.
"""

from __future__ import annotations

import argparse

from n_in_a_row import game


def add_args(p: argparse.ArgumentParser) -> None:
    """Adds --size, --rows, --cols and -k to a parser."""
    p.add_argument(
        "--size",
        type=int,
        default=3,
        metavar="N",
        help="board is N x N unless --rows/--cols are given (default 3)",
    )
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--cols", type=int, default=None)
    p.add_argument(
        "-k",
        "--k",
        type=int,
        default=None,
        metavar="K",
        help="stones in a row needed to win (default: the shorter side)",
    )


def requested(args: argparse.Namespace) -> tuple[int, int, int | None]:
    """The shape the options ask for, unchecked; k may be None.

    Args:
        args: Parsed options from a parser given :func:`add_args`.

    Returns:
        (rows, cols, k): --rows/--cols beat --size; unset rows fall back
        to --size and unset cols follow rows; k is None unless -k was
        given.
    """
    rows = args.rows if args.rows is not None else args.size
    cols = args.cols if args.cols is not None else rows
    return rows, cols, args.k


def from_args(args: argparse.Namespace) -> tuple[int, int, int]:
    """Resolves the options' shape.

    Args:
        args: Parsed options from a parser given :func:`add_args`.

    Returns:
        The (rows, cols, k) tuple.

    Raises:
        ValueError: If the shape is not a board; see
            :func:`n_in_a_row.game.resolve_shape`.
    """
    return game.resolve_shape(*requested(args))


def parse(
    p: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[int, int, int]:
    """Resolves the options' shape, or exits 2 with a usage error.

    Args:
        p: The parser, for its usage line.
        args: Parsed options from ``p``, given :func:`add_args`.

    Returns:
        The (rows, cols, k) tuple.
    """
    try:
        return from_args(args)
    except ValueError as exc:
        p.error(str(exc))
        raise  # p.error exits; this only satisfies type checkers
