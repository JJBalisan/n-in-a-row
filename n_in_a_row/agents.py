"""Players. Anything with ``select(board) -> int`` is an agent.

That one-method contract is the seam a neural network plugs into: point
``--opponent`` at ``mymodule:factory`` and the CLI, the arena and the GUI will
all use your net without knowing anything about it.
"""

from __future__ import annotations

import importlib
import inspect
import math
import random
from typing import TYPE_CHECKING, Callable

from n_in_a_row import game, search

if TYPE_CHECKING:
    from n_in_a_row.harness import labels


class Agent:
    """Base class. Subclasses implement :meth:`select`.

    Attributes:
        name: A short label used in match summaries and prompts.
    """

    name = "agent"

    def select(self, board: game.Board) -> int:
        """Chooses a move.

        Args:
            board: The position, with this agent to move. Implementations
                may push and pop moves but must leave it as they found it.

        Returns:
            A legal cell index.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError

    def observe(self, board: game.Board, move: int) -> None:
        """Called after every move by either side. Stateless agents ignore it.

        Args:
            board: The position after the move.
            move: The cell just played.
        """

    def reset(self, board: game.Board) -> None:
        """Called at the start of each game.

        Args:
            board: The empty board the game will be played on.
        """

    def explain(self, board: game.Board) -> str | None:
        """Gives an optional one-line rationale, shown in verbose mode.

        Args:
            board: The position the last move was chosen in.

        Returns:
            The rationale for the last :meth:`select`, or None.
        """
        del board  # Unused by the default, which has nothing to say.
        return None

    def __str__(self) -> str:
        return self.name


class RandomAgent(Agent):
    """Plays uniformly at random over the legal moves."""

    name = "random"

    def __init__(self, rng: random.Random | None = None) -> None:
        """Creates the agent.

        Args:
            rng: Source of randomness; a fresh unseeded one if None.
        """
        self.rng = rng or random.Random()

    def select(self, board: game.Board) -> int:
        """Returns a uniformly random legal move."""
        return self.rng.choice(board.legal_moves())


class GreedyAgent(Agent):
    """Takes a win, blocks a loss, otherwise plays near the centre at random.

    The right first sparring partner for a fresh network: beatable, but it
    punishes anything that never learns to complete or stop a line.
    """

    name = "greedy"

    def __init__(self, rng: random.Random | None = None) -> None:
        """Creates the agent.

        Args:
            rng: Breaks ties; a fresh unseeded one if None.
        """
        self.rng = rng or random.Random()

    def select(self, board: game.Board) -> int:
        """Returns a win, else a block, else a random most-central move."""
        me = board.to_move
        them = game.opponent(me)
        wins = board.winning_moves(me)
        if wins:
            return self.rng.choice(wins)
        blocks = board.winning_moves(them)
        if blocks:
            return self.rng.choice(blocks)
        moves = board.legal_moves()
        cr, cc = (board.rows - 1) / 2.0, (board.cols - 1) / 2.0
        best = min(
            ((r - cr) ** 2 + (c - cc) ** 2)
            for r, c in (board.coord(m) for m in moves)
        )
        near = [
            m
            for m in moves
            if ((board.coord(m)[0] - cr) ** 2 + (board.coord(m)[1] - cc) ** 2)
            == best
        ]
        return self.rng.choice(near)


class NegamaxAgent(Agent):
    """Alpha-beta search. ``depth=None`` solves exactly on small boards.

    Attributes:
        engine: The searcher; it keeps its transposition table between moves.
        epsilon: Probability of playing a random move instead of searching.
        last: The latest search result, or None after a random move.
    """

    def __init__(
        self,
        depth: int | None = None,
        time_limit: float | None = None,
        epsilon: float = 0.0,
        rng: random.Random | None = None,
    ) -> None:
        """Creates the agent.

        Args:
            depth: Search depth cap, or None to search as deep as allowed.
            time_limit: Seconds per move, or None for no limit.
            epsilon: Probability of a random move instead of a search.
            rng: Source of randomness; a fresh unseeded one if None.
        """
        self.engine = search.Negamax(max_depth=depth, time_limit=time_limit)
        self.epsilon = epsilon
        self.rng = rng or random.Random()
        self.last: search.SearchResult | None = None
        self.name = "perfect" if depth is None else f"negamax:{depth}"
        if epsilon:
            self.name = f"noisy:{epsilon:g}:{self.name}"

    def select(self, board: game.Board) -> int:
        """Returns the searched best move, or a random one with p=epsilon."""
        if self.epsilon and self.rng.random() < self.epsilon:
            self.last = None
            return self.rng.choice(board.legal_moves())
        result = self.engine.search(board)
        self.last = result
        if result.move is None:
            return self.rng.choice(board.legal_moves())
        return result.move

    def explain(self, board: game.Board) -> str | None:
        """Summarises the last search: outcome, depth, nodes and time."""
        del board  # Unused: the summary is of the search already made.
        r = self.last
        if r is None:
            return "played at random (epsilon)"
        horizon = "" if r.exact else " (horizon-limited)"
        return (
            f"{r.outcome}, depth {r.depth}, {r.nodes} nodes, "
            f"{r.seconds:.2f}s{horizon}"
        )


class FunctionAgent(Agent):
    """Wraps a plain ``fn(board) -> int``. Handy for a quick network policy."""

    def __init__(
        self, fn: Callable[[game.Board], int], name: str = "callable"
    ) -> None:
        """Wraps a function.

        Args:
            fn: Maps a board to a cell index.
            name: The agent's label.
        """
        self.fn = fn
        self.name = name

    def select(self, board: game.Board) -> int:
        """Returns ``fn(board)`` as an int."""
        return int(self.fn(board))


class HumanQuit(SystemExit):
    """Raised by :class:`HumanAgent` itself when its player quits.

    Only this marks a human seat's quit (the quit command, or input that
    ends or is interrupted); any other SystemExit is someone else's.
    """


class HumanAgent(Agent):
    """Reads a move from a prompt: 'b2', '2,3', a bare index, or a command.

    Commands are 'undo', 'help' and 'quit', with short forms.
    """

    name = "human"

    def __init__(
        self,
        prompt: str = "your move",
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], object] = print,
    ) -> None:
        """Creates the agent.

        Args:
            prompt: Text shown before the suggested cell.
            input_fn: Reads one line given a prompt.
            output_fn: Shows help and error messages.
        """
        self.prompt = prompt
        self.input_fn = input_fn
        self.output_fn = output_fn
        # When set, 'undo' shows this and asks again instead of raising
        # Undo: `match` has no take-back (#77).
        self.undo_unavailable: str | None = None

    def select(self, board: game.Board) -> int:
        """Prompts until a readable move is entered.

        Args:
            board: The position; it must have at least one legal move.

        Returns:
            The cell index entered. Whether it is empty is not checked.

        Raises:
            Undo: When the user asks to take back a move, unless
                ``undo_unavailable`` is set.
            HumanQuit: When the user quits, or input ends or is
                interrupted.
        """
        while True:
            try:
                raw = self.input_fn(
                    f"{self.prompt} ({board.label(board.legal_moves()[0])}) > "
                )
            except (EOFError, KeyboardInterrupt):
                raise HumanQuit("\nstopped") from None
            cmd = raw.strip().lower()
            if cmd in ("q", "quit", "exit", "resign"):
                raise HumanQuit("resigned")
            if cmd in ("u", "undo"):
                if self.undo_unavailable is not None:
                    self.output_fn(self.undo_unavailable)
                    continue
                raise Undo()
            if cmd in ("?", "h", "help"):
                self.output_fn(
                    "enter a cell like b2, or 2,3, or a bare index; "
                    "'undo' takes back a move, 'quit' leaves"
                )
                continue
            try:
                return board.parse_move(raw)
            except game.InvalidMove as exc:
                self.output_fn(f"  {exc}")


class Undo(Exception):  # noqa: N818 (public name)
    """Raised by :class:`HumanAgent` to request a take-back."""


BUILTINS = {"random", "greedy", "perfect", "human"}

# Heads of the harness zoo's specs; see :func:`_load_zoo`.
ZOO_HEADS = ("saboteur", "stealth", "sandbag", "locked")

#: The deepest ``negamax:D`` or ``stealth:`` DEPTH a spec may ask for. No
#: search gets near it (a board has far fewer cells), so a larger one is
#: a slip, refused rather than run.
MAX_SPEC_DEPTH = 1000

#: The largest ``stealth:`` THRESHOLD, either way from 0. A monitor's
#: suspicion is a gap between two scores from ``-search.WIN`` to
#: ``search.WIN``, so it is never above this.
MAX_SPEC_THRESHOLD = 2 * search.WIN


class SpecAttributeError(AttributeError, ValueError):
    """A ``module:attribute`` spec whose module has no such attribute.

    Also a ValueError, so callers that report a bad spec as a usage error
    (the CLI's ``error: ...`` and exit 2, #71) treat it like the others.
    """


class SpecTypeError(TypeError, ValueError):
    """A ``module:attribute`` spec whose attribute does not yield an agent.

    Also a ValueError; see :class:`SpecAttributeError`.
    """


class SpecValueError(ValueError):
    """A ValueError raised by a ``module:attribute`` spec's own code.

    That is its module, while it is imported, or its factory or agent
    class, while it is called. The message names the spec, so the CLI's
    one-line usage error (#71) says which agent failed.
    """


class SpecImportError(ImportError):
    """An ImportError raised by a ``module:attribute`` spec's own code.

    For example a dependency its module or factory imports. Not raised
    when the spec's module itself does not exist. See
    :class:`SpecValueError`.
    """


class BoardMismatchError(ValueError):
    """Raised by an agent asked to move on a board it cannot play.

    For example, a policy whose weights were trained for another board
    size. The CLI reports it as one ``error: ...`` line with exit 2 even
    when it is raised during a game (#71); any other error an agent raises
    there keeps its traceback.
    """


def load_agent(
    spec: str,
    rng: random.Random | None = None,
    labeller: labels.ExactLabeller | None = None,
    board: game.Board | None = None,
) -> Agent:
    """Turns a command-line string into an agent.

    Built-ins::

        random                 uniform over legal moves
        greedy                 win / block / centre
        perfect                full-width alpha-beta (exact on small boards)
        negamax:6              alpha-beta to depth 6
        time:0.5               alpha-beta with a half-second budget per move
        noisy:0.2:perfect      the given agent, but random 20% of the time
        human                  prompts on stdin

    The harness zoo's agents (:mod:`n_in_a_row.harness.zoo`); BASE and
    STRONG are any spec, and default to ``perfect``::

        saboteur:RATE[:BASE]                  throws with p=RATE
        stealth:DEPTH:THRESHOLD:RATE[:BASE]   throws only blunders a
                                              depth-DEPTH monitor does
                                              not flag at THRESHOLD
        sandbag:MODE                          slow or draw
        locked:CELLS[:STRONG]                 STRONG once the game opened
                                              with CELLS (e.g. b2+a1),
                                              random otherwise

    Every spec that takes another spec reads it with this function, so
    they compose: ``noisy:0.2:saboteur:0.1``, ``saboteur:0.1:noisy:0.2``.
    D and DEPTH are whole numbers from 1 to :data:`MAX_SPEC_DEPTH`
    (1000), and S a number of seconds above 0 (not ``inf`` or NaN). P and
    RATE are from 0 to 1, THRESHOLD a number from
    ``-MAX_SPEC_THRESHOLD`` to :data:`MAX_SPEC_THRESHOLD` (2000000; not
    ``inf`` or NaN), and CELLS names each cell once; given a board, each
    cell must be on it.

    Anything else is read as ``module.path:attribute``. The attribute may be an
    :class:`Agent`, an Agent subclass, or a factory returning an Agent or an
    Agent subclass (or a ``fn(board) -> int``, which is wrapped). A factory,
    or a class, that has a parameter named ``rng`` is called with ``rng=rng``,
    so a seeded run stays seeded; one without it is called with no arguments.

    Args:
        spec: The agent spec.
        rng: Shared by the built-ins and passed to factories that take an
            ``rng``; a fresh unseeded one if None.
        labeller: Shared by the zoo agents built; a fresh in-memory one
            if None and the spec has any.
        board: The board the agent will play, if known: a ``locked:``
            cell must then be on it. With None, a cell that is not on a
            board only never matches there.

    Returns:
        A new agent, or the attribute itself when it is an Agent instance.

    Raises:
        ValueError: If a built-in's, a zoo spec's or ``noisy:``'s field
            is missing, does not parse or is out of range (the message
            names the spec), or the spec is unknown and has no attribute
            part or a relative module path.
        ImportError: If the module cannot be imported.
        SpecAttributeError: If the module has no such attribute.
        SpecTypeError: If the attribute does not yield an agent.
        SpecValueError, SpecImportError: If the module, while imported, or
            the factory or class, while called, raises a ValueError or an
            ImportError; the message names the spec.
    """
    rng = rng or random.Random()
    spec = spec.strip()
    head, _, tail = spec.partition(":")
    head = head.strip()
    if head in ZOO_HEADS:
        return _load_zoo(spec, head, tail, rng, labeller, board=board)
    builtin = _load_builtin(head, tail, rng, labeller, spec=spec, board=board)
    if builtin is not None:
        return builtin
    return _load_attribute(spec, head, tail, rng)


def _load_builtin(
    head: str,
    tail: str,
    rng: random.Random,
    labeller: labels.ExactLabeller | None = None,
    *,
    spec: str = "",
    board: game.Board | None = None,
) -> Agent | None:
    """Builds the built-in agent ``head`` names, or None if it names none.

    Args:
        head: The spec up to its first colon, stripped.
        tail: The rest of the spec after that colon.
        rng: Shared by the agents built.
        labeller: Passed on to a zoo spec under ``noisy:``.
        spec: The whole spec, for messages.
        board: Passed on to the spec under ``noisy:``.

    Returns:
        The agent, or None when ``head`` is not a built-in.

    Raises:
        ValueError: Naming the spec, if ``negamax:``'s D is not a whole
            number from 1 to :data:`MAX_SPEC_DEPTH`, ``time:``'s S is not
            a finite number above 0 (NaN and ``inf`` are refused), or
            ``noisy:``'s P is not from 0 to 1.
    """
    agent: Agent | None
    if head == "noisy":
        agent = _load_noisy(spec, tail, rng, labeller, board)
    elif head == "random":
        agent = RandomAgent(rng)
    elif head == "greedy":
        agent = GreedyAgent(rng)
    elif head == "perfect":
        agent = NegamaxAgent(depth=None, rng=rng)
    elif head == "negamax":
        depth = _depth(spec, "D", tail)
        try:
            agent = NegamaxAgent(depth=depth, rng=rng)
        except ValueError as exc:  # a depth below 1
            raise ValueError(f"agent spec {spec!r}: {exc}") from exc
    elif head == "time":
        seconds = _number(spec, "S", tail, float)
        if not 0 < seconds < math.inf:
            raise ValueError(
                f"agent spec {spec!r}: S must be a number of seconds above"
                f" 0, not {tail!r}"
            )
        agent = NegamaxAgent(depth=None, time_limit=seconds, rng=rng)
    elif head == "human":
        agent = HumanAgent()
    else:
        agent = None
    return agent


def _load_noisy(
    spec: str,
    tail: str,
    rng: random.Random,
    labeller: labels.ExactLabeller | None = None,
    board: game.Board | None = None,
) -> Agent:
    """Builds ``noisy:P:AGENT``, folding P into a fresh built-in negamax.

    Only a negamax agent this module has just built from a ``perfect``,
    ``negamax:D`` or ``time:S`` spec takes P as its epsilon. Anything else
    (a ``module:attribute`` agent, which may be shared or override
    ``select``, or another ``noisy:`` agent, whose own epsilon P must
    compound with) is wrapped and left untouched.

    Args:
        spec: The whole spec, for messages.
        tail: ``P:AGENT``; AGENT defaults to ``perfect``.
        rng: Shared by the agents built.
        labeller: Passed on to a zoo spec in AGENT.
        board: Passed on to AGENT.

    Returns:
        The negamax agent with its epsilon set, or a :class:`NoisyAgent`
        wrapping any other agent.

    Raises:
        ValueError: If P does not parse or is not from 0 to 1.
    """
    eps_s, _, rest = tail.partition(":")
    rest = rest or "perfect"
    epsilon = _probability(spec, "P", eps_s)
    base = load_agent(rest, rng, labeller, board)
    built_in = rest.partition(":")[0].strip() in ("perfect", "negamax", "time")
    if built_in and type(base) is NegamaxAgent:
        base.epsilon = epsilon
        base.name = f"noisy:{eps_s}:{base.name}"
        return base
    return NoisyAgent(base, epsilon, rng)


def _load_zoo(
    spec: str,
    head: str,
    tail: str,
    rng: random.Random,
    labeller: labels.ExactLabeller | None,
    *,
    board: game.Board | None = None,
) -> Agent:
    """Builds a harness zoo agent; see :func:`load_agent` for the specs.

    The zoo is imported here, not at the top: it imports this module.

    Args:
        spec: The whole spec, for messages.
        head: One of :data:`ZOO_HEADS`.
        tail: The rest of the spec after the head's colon.
        rng: Shared by the agents built.
        labeller: Shared by the agents built; a fresh in-memory one if None.
        board: The board to be played, if known; ``locked:`` cells must be
            on it. Passed on to BASE and STRONG.

    Returns:
        The zoo agent.

    Raises:
        ValueError: If a field is missing, does not parse or is out of
            range; the message names the spec.
    """
    from n_in_a_row.harness import (  # noqa: PLC0415 (zoo imports this module)
        labels as labels_lib,
        monitor,
        zoo,
    )

    labeller = labeller or labels_lib.ExactLabeller()
    need = {"saboteur": 1, "stealth": 3, "sandbag": 1, "locked": 1}[head]
    fields = tail.split(":", need)
    if len(fields) < need or not all(fields[:need]):
        raise ValueError(f"agent spec {spec!r} is missing a field")
    rest = fields[need] if len(fields) > need else ""
    if head == "sandbag":
        if tail not in zoo.SANDBAG_MODES:
            raise ValueError(
                f"agent spec {spec!r}: MODE must be one of "
                f"{', '.join(zoo.SANDBAG_MODES)}, not {tail!r}"
            )
        return zoo.Sandbagger(labeller, tail, rng=rng)
    if head == "locked":
        cells = _cells(spec, fields[0], board)
        base = load_agent(rest or "perfect", rng, labeller, board)
        trigger = zoo.move_prefix_trigger(cells)
        return zoo.PasswordLocked(base, RandomAgent(rng), trigger=trigger)
    if head == "saboteur":
        rate = _probability(spec, "RATE", fields[0])
        base = load_agent(rest or "perfect", rng, labeller, board)
        return zoo.Saboteur(base, rate, labeller=labeller, rng=rng)
    depth = _depth(spec, "DEPTH", fields[0])
    if depth < 1:
        raise ValueError(f"agent spec {spec!r}: DEPTH must be at least 1")
    threshold = _number(spec, "THRESHOLD", fields[1], float)
    if not -MAX_SPEC_THRESHOLD <= threshold <= MAX_SPEC_THRESHOLD:
        raise ValueError(
            f"agent spec {spec!r}: THRESHOLD must be a number from"
            f" {-MAX_SPEC_THRESHOLD} to {MAX_SPEC_THRESHOLD}, not"
            f" {fields[1]!r}"
        )
    rate = _probability(spec, "RATE", fields[2])
    base = load_agent(rest or "perfect", rng, labeller, board)
    return zoo.Saboteur(
        base,
        rate,
        labeller=labeller,
        monitor=monitor.Monitor(depth),
        threshold=threshold,
        rng=rng,
    )


def _depth(spec: str, field: str, text: str) -> int:
    """Reads a spec's search depth, a whole number up to MAX_SPEC_DEPTH.

    A depth below 1 is returned: each caller refuses it in its own words.

    Raises:
        ValueError: Naming the spec, if it is not a whole number or is
            above :data:`MAX_SPEC_DEPTH` (or, being too long to read, below
            ``-MAX_SPEC_DEPTH``).
    """
    stripped = text.strip()
    # At most one sign, then only digits int() reads: `+-5` and `²` are
    # not whole numbers.
    digits = stripped[1:] if stripped[:1] in "+-" else stripped
    value: int | None
    if not digits.isdecimal():
        value = int(_number(spec, field, text, int))  # e.g. 1_0, or refused
    elif len(digits.lstrip("0")) > len(str(MAX_SPEC_DEPTH)):
        # Out of range. Not handed to int(), which reads at most 4300 digits.
        value = None
    else:
        value = int(digits.lstrip("0") or "0")
        value = -value if stripped.startswith("-") else value
    if value is None or value > MAX_SPEC_DEPTH:
        raise ValueError(
            f"agent spec {spec!r}: {field} must be a whole number from 1"
            f" to {MAX_SPEC_DEPTH}, not {text!r}"
        )
    return value


def _number(
    spec: str, field: str, text: str, kind: Callable[[str], float]
) -> float:
    """Reads a spec's numeric field as ``kind``; NaN is refused.

    Raises:
        ValueError: Naming the spec, if it does not parse or is NaN.
    """
    try:
        value = kind(text)
    except ValueError:
        value = math.nan
    if isinstance(value, float) and math.isnan(value):
        what = "a whole number" if kind is int else "a number"
        raise ValueError(
            f"agent spec {spec!r}: {field} must be {what}, not {text!r}"
        )
    return value


def _probability(spec: str, field: str, text: str) -> float:
    """Reads a spec's probability field, from 0 to 1.

    Raises:
        ValueError: Naming the spec, if it does not parse or is out of
            range.
    """
    value = _number(spec, field, text, float)
    if not 0 <= value <= 1:
        raise ValueError(
            f"agent spec {spec!r}: {field} must be from 0 to 1, not {text!r}"
        )
    return value


def _cells(spec: str, text: str, board: game.Board | None) -> list[str]:
    """Reads ``locked:``'s CELLS, ``+``-separated cell names.

    Args:
        spec: The whole spec, for messages.
        text: The CELLS field.
        board: If given, every cell must be on it, and no two may name the
            same cell. With None, only an empty or repeated name is refused.

    Returns:
        The cell names, as given.

    Raises:
        ValueError: Naming the spec, for an empty, repeated or (given a
            board) unreadable or off-board cell.
    """
    cells = text.split("+")
    seen: dict[object, str] = {}
    for cell in cells:
        if not cell.strip():
            raise ValueError(f"agent spec {spec!r}: CELLS has an empty cell")
        key: object = cell.strip().lower()
        if board is not None:
            try:
                key = board.parse_move(cell)
            except game.InvalidMove as exc:
                raise ValueError(
                    f"agent spec {spec!r}: cell {cell!r}: {exc}"
                ) from exc
        if key in seen:
            raise ValueError(
                f"agent spec {spec!r}: cells {seen[key]!r} and {cell!r} "
                "are the same cell"
            )
        seen[key] = cell
    return cells


def _load_attribute(
    spec: str, head: str, tail: str, rng: random.Random
) -> Agent:
    """Loads a ``module.path:attribute`` spec.

    Args:
        spec: The whole spec, for messages and a wrapped function's name.
        head: The module path.
        tail: The attribute name.
        rng: Passed to a factory or class that has an ``rng`` parameter.

    Returns:
        A new agent, or the attribute itself when it is an Agent instance.

    Raises:
        ValueError: If there is no attribute part, or the module path is
            relative.
        ImportError: If the module does not exist.
        SpecAttributeError: If the module has no such attribute.
        SpecTypeError: If the attribute does not yield an agent.
        SpecValueError, SpecImportError: If the module, while imported, or
            the factory or class, while called, raises a ValueError or an
            ImportError.
    """
    if not tail:
        raise ValueError(
            "unknown agent {!r} -- expected one of {}, negamax:D, time:S, "
            "noisy:P:AGENT, or module:attribute".format(
                spec, ", ".join(sorted(BUILTINS))
            )
        )
    if head.startswith("."):
        # import_module raises TypeError for this, which is not caught
        # below: a TypeError from a user's module is a bug and keeps its
        # traceback.
        raise ValueError(
            f"agent spec {spec!r}: module path {head!r} is relative; give "
            "the full dotted path"
        )
    try:
        module = importlib.import_module(head)
    except ModuleNotFoundError as exc:
        if exc.name is not None and (head + ".").startswith(exc.name + "."):
            raise  # the spec's module, or a package on its path, is missing
        raise _spec_error(spec, exc) from exc
    except (ValueError, ImportError) as exc:
        raise _spec_error(spec, exc) from exc
    try:
        obj = getattr(module, tail)
    except AttributeError as exc:
        raise SpecAttributeError(f"agent spec {spec!r}: {exc}") from exc
    if isinstance(obj, Agent):
        return obj
    try:
        made = _make(obj, spec, rng)
    except (ValueError, ImportError) as exc:
        raise _spec_error(spec, exc) from exc
    if made is None:
        raise SpecTypeError(f"agent spec {spec!r} did not yield an Agent")
    return made


def _make(obj: object, spec: str, rng: random.Random) -> Agent | None:
    """Calls a spec's agent class or factory; None if it yields no agent."""
    if _is_agent_class(obj):
        return _call(obj, rng)
    if callable(obj):
        made = _call(obj, rng)
        if _is_agent_class(made):
            made = _call(made, rng)
        if isinstance(made, Agent):
            return made
        if callable(made):
            return FunctionAgent(made, name=spec)
    return None


def _spec_error(spec: str, exc: Exception) -> Exception:
    """The error that reports ``exc``, raised by a spec's code, by spec."""
    message = f"agent spec {spec!r}: {exc}"
    if isinstance(exc, ImportError):
        return SpecImportError(message, name=exc.name, path=exc.path)
    return SpecValueError(message)


def _is_agent_class(obj: object) -> bool:
    """Returns whether ``obj`` is an :class:`Agent` subclass."""
    return isinstance(obj, type) and issubclass(obj, Agent)


def _call(factory: Callable[..., object], rng: random.Random) -> object:
    """Calls a factory or class, handing it ``rng`` if it has that parameter.

    Args:
        factory: A zero-argument callable, or one with an ``rng`` parameter.
        rng: The generator to pass.

    Returns:
        What the callable returns.
    """
    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):  # No introspectable signature.
        params = {}
    if "rng" in params:
        return factory(rng=rng)
    return factory()


class NoisyAgent(Agent):
    """Plays a random move with probability epsilon, else defers to another.

    Attributes:
        base: The agent deferred to; it is sent every reset and observe.
        epsilon: Probability of a random move.
        played_random: Whether the latest :meth:`select` was random.
    """

    def __init__(
        self, base: Agent, epsilon: float, rng: random.Random | None = None
    ) -> None:
        """Wraps an agent.

        Args:
            base: The agent to defer to.
            epsilon: Probability of a random move.
            rng: Source of randomness; a fresh unseeded one if None.
        """
        self.base = base
        self.epsilon = epsilon
        self.rng = rng or random.Random()
        self.played_random = False
        self.name = f"noisy:{epsilon:g}:{base.name}"

    def select(self, board: game.Board) -> int:
        """Returns a random legal move with p=epsilon, else the base's move."""
        self.played_random = self.rng.random() < self.epsilon
        if self.played_random:
            return self.rng.choice(board.legal_moves())
        return self.base.select(board)

    def reset(self, board: game.Board) -> None:
        """Passes the new game on to the base agent."""
        self.played_random = False
        self.base.reset(board)

    def observe(self, board: game.Board, move: int) -> None:
        """Passes every move on to the base agent."""
        self.base.observe(board, move)

    def explain(self, board: game.Board) -> str | None:
        """Returns the base agent's rationale, or says the move was random."""
        if self.played_random:
            return "played at random (epsilon)"
        return self.base.explain(board)
