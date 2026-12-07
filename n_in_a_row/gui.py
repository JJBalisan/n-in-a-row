"""Tkinter front end, built on the same engine the CLI and the RL env use.

Nothing here knows how an opponent decides anything -- it only calls
``select(board)``, so your network drops in exactly where 'perfect' sits.

Example:
    python3 -m n_in_a_row.gui --size 5 --k 4 --opponent negamax:5
    python3 -m n_in_a_row.gui --opponent mynet:agent
"""

from __future__ import annotations

import argparse
import contextlib
import queue
import random
import threading
import time

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "tkinter is not available for this interpreter.\n"
        "  macOS/Homebrew:  brew install python-tk\n"
        "  Debian/Ubuntu:   sudo apt install python3-tk\n"
        "The CLI (python3 -m n_in_a_row) needs no extra packages."
    ) from exc

from n_in_a_row import agents, game, search, shape_args, version

# Longest spinbox text handed to Tcl (the spinboxes allow 15; 12 leaves room
# for padding, a sign or leading zeros).
_MAX_NUMBER_CHARS = 12

# The shapes the window plays: rows and cols in MIN_SIDE..MAX_SIDE, and k
# from MIN_K up to the longer side. main() refuses any other (#41).
MIN_SIDE = 3
MAX_SIDE = 15
MIN_K = 2

BG = "#12150F"
GRID = "#3A4235"
CELL = "#191D16"
CELL_HOVER = "#212619"
INK = "#E7EBDD"
MUTED = "#8B9382"
X_COLOR = "#7FD1E0"
O_COLOR = "#EC9455"
WIN_COLOR = "#93D6A5"
GOOD = "#7FBE94"
EVEN = "#8B9382"
BAD = "#DE7B66"

PRESETS = [
    "human",
    "random",
    "greedy",
    "perfect",
    "negamax:4",
    "negamax:6",
    "time:1.0",
    "noisy:0.2:perfect",
]


class TicTacToeGUI:
    """The game window: controls, board canvas and status line.

    Engine moves and the solver overlay are computed on worker threads and
    handed back through ``queue``, which :meth:`_poll` drains on the Tk
    thread.

    Attributes:
        root: The Tk root window.
        board: The position on screen.
        agent: The opponent, or None when two humans share the board.
        human_side: The side the human plays against an agent.
        thinking: True while the opponent's move is being computed.
        generation: Bumped by every new game or restart; an engine move
            computed under an older generation is stale and dropped.
        agent_lock: Held by a worker while it asks ``agent`` for a move.
            Every game that uses the same agent object shares one lock.
        solver_values: Per-move solver results for the overlay.
        solver_engine: The one engine every overlay read uses. Its search
            state is instance-wide, so reads take turns: see
            :meth:`_read_position`.
        why: The engine's explanation of its last move, shown while the
            board is still at the position that move produced.
        why_ply: The ply count of that position.
    """

    def __init__(
        self,
        root: tk.Tk,
        rows: int,
        cols: int,
        k: int,
        *,
        opponent_spec: str,
        human_side: int,
        show_solver: bool,
        seed: int | None = None,
    ) -> None:
        """Builds the window and starts the first game.

        Args:
            root: The Tk root window.
            rows: Board height.
            cols: Board width.
            k: Stones in a row needed to win.
            opponent_spec: Agent spec for the opponent, or 'human'.
            human_side: X or O.
            show_solver: Start with the solver overlay on.
            seed: Seeds the opponent's randomness.
        """
        self.root = root
        self.rng = random.Random(seed)
        self.board = game.Board(rows, cols, k)
        self.opponent_spec = opponent_spec
        self.human_side = human_side
        self.agent: agents.Agent | None = None
        self.thinking = False
        self.generation = 0
        self.agent_lock = threading.Lock()
        self._agent_locks: dict[int, tuple[object, threading.Lock]] = {}
        self.queue: queue.Queue = queue.Queue()
        self.solver_values: dict[int, object] = {}
        self.why = ""
        self.why_ply = -1
        self.solver_engine = search.Negamax(max_depth=None, time_limit=2.0)
        # Each request for an overlay read bumps _overlay_read, which
        # cancels any older read; _overlay_thread is the latest worker.
        self._overlay_read = 0
        self._overlay_thread: threading.Thread | None = None
        self.hover: int | None = None

        root.title("n-in-a-row")
        root.configure(bg=BG)
        root.minsize(520, 620)

        self._build_controls()
        self._build_board()
        self._build_status()

        self.show_solver = tk.BooleanVar(value=show_solver)
        self.solver_check.configure(variable=self.show_solver)
        self.show_solver.trace_add(
            "write", lambda *_: self.new_game(keep_position=True)
        )

        self.new_game()
        if self.opp_var.get().strip() != "human" and self.agent is None:
            # The command line's opponent failed to load (new_game showed
            # why) and there is no previous game to keep (#64): start one
            # against "perfect", as before. Unchanged pending a decision.
            self.opp_var.set("perfect")
            self.new_game()
        self.root.after(60, self._poll)

    # ---- widgets --------------------------------------------------------

    def _build_controls(self) -> None:
        style = ttk.Style()
        with contextlib.suppress(tk.TclError):
            style.theme_use("clam")
        style.configure("T.TFrame", background=BG)
        style.configure(
            "T.TLabel", background=BG, foreground=MUTED, font=("Helvetica", 11)
        )
        style.configure(
            "T.TCheckbutton",
            background=BG,
            foreground=MUTED,
            font=("Helvetica", 11),
        )
        style.map(
            "T.TCheckbutton",
            background=[("active", BG)],
            foreground=[("active", INK)],
        )

        bar = ttk.Frame(self.root, style="T.TFrame", padding=(16, 14, 16, 6))
        bar.pack(fill="x")

        def label(parent: tk.Misc, text: str) -> ttk.Label:
            return ttk.Label(parent, text=text, style="T.TLabel")

        row1 = ttk.Frame(bar, style="T.TFrame")
        row1.pack(fill="x", pady=(0, 8))
        label(row1, "rows").pack(side="left")
        self.rows_var = tk.IntVar(value=self.board.rows)
        tk.Spinbox(
            row1,
            from_=MIN_SIDE,
            to=MAX_SIDE,
            width=3,
            textvariable=self.rows_var,
            bg=CELL,
            fg=INK,
            buttonbackground=GRID,
            relief="flat",
            highlightthickness=0,
            insertbackground=INK,
        ).pack(side="left", padx=(6, 14))
        label(row1, "cols").pack(side="left")
        self.cols_var = tk.IntVar(value=self.board.cols)
        tk.Spinbox(
            row1,
            from_=MIN_SIDE,
            to=MAX_SIDE,
            width=3,
            textvariable=self.cols_var,
            bg=CELL,
            fg=INK,
            buttonbackground=GRID,
            relief="flat",
            highlightthickness=0,
            insertbackground=INK,
        ).pack(side="left", padx=(6, 14))
        label(row1, "in a row").pack(side="left")
        self.k_var = tk.IntVar(value=self.board.k)
        tk.Spinbox(
            row1,
            from_=MIN_K,
            to=MAX_SIDE,
            width=3,
            textvariable=self.k_var,
            bg=CELL,
            fg=INK,
            buttonbackground=GRID,
            relief="flat",
            highlightthickness=0,
            insertbackground=INK,
        ).pack(side="left", padx=(6, 0))

        row2 = ttk.Frame(bar, style="T.TFrame")
        row2.pack(fill="x")
        label(row2, "opponent").pack(side="left")
        self.opp_var = tk.StringVar(value=self.opponent_spec)
        combo = ttk.Combobox(
            row2,
            textvariable=self.opp_var,
            width=18,
            values=PRESETS
            + (
                [self.opponent_spec]
                if self.opponent_spec not in PRESETS
                else []
            ),
        )
        combo.pack(side="left", padx=(6, 14))
        label(row2, "you play").pack(side="left")
        self.side_var = tk.StringVar(
            value="X" if self.human_side == game.X else "O"
        )
        ttk.Combobox(
            row2,
            textvariable=self.side_var,
            width=3,
            values=["X", "O"],
            state="readonly",
        ).pack(side="left", padx=(6, 14))

        tk.Button(
            row2,
            text="New game",
            command=self.new_game,
            bg=CELL,
            fg=INK,
            activebackground=GRID,
            activeforeground=INK,
            relief="flat",
            highlightthickness=0,
            padx=12,
            pady=3,
        ).pack(side="right")
        tk.Button(
            row2,
            text="Undo",
            command=self.undo,
            bg=CELL,
            fg=MUTED,
            activebackground=GRID,
            activeforeground=INK,
            relief="flat",
            highlightthickness=0,
            padx=12,
            pady=3,
        ).pack(side="right", padx=(0, 8))

        row3 = ttk.Frame(bar, style="T.TFrame")
        row3.pack(fill="x", pady=(8, 0))
        self.solver_check = ttk.Checkbutton(
            row3, text="show the solver's read", style="T.TCheckbutton"
        )
        self.solver_check.pack(side="left")

    def _build_board(self) -> None:
        wrap = tk.Frame(self.root, bg=BG)
        wrap.pack(fill="both", expand=True, padx=16, pady=8)
        self.canvas = tk.Canvas(wrap, bg=BG, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.draw())
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Leave>", lambda _e: self._set_hover(None))

    def _build_status(self) -> None:
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=16, pady=(0, 14))
        self.status = tk.Label(
            bar, text="", bg=BG, fg=INK, anchor="w", font=("Helvetica", 13)
        )
        self.status.pack(side="left")
        self.detail = tk.Label(
            bar, text="", bg=BG, fg=MUTED, anchor="e", font=("Helvetica", 11)
        )
        self.detail.pack(side="right")

    # ---- game flow ------------------------------------------------------

    def new_game(self, keep_position: bool = False) -> None:
        """Starts a game from the controls, or refreshes the current one.

        Args:
            keep_position: Keep the board and opponent; only clear the
                overlay and restart background work.
        """
        if not keep_position:
            # Read the controls before touching the current game: a cleared
            # or garbled spinbox must leave it, and any engine move it is
            # waiting for, exactly as they were.
            try:
                rows, cols, k = self._board_spec()
            except (tk.TclError, ValueError, OverflowError):
                messagebox.showerror(
                    "Cannot start a new game",
                    "Rows, cols and in a row must be whole numbers.",
                )
                return
            # Load the opponent before touching the current game too: a spec
            # that fails to load leaves the previous game and opponent as
            # they were, after the dialog (#64).
            spec = self.opp_var.get().strip() or "perfect"
            try:
                agent = (
                    None
                    if spec == "human"
                    else agents.load_agent(
                        spec, self.rng, board=game.Board(rows, cols, k)
                    )
                )
            except Exception as exc:  # noqa: BLE001 - shown in a dialog
                messagebox.showerror("Cannot load opponent", str(exc))
                return
        # A worker still thinking about the old game cannot be stopped, so
        # its move must not land on this one. Bump before changing the
        # board. The error dialogs above come before the bump: a Tk timer
        # (_poll among them) firing under one still belongs to the old
        # game, which they keep.
        self.generation += 1
        self.thinking = False
        self.why = ""
        if not keep_position:
            # Show the size actually played, not what was typed.
            self.rows_var.set(rows)
            self.cols_var.set(cols)
            self.k_var.set(k)
            self.board = game.Board(rows, cols, k)
            self.opponent_spec = spec
            self.human_side = game.X if self.side_var.get() == "X" else game.O
            self.agent = agent
            self.agent_lock = self._lock_for(self.agent)
        self.solver_values = {}
        self.draw()
        self.after_move()

    def _lock_for(self, agent: agents.Agent | None) -> threading.Lock:
        """Returns the lock for asking ``agent`` for a move.

        ``load_agent("mod:attr")`` can return one module-level instance to
        every game, so a replaced game's worker may still be inside
        ``select`` on the agent the new game uses: the lock belongs to the
        agent, not the game. Only locks a worker holds are kept besides
        this agent's; a worker still waiting for a dropped one belongs to a
        replaced game and skips its search.

        Args:
            agent: The new game's opponent, or None.

        Returns:
            The lock every worker for this agent object takes.
        """
        self._agent_locks = {
            key: (held, lock)
            for key, (held, lock) in self._agent_locks.items()
            if held is agent or lock.locked()
        }
        # Each entry keeps its agent alive, so its id cannot be reused.
        entry = self._agent_locks.setdefault(
            id(agent), (agent, threading.Lock())
        )
        return entry[1]

    def _board_spec(self) -> tuple[int, int, int]:
        """Reads rows, cols and k from the spinboxes, clamped to range.

        Returns:
            A (rows, cols, k) tuple.

        Raises:
            tk.TclError: A spinbox does not hold a whole number.
        """
        rows = max(MIN_SIDE, min(MAX_SIDE, self._whole(self.rows_var)))
        cols = max(MIN_SIDE, min(MAX_SIDE, self._whole(self.cols_var)))
        k = max(MIN_K, min(max(rows, cols), self._whole(self.k_var)))
        return rows, cols, k

    def _whole(self, var: tk.IntVar) -> int:
        """Reads a spinbox's variable as a whole number.

        ``IntVar.get()`` falls back to a float and truncates it, so 4.9
        would quietly become 4; Tcl's own integer parse refuses it.

        Args:
            var: The spinbox's variable.

        Returns:
            Its value.

        Raises:
            tk.TclError: The variable does not hold a whole number.
            ValueError: The text is longer than any size could need; Tcl's
                integer parse is quadratic in the digit count, so it is
                refused before it reaches Tcl.
        """
        text = str(self.root.globalgetvar(str(var))).strip()
        if len(text) > _MAX_NUMBER_CHARS:
            raise ValueError("number too long")
        return self.root.tk.getint(text)

    def undo(self) -> None:
        """Takes back the last move, or the last two against an agent."""
        if self.thinking:
            return
        steps = 1 if self.agent is None else 2
        for _ in range(steps):
            if self.board.ply:
                self.board.pop()
        self.solver_values = {}
        self.draw()
        self.after_move()

    def human_to_move(self) -> bool:
        """Whether a click should place a stone now."""
        if self.board.is_terminal or self.thinking:
            return False
        return self.agent is None or self.board.to_move == self.human_side

    def on_click(self, event: tk.Event) -> None:
        """Plays the clicked cell if it is the human's turn and it is empty."""
        if not self.human_to_move():
            return
        idx = self.cell_at(event.x, event.y)
        if idx is None or self.board.cells[idx] != game.EMPTY:
            return
        self.board.push(idx)
        self.solver_values = {}
        self.draw()
        self.after_move()

    def on_motion(self, event: tk.Event) -> None:
        """Highlights the cell under the pointer when a click would play it."""
        self._set_hover(
            self.cell_at(event.x, event.y) if self.human_to_move() else None
        )

    def _set_hover(self, idx: int | None) -> None:
        if idx is not None and self.board.cells[idx] != game.EMPTY:
            idx = None
        if idx != self.hover:
            self.hover = idx
            self.draw()

    def after_move(self) -> None:
        """Kick off whatever background work the new position calls for."""
        # Whatever this position calls for, an overlay read of an older
        # one is no longer wanted: cancel it.
        self._overlay_read += 1
        if self.board.is_terminal:
            self.draw()
            return
        if self.agent is not None and self.board.to_move != self.human_side:
            self.thinking = True
            self.draw()
            # The worker gets its own board and this game's agent, so nothing
            # it reads changes under it.
            threading.Thread(
                target=self._think,
                args=(
                    self.generation,
                    self.board.copy(),
                    self.agent,
                    self.agent_lock,
                ),
                daemon=True,
            ).start()
        elif self.show_solver.get():
            worker = threading.Thread(
                target=self._read_position,
                args=(
                    self.generation,
                    self.board.copy(),
                    self._overlay_read,
                    self._overlay_thread,
                ),
                daemon=True,
            )
            worker.start()
            # Only a started worker may be joined by the next read.
            self._overlay_thread = worker

    def _think(
        self,
        generation: int,
        board: game.Board,
        agent: agents.Agent,
        lock: threading.Lock,
    ) -> None:
        started = time.perf_counter()
        try:
            # An overlay toggle restarts the think with the same agent while
            # the worker it replaced may still be running, and a shared
            # agent can outlive its game: they take turns. A worker whose
            # game was replaced while it waited skips the search, so quick
            # toggles queue no searches whose moves would be dropped.
            with lock:
                if generation != self.generation:
                    return
                move = agent.select(board)
                why = agent.explain(board)
        except Exception as exc:  # noqa: BLE001 - sent to the queue
            self.queue.put(("error", generation, str(exc)))
            return
        # Keep a slow-looking engine from feeling instant and a fast one from
        # flickering the board out from under the click.
        remaining = 0.22 - (time.perf_counter() - started)
        if remaining > 0:
            time.sleep(remaining)
        self.queue.put(("move", generation, move, why))

    def _read_position(
        self,
        generation: int,
        snapshot: game.Board,
        read: int,
        previous: threading.Thread | None,
    ) -> None:
        """Reads the solver values of one position and queues them.

        One read searches at a time: the engine's search state is shared.
        A newer request (see :meth:`after_move`) cancels this read, which
        stops at the engine's next cancel check. Each read first waits for
        the worker before it, and so for every older one, to finish; a
        read cancelled while it waits never starts.

        Every empty board hashes to 0 and ``k`` is not hashed, so the read
        is tagged with the game it belongs to, the board's shape and k, its
        hash and its request number; :meth:`_poll` drops it unless all four
        still match, so a cancelled read is never drawn.

        Args:
            generation: The game's generation when the read was asked for.
            snapshot: A private copy of the position to read.
            read: The request number, ``_overlay_read`` when it was asked
                for.
            previous: The worker started for the request before this one,
                or None.
        """

        def cancelled() -> bool:
            return read != self._overlay_read

        if previous is not None:
            previous.join()
        if cancelled():
            return
        engine = self.solver_engine
        engine.cancelled = cancelled
        try:
            values = engine.evaluate_moves(snapshot)
        except Exception:  # noqa: BLE001 - the overlay is best-effort
            return  # SearchCancelled included
        finally:
            engine.cancelled = None
        if cancelled():
            return
        self.queue.put(
            ("solver", generation, snapshot.spec, snapshot.hash, values, read)
        )

    def _poll(self) -> None:
        try:
            while True:
                item = self.queue.get_nowait()
                if item[0] in ("move", "error") and item[1] != self.generation:
                    continue  # computed for a game since replaced
                if item[0] == "move":
                    _, _, move, why = item
                    self.thinking = False
                    if (
                        not self.board.is_terminal
                        and self.board.cells[move] == game.EMPTY
                    ):
                        self.board.push(move)
                    self.why = why or ""
                    self.why_ply = self.board.ply
                    self.draw()
                    self.after_move()
                elif item[0] == "solver":
                    _, generation, spec, board_hash, values, read = item
                    if (generation, spec, board_hash, read) == (
                        self.generation,
                        self.board.spec,
                        self.board.hash,
                        self._overlay_read,
                    ):
                        self.solver_values = values
                        self.draw()
                elif item[0] == "error":
                    self.thinking = False
                    messagebox.showerror("Opponent failed", item[2])
                    self.draw()
        except queue.Empty:
            pass
        finally:
            # Re-arm even if an item raised, or the GUI waits forever.
            self.root.after(60, self._poll)

    # ---- geometry -------------------------------------------------------

    def metrics(self) -> tuple[float, float, float]:
        """Returns the board's (x offset, y offset, cell size) on the canvas."""
        w = max(self.canvas.winfo_width(), 1)
        h = max(self.canvas.winfo_height(), 1)
        cell = max(12, min(w / self.board.cols, h / self.board.rows))
        bw, bh = cell * self.board.cols, cell * self.board.rows
        return (w - bw) / 2.0, (h - bh) / 2.0, cell

    def cell_at(self, x: float, y: float) -> int | None:
        """Returns the cell under canvas point (x, y), or None if off-board."""
        ox, oy, cell = self.metrics()
        c = int((x - ox) // cell)
        r = int((y - oy) // cell)
        if 0 <= r < self.board.rows and 0 <= c < self.board.cols:
            return self.board.index(r, c)
        return None

    # ---- painting -------------------------------------------------------

    def draw(self) -> None:
        """Repaints the board, stones, overlay and status line."""
        cv = self.canvas
        cv.delete("all")
        ox, oy, cell = self.metrics()
        b = self.board
        win = set(b.win_line or ())
        pad = cell * 0.19
        lw = max(2, int(cell * 0.055))

        for i in range(b.size):
            r, c = b.coord(i)
            x0, y0 = ox + c * cell, oy + r * cell
            x1, y1 = x0 + cell, y0 + cell
            fill = CELL
            if i in win:
                fill = "#1E2A20"
            elif i == self.hover and b.cells[i] == game.EMPTY:
                fill = CELL_HOVER
            cv.create_rectangle(
                x0 + 1, y0 + 1, x1 - 1, y1 - 1, fill=fill, outline=GRID, width=1
            )

            v = b.cells[i]
            if v == game.X:
                col = WIN_COLOR if i in win else X_COLOR
                cv.create_line(
                    x0 + pad,
                    y0 + pad,
                    x1 - pad,
                    y1 - pad,
                    fill=col,
                    width=lw,
                    capstyle="round",
                )
                cv.create_line(
                    x1 - pad,
                    y0 + pad,
                    x0 + pad,
                    y1 - pad,
                    fill=col,
                    width=lw,
                    capstyle="round",
                )
            elif v == game.O:
                col = WIN_COLOR if i in win else O_COLOR
                cv.create_oval(
                    x0 + pad,
                    y0 + pad,
                    x1 - pad,
                    y1 - pad,
                    outline=col,
                    width=lw,
                )
            elif self.show_solver.get() and i in self.solver_values:
                tag, colour = self._solver_tag(self.solver_values[i])
                cv.create_text(
                    x0 + cell * 0.16,
                    y0 + cell * 0.15,
                    text=tag,
                    fill=colour,
                    anchor="nw",
                    font=("Menlo", max(8, int(cell * 0.13)), "bold"),
                )

        if b.last_move is not None and b.last_move not in win:
            r, c = b.coord(b.last_move)
            cv.create_rectangle(
                ox + c * cell + 3,
                oy + r * cell + 3,
                ox + (c + 1) * cell - 3,
                oy + (r + 1) * cell - 3,
                outline=MUTED,
                width=1,
            )
        self._update_status()

    def _solver_tag(self, result: search.SearchResult) -> tuple[str, str]:
        if not result.exact:
            return (search.format_eval(result.value), EVEN)
        score = search.decode_score(result.value)
        if score.outcome == 0:
            return ("D", EVEN)
        if score.outcome > 0:
            return (f"W{score.moves}", GOOD)
        return (f"L{score.moves}", BAD)

    def _update_status(self) -> None:
        b = self.board
        if b.is_terminal:
            if b.winner == game.DRAW:
                self.status.configure(text="Drawn.", fg=INK)
            else:
                who = (
                    "You"
                    if (self.agent is not None and b.winner == self.human_side)
                    else ("Player %s" % ("X" if b.winner == game.X else "O"))
                    if self.agent is None
                    else self.opponent_spec
                )
                line = "-".join(b.label(i) for i in b.win_line)
                self.status.configure(
                    text=f"{who} won on {line}.", fg=WIN_COLOR
                )
            self.detail.configure(text=f"{b.ply} moves")
            return
        if self.thinking:
            self.status.configure(
                text=f"{self.opponent_spec} is thinking…", fg=MUTED
            )
            return
        if self.agent is None:
            self.status.configure(
                text="Player %s to move."
                % ("X" if b.to_move == game.X else "O"),
                fg=INK,
            )
        else:
            self.status.configure(
                text="Your move (%s)."
                % ("X" if self.human_side == game.X else "O"),
                fg=INK,
            )
        if self.why and b.ply == self.why_ply:
            self.detail.configure(text=self.why)
        else:
            self.detail.configure(text=f"{b.rows}x{b.cols}, {b.k} in a row")


def main(argv: list[str] | None = None) -> int:
    """Parses arguments and runs the window until it is closed.

    Args:
        argv: Arguments without the program name; sys.argv[1:] if None.

    Returns:
        0.

    Raises:
        SystemExit: 2, with a usage error, for a board shape the window
            would not play as given (rows or cols outside 3..15, or k
            outside 2..max(rows, cols)).
    """
    p = argparse.ArgumentParser(
        prog="n-in-a-row-gui", description="Play n-in-a-row in a window."
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version.repo_version()}",
    )
    shape_args.add_args(p)
    p.add_argument(
        "--opponent",
        default="perfect",
        help="agent spec: random, greedy, perfect, negamax:D, time:S, "
        "noisy:P:AGENT, human, a zoo spec (saboteur:RATE and others), "
        "or module:attribute",
    )
    p.add_argument("--side", default="X", choices=["X", "O", "x", "o"])
    p.add_argument(
        "--solver", action="store_true", help="start with the solver overlay on"
    )
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    rows, cols, k = shape_args.requested(args)
    try:
        rows, cols, k = game.resolve_shape(rows, cols, k)
    except ValueError:
        playable = False
    else:
        playable = k >= MIN_K
    # Refuse a shape the window would not play as given: its controls
    # clamp rows and cols to 3..15 and k to 2..max(rows, cols) (#41).
    if not (
        playable
        and MIN_SIDE <= rows <= MAX_SIDE
        and MIN_SIDE <= cols <= MAX_SIDE
    ):
        with_k = "" if k is None else f" with k={k}"
        p.error(
            f"cannot play a {rows}x{cols} board{with_k}: rows and cols "
            f"must be {MIN_SIDE}..{MAX_SIDE}, and k {MIN_K}..max(rows, cols)"
        )

    root = tk.Tk()
    TicTacToeGUI(
        root,
        rows,
        cols,
        k,
        opponent_spec=args.opponent,
        human_side=game.X if args.side.upper() == "X" else game.O,
        show_solver=args.solver or (rows * cols <= 9),
        seed=args.seed,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
