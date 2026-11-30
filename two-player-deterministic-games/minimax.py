# Aliaksei Baranau

from __future__ import annotations

import logging
import time
from typing import List
import argparse
import matplotlib.pyplot as plt
import statistics


# Minimal interface stubs for the starter game framework (excluded from repository)
class Board:
    size: int
    board: list[str]
    player_chars: list[str]
    playing_now_idx: int

    def __init__(self, size: int):
        pass

    def clone(self) -> Board:
        raise NotImplementedError

    def who_is_winner(self) -> str | None:
        raise NotImplementedError

    def empty_indexes(self) -> list[int]:
        raise NotImplementedError

    def register_move(self, field_index: int) -> str:
        raise NotImplementedError


class Player:
    def __init__(self, name: str):
        self.name = name

    def bind_console(self, console) -> None:
        pass

    def make_move(self, board: Board, your_side: str) -> int:
        raise NotImplementedError


class HumanPlayer(Player):
    pass


class RandomPlayer(Player):
    pass


class Engine:
    def __init__(self, board: Board, players: List[Player]):
        pass

    def play_next_step(self) -> str | None:
        raise NotImplementedError


class Game:
    console = None
    show_board: bool = True
    suspend_after_move: bool = False

    def __init__(self, board_size: int, player1: Player, player2: Player):
        pass

    def run_game(self) -> None:
        raise NotImplementedError


class MinMaxPlayer(Player):
    """AI player using the Minimax algorithm with optional Alpha-Beta pruning.

    Attributes:
        depth_limit (int): Maximum search depth for the game tree.
        max_side (str | None): Symbol ('x' or 'o') of the maximizing player.
        pruning (bool): Whether Alpha-Beta pruning is enabled.
    """
    def __init__(self, name: str, depth_limit: int, pruning: bool = True):
        """Initializes the MinMaxPlayer instance.

        Args:
            name (str): Display name of the player.
            depth_limit (int): Maximum depth to search in the game tree.
            pruning (bool, optional): Enables Alpha-Beta pruning if True. Defaults to True.
        """
        super().__init__(name)
        self.depth_limit = depth_limit
        self.max_side = None
        self.pruning = pruning

    def make_move(self, board: Board, your_side: str) -> int:
        """Selects the optimal move for the current board state.

        Args:
            board (Board): Current state of the game board.
            your_side (str): Symbol ('x' or 'o') representing this player.

        Returns:
            int: Index of the chosen empty cell on the board.
        """
        n = board.size

        # in total we have 2 * n + 2 lines (n rows, n cols and 2 diag.)
        # so total gain in all unwon lines is (2 * n + 2) * (10 ^ (n - 2))
        # because line with n - 1 symbols gives us the score of 10 ^ (n - 2)
        self.win_in_next_move = (2 * n + 2) * (10 ** (n - 1))
        # terminal win must be bigger than in next move so model will choose it
        self.terminal_win = self.win_in_next_move * (n * 2 + 3)

        self.max_side = your_side

        # find best score and best move for our side on curr depth
        _, best_move = self._minimax(
            board, 
            side=your_side, 
            depth=self.depth_limit,
            alpha=float('-inf'),
            beta=float('+inf')
        )
        return best_move

    def _minimax(
            self, 
            board: Board, 
            side: str, 
            depth: int, 
            alpha: int, 
            beta: int
        ) -> tuple[float, int | None]:
        """Recursively evaluates game states using Minimax with optional Alpha-Beta pruning.

        Args:
            board (Board): Current board state being evaluated.
            side (str): Symbol ('x' or 'o') of the player to move at this node.
            depth (int): Remaining search depth.
            alpha (float): Best guaranteed score for the maximizing player so far.
            beta (float): Best guaranteed score for the minimizing player so far.

        Returns:
            tuple[float, int | None]: A tuple containing the evaluated score and the
                corresponding best move index (or None at terminal/leaf nodes).
        """
        # if there is a winner - return terminal win if our side is the winner
        # otherwise terminal loss 
        winner = board.who_is_winner()
        if winner is not None:
            # add depth to choose higher nodes in path that lead to win
            return (self.terminal_win + depth , None) if winner == self.max_side else (-self.terminal_win - depth, None)
        # if there is no winner and no empty cells to move - it is draw
        elif not board.empty_indexes():
            return (0, None)

        # call heurustic function if we cannot proceed our tree deeper
        if depth == 0:
            return self._evaluate(board, side), None

        if side == self.max_side:
            best_move = None
            best_score = float('-inf')
            for allowed_move in board.empty_indexes():
                next_board = board.clone()
                next_side = next_board.register_move(allowed_move)

                score, _ = self._minimax(
                    board=next_board, 
                    side=next_side, 
                    depth=depth - 1,
                    alpha=alpha,
                    beta=beta
                )

                if score > best_score:
                    best_score = score
                    best_move = allowed_move

                if self.pruning:
                    alpha = max(alpha, best_score)

                    # we are at the node MAX and MIN above has a guaranteed move 
                    # which is smaller than alpha, so MIN will never allow this alpha
                    # there is no point at looking further since alpha will only grow
                    if beta <= alpha:
                        break

            return best_score, best_move
        else:
            best_move = None
            best_score = float('inf')
            for allowed_move in board.empty_indexes():
                next_board = board.clone()
                next_side = next_board.register_move(allowed_move)

                score, _ = self._minimax(
                    board=next_board, 
                    side=next_side, 
                    depth=depth - 1,
                    alpha=alpha,
                    beta=beta
                )

                if score < best_score:
                    best_score = score
                    best_move = allowed_move

                if self.pruning:
                    beta = min(beta, best_score)
                    if beta <= alpha:
                        break

            return best_score, best_move

    def _evaluate(self, board: Board, side: str) -> int:
        """Computes a heuristic score for a non-terminal board state.

        Args:
            board (Board): Board state to evaluate.
            side (str): Symbol ('x' or 'o') of the player whose turn is next.

        Returns:
            int: Heuristic score from the perspective of `self.max_side`.
        """
        n = board.size
        # get n rows, n cols, and 2 diagonals
        lines: list[list[str]] = self._get_lines(board)
        score = 0

        for line in lines:
            mine = line.count(self.max_side)
            empty = line.count(" ")
            opposite = len(line) - mine - empty

            # if line is occupied both by mine and opposite symbols
            # it is wasted and no one can win by it 
            if mine and opposite:
                continue

            if mine:
                # if curr line lacks only one symbol and my move is next - i have a win in next move
                if mine == n - 1 and side == self.max_side:
                    score += self.win_in_next_move
                else:
                    score += pow(10, mine - 1)
            elif opposite:
                if opposite == n - 1 and side != self.max_side:
                    score -= self.win_in_next_move
                else:
                    score -= pow(10, opposite - 1)
              
        return score

    def _get_lines(self, board: Board) -> list[list[str]]:
        """Extracts all winning lines (rows, columns, and main diagonals) from the board.

        Args:
            board (Board): Current game board.

        Returns:
            list[list[str]]: List of lines, where each line is a list of cell symbols.
        """
        b = board.board
        n = board.size
        lines = []

        # rows and cols
        for i in range(n):
            lines.append(b[i * n : (i + 1) * n])
            lines.append(b[i::n])

        # two main diagonals 
        lines.append(b[0 :: n + 1])
        lines.append(b[n - 1 : n * n - 1 : n - 1])

        return lines


def measure_first_move(
    board_size: int,
    depths: list[int],
    use_alpha_beta: bool,
    runs: int = 25,
) -> tuple[list[float], list[float]]:
    """Measures mean and standard deviation of first-move computation time across depths.

    Args:
        board_size (int): Dimension N of the N x N board.
        depths (list[int]): List of search depth limits to benchmark.
        use_alpha_beta (bool): Whether to enable Alpha-Beta pruning during the benchmark.
        runs (int, optional): Number of repeated runs per depth for averaging. Defaults to 25.

    Returns:
        tuple[list[float], list[float]]: Two lists containing mean computation times
            and standard deviations in milliseconds for each depth.
    """
    means_ms: list[float] = []
    stds_ms: list[float] = []
    mode = "Alpha-Beta" if use_alpha_beta else "Minimax"

    for depth in depths:
        times_ms: list[float] = []
        for _ in range(runs):
            board = Board(board_size)
            player = MinMaxPlayer("x", depth_limit=depth, pruning=use_alpha_beta)
            start = time.perf_counter()
            player.make_move(board, "x")
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            times_ms.append(elapsed_ms)

        mean_val = statistics.mean(times_ms)
        std_val = statistics.stdev(times_ms) if runs > 1 else 0.0
        means_ms.append(mean_val)
        stds_ms.append(std_val)
        print(f"[{board_size}x{board_size} | {mode:10s} | depth={depth}] {mean_val:.2f} +/- {std_val:.2f} ms")

    return means_ms, stds_ms


def plot_comparison(
    board_size: int,
    depths: list[int],
    runs: int = 25,
    filename: str = "benchmark.png",
) -> None:
    """Benchmarks Minimax with and without Alpha-Beta pruning and saves a side-by-side linear and log-scale comparison plot.

    Args:
        board_size (int): Dimension N of the N x N board.
        depths (list[int]): List of search depth limits to evaluate.
        runs (int, optional): Number of repeated runs per depth for averaging. Defaults to 25.
        filename (str, optional): Output path for the saved PNG figure. Defaults to "benchmark.png".

    Returns:
        None
    """
    mm_mean, mm_std = measure_first_move(board_size, depths, use_alpha_beta=False, runs=runs)
    ab_mean, ab_std = measure_first_move(board_size, depths, use_alpha_beta=True, runs=runs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"First Move Computation Time (Player X) - {board_size}x{board_size} Board (Mean of {runs} Runs)"
    )

    for ax, scale, title in zip(
        axes,
        ["linear", "log"],
        ["Linear Scale", "Logarithmic Scale"],
    ):
        ax.errorbar(
            depths, mm_mean, yerr=mm_std, marker="o", capsize=4,
            color="#c0392b", label="Minimax (No Pruning)"
        )
        ax.errorbar(
            depths, ab_mean, yerr=ab_std, marker="s", capsize=4,
            color="#2980b9", label="Minimax (Alpha-Beta)"
        )
        ax.set_yscale(scale)
        ax.set_title(title)
        ax.set_xlabel("Search Depth (depth_limit)")
        ax.set_ylabel("Computation Time [ms]")
        ax.set_xticks(depths)
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend()

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {filename}\n")


def run_benchmarks(runs: int = 25) -> None:
    """Executes comparative timing benchmarks for 3x3 and 4x4 boards and saves the plots.

    Args:
        runs (int, optional): Number of repeated runs per depth. Defaults to 25.

    Returns:
        None
    """
    plot_comparison(
        board_size=3,
        depths=list(range(1, 10)),
        runs=runs,
        filename="benchmark_3x3.png",
    )
    plot_comparison(
        board_size=4,
        depths=list(range(1, 5)),
        runs=runs,
        filename="benchmark_4x4.png",
    )


def evaluate_vs_random(
    board_size: int,
    depth: int,
    minmax_side: str,
    games: int = 100,
) -> tuple[int, int, int]:
    """Evaluates MinMaxPlayer against RandomPlayer over multiple games.

    Args:
        board_size (int): Dimension N of the N x N board.
        depth (int): Search depth limit for MinMaxPlayer.
        minmax_side (str): Side played by MinMaxPlayer ('x' or 'o').
        games (int, optional): Number of games to simulate. Defaults to 100.

    Returns:
        tuple[int, int, int]: Counts of (wins, draws, losses) for MinMaxPlayer.
    """
    wins = draws = losses = 0

    for _ in range(games):
        board = Board(board_size)
        if minmax_side == "x":
            p1 = MinMaxPlayer("x", depth_limit=depth, pruning=True)
            p2 = RandomPlayer("o")
        else:
            p1 = RandomPlayer("x")
            p2 = MinMaxPlayer("o", depth_limit=depth, pruning=True)

        engine = Engine(board, [p1, p2])
        winner = None
        for _ in range(board_size * board_size):
            winner = engine.play_next_step()
            if winner is not None:
                break

        if winner is None:
            draws += 1
        elif winner == minmax_side:
            wins += 1
        else:
            losses += 1

    print(
        f"[{board_size}x{board_size} | depth={depth} | Minimax as {minmax_side}] "
        f"W: {wins} ({wins / games * 100:.0f}%), "
        f"D: {draws} ({draws / games * 100:.0f}%), "
        f"L: {losses} ({losses / games * 100:.0f}%)"
    )
    return wins, draws, losses


def run_random_experiments(games: int = 100) -> None:
    """Runs MinMaxPlayer vs RandomPlayer evaluation across board sizes, depths, and sides.

    Args:
        games (int, optional): Number of games per configuration. Defaults to 100.

    Returns:
        None
    """
    logging.getLogger().setLevel(logging.WARNING)

    for depth in [1, 2, 4, 9]:
        evaluate_vs_random(board_size=3, depth=depth, minmax_side="x", games=games)
        evaluate_vs_random(board_size=3, depth=depth, minmax_side="o", games=games)

    print()
    for depth in [1, 2, 3, 4]:
        evaluate_vs_random(board_size=4, depth=depth, minmax_side="x", games=games)
        evaluate_vs_random(board_size=4, depth=depth, minmax_side="o", games=games)


def run_depth_matrix(filename: str = "depth_matrix.png") -> None:
    """Runs MinMaxPlayer vs MinMaxPlayer across depth grids for 3x3 and 4x4 boards and plots heatmaps.

    Args:
        filename (str, optional): Output path for the saved PNG figure. Defaults to "depth_matrix.png".

    Returns:
        None
    """
    logging.getLogger().setLevel(logging.WARNING)

    configs = [
        (3, list(range(1, 10))),
        (4, list(range(1, 6))),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Minimax vs. Minimax Outcome Matrix by Search Depth")

    for ax, (board_size, depths) in zip(axes, configs):
        n_d = len(depths)
        outcome_grid = [[0 for _ in range(n_d)] for _ in range(n_d)]
        label_grid = [["" for _ in range(n_d)] for _ in range(n_d)]

        print(f"\n=== {board_size}x{board_size} Depth Matrix (rows=d1 [X], cols=d2 [O]) ===")
        header = "d1\\d2 | " + " | ".join(f"{d:^6d}" for d in depths)
        print(header)
        print("-" * len(header))

        for i, d1 in enumerate(depths):
            row_labels = []
            for j, d2 in enumerate(depths):
                board = Board(board_size)
                p1 = MinMaxPlayer("x", depth_limit=d1, pruning=True)
                p2 = MinMaxPlayer("o", depth_limit=d2, pruning=True)
                engine = Engine(board, [p1, p2])

                winner = None
                turns = 0
                for turn in range(1, board_size * board_size + 1):
                    turns = turn
                    winner = engine.play_next_step()
                    if winner is not None:
                        break

                if winner == "x":
                    outcome_grid[i][j] = 1
                    cell = f"X({turns})"
                elif winner == "o":
                    outcome_grid[i][j] = -1
                    cell = f"O({turns})"
                else:
                    outcome_grid[i][j] = 0
                    cell = f"D({turns})"

                label_grid[i][j] = cell
                row_labels.append(f"{cell:^6s}")

            print(f"{d1:^5d} | " + " | ".join(row_labels))

        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(["#e74c3c", "#bdc3c7", "#2ecc71"])
        ax.imshow(outcome_grid, cmap=cmap, vmin=-1, vmax=1)

        for i in range(n_d):
            for j in range(n_d):
                ax.text(
                    j, i, label_grid[i][j],
                    ha="center", va="center", color="black", fontsize=8, fontweight="bold"
                )

        ax.set_xticks(range(n_d))
        ax.set_xticklabels(depths)
        ax.set_yticks(range(n_d))
        ax.set_yticklabels(depths)
        ax.set_xlabel("Player O Depth (d2)")
        ax.set_ylabel("Player X Depth (d1)")
        ax.set_title(f"{board_size}x{board_size} Board (Green=X Win, Gray=Draw, Red=O Win)")

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)
    print(f"\nSaved depth matrix plot to {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tic-Tac-Toe Minimax Runner")
    parser.add_argument("p1", nargs="?", default="minmax", choices=["human", "random", "minmax"])
    parser.add_argument("p2", nargs="?", default="minmax", choices=["human", "random", "minmax"])
    parser.add_argument("--size", type=int, default=3, help="Board size (3 or 4)")
    parser.add_argument("--d1", type=int, default=None, help="Depth limit for player 1 (x)")
    parser.add_argument("--d2", type=int, default=None, help="Depth limit for player 2 (o)")
    parser.add_argument("--quiet", action="store_true", help="Disable board printing and INFO logs")

    parser.add_argument(
        "--benchmark", 
        action="store_true", 
        help="Make plot comparison - with alpha-beta pruning vs without it"
    )

    parser.add_argument(
        "--vs-random",
        action="store_true", 
        help="run 100 games against random player with diff MiniMax configs"
    )

    parser.add_argument(
        "--depth-matrix",
        action="store_true", 
        help="run 81 games for 3x3 grid and 25 games for 4x4 grid (minmax vs minmax)"
    )

    args = parser.parse_args()

    if args.benchmark:
        run_benchmarks()
    elif args.vs_random:
        run_random_experiments()
    elif args.depth_matrix:
        run_depth_matrix()
    else:
        logging.getLogger().setLevel(logging.WARNING if args.quiet else logging.INFO)

        default_depth = 9 if args.size == 3 else 5
        d1 = args.d1 if args.d1 is not None else default_depth
        d2 = args.d2 if args.d2 is not None else default_depth

        player1 = MinMaxPlayer("x", d1) if args.p1 == "minmax" else (HumanPlayer("x") if args.p1 == "human" else RandomPlayer("x"))
        player2 = MinMaxPlayer("o", d2) if args.p2 == "minmax" else (HumanPlayer("o") if args.p2 == "human" else RandomPlayer("o"))

        game = Game(args.size, player1, player2)
        game.show_board = not args.quiet
        player1.bind_console(game.console)
        player2.bind_console(game.console)
        game.suspend_after_move = False
        game.run_game()