import math
import pytest
from minimax import Board, Engine, MinMaxPlayer


def make_board(pattern: str, side_to_move: str) -> Board:
    """Builds a Board instance from a string pattern ('_' for empty, 'x'/'o' for marks)."""
    clean = pattern.replace(" ", "").replace("\n", "").lower()
    size = int(math.isqrt(len(clean)))
    assert size * size == len(clean)

    board = Board(size)
    board.board = [" " if c == "_" else c for c in clean]
    board.playing_now_idx = board.player_chars.index(side_to_move)
    return board


def test_3x3_finish():
    board = make_board(
        "xx_"
        "_o_"
        "___",
        side_to_move="x",
    )
    player = MinMaxPlayer("x", depth_limit=9)
    assert player.make_move(board, "x") == 2


@pytest.mark.parametrize("pruning", [True, False])
@pytest.mark.parametrize(
    "pattern, side, expected_move",
    [
        ("o__ ox_ ___", "x", 6),  # block 1 (column 0)
        ("x__ oo_ ___", "x", 5),  # block 2 (row 1)
        ("x__ xo_ o__", "x", 2),  # block 3 (anti-diagonal)
        ("__x _oo __x", "x", 3),  # block 4 (row 1)
        ("ox_ _x_ oox", "o", 3),  # block 5 (column 0 / immediate win for o)
    ],
)

def test_3x3_blocks(pattern, side, expected_move, pruning):
    board = make_board(pattern, side_to_move=side)
    player = MinMaxPlayer(side, depth_limit=9, pruning=pruning)
    assert player.make_move(board, side) == expected_move


def test_3x3_corner_vs_center():
    board = make_board(
        "___"
        "_o_"
        "___",
        side_to_move="x",
    )
    player = MinMaxPlayer("x", depth_limit=9)
    assert player.make_move(board, "x") in {0, 2, 6, 8}


def test_3x3_terminal_board():
    board = make_board(
        "xox"
        "oox"
        "oxo",
        side_to_move="x",
    )
    player = MinMaxPlayer("x", depth_limit=9)
    assert player.make_move(board, "x") is None


def test_3x3_minmax_vs_minmax_draw():
    board = Board(3)
    p1 = MinMaxPlayer("x", depth_limit=9)
    p2 = MinMaxPlayer("o", depth_limit=9)
    engine = Engine(board, [p1, p2])

    winner = None
    for _ in range(9):
        winner = engine.play_next_step()
        if winner is not None:
            break

    assert winner is None
    assert board.empty_indexes() == []


def test_4x4_finish():
    board = make_board(
        "xxx_"
        "oo__"
        "____"
        "____",
        side_to_move="x",
    )
    player = MinMaxPlayer("x", depth_limit=3)
    assert player.make_move(board, "x") == 3


def test_4x4_block_at_depth_1():
    # At depth_limit=1, the bot must block the opponent's immediate threat
    # via _evaluate and turn priority (`side`) rather than taking the center.
    board = make_board(
        "ooo_"
        "x___"
        "_x__"
        "____",
        side_to_move="x",
    )
    player = MinMaxPlayer("x", depth_limit=1)
    assert player.make_move(board, "x") == 3


def test_evaluate_turn_priority():
    board = make_board(
        "xx_"
        "___"
        "_oo",
        side_to_move="x",
    )
    player = MinMaxPlayer("x", depth_limit=1)
    player.max_side = "x"
    player.win_in_next_move = (2 * 3 + 2) * (10 ** 2)

    score_my_turn = player._evaluate(board, side="x")
    score_opp_turn = player._evaluate(board, side="o")

    assert score_my_turn == 790
    assert score_opp_turn == -790
    assert score_my_turn == -score_opp_turn


def test_evaluate_ignores_mixed_lines():
    board = make_board(
        "xo_"
        "___"
        "___",
        side_to_move="x",
    )
    player = MinMaxPlayer("x", depth_limit=1)
    player.max_side = "x"
    player.win_in_next_move = 800

    # Row 0 is blocked (0); 'x' has open col 0 (+1) and main diagonal (+1);
    # 'o' has open col 1 (-1). Total: +1.
    assert player._evaluate(board, side="x") == 1