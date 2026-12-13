import json
from dataclasses import asdict
from pathlib import Path

import chess
import chess.pgn
import pytest

from chessframe.cli import process_video
from chessframe.move_tracker import MoveTracker, board_to_matrix
from chessframe.observations import Observation
from chessframe.pipeline_cache import PipelineCache, file_identity
from chessframe.puzzles import detect_puzzles


def _layout(board: chess.Board, flipped: bool = False) -> str:
    pieces = "".join("".join(row) for row in board_to_matrix(board))
    return pieces[::-1] if flipped else pieces


def _hold(board: chess.Board, start: float, flipped: bool = False) -> list[Observation]:
    return [Observation(start + index * 0.5, _layout(board, flipped), [], []) for index in range(5)]


@pytest.mark.parametrize("mixed", [False, True])
def test_reversed_puzzle_exports_start_and_solution_via_cli(tmp_path: Path, mixed: bool) -> None:
    start = chess.Board("6k1/8/4P3/8/8/8/8/K7 w - - 0 1")
    after = start.copy()
    after.push_san("e7")
    puzzle_time = 15 if mixed else 5
    observations = _hold(start, puzzle_time, True) + _hold(after, puzzle_time + 3, True)
    if mixed:
        board = chess.Board()
        game_observations = _hold(board, 0)
        board.push_san("e4")
        game_observations.extend(_hold(board, 3))
        board.push_san("e5")
        game_observations.extend(_hold(board, 6))
        game_observations.extend([Observation(10, None, [], []), Observation(11, None, [], [])])
        observations = game_observations + observations
    video = tmp_path / "aula.mp4"
    video.touch()
    model = tmp_path / "model.pt"
    model.write_bytes(b"cached-test-model")
    cache_dir = tmp_path / "cache"
    cache = PipelineCache(video, cache_dir)
    settings = [1, file_identity(model), None, 2.0, 0.35, 0.40, 0.0, None, 0.5]
    cache.write(cache.path("detections", settings), {
        "observations": [asdict(obs) for obs in observations],
    })
    output = tmp_path / "aula.pgn"
    saved = process_video(
        str(video), model_path=model, output_pgn=output, cache_dir=cache_dir,
        extract_comments=False, auto_download=False, mode="auto",
    )
    manifest = output.with_suffix(".puzzles.json")
    assert saved == (output if mixed else manifest)
    assert output.exists() == mixed
    puzzle, = json.loads(manifest.read_text(encoding="utf-8"))["puzzles"]
    assert puzzle["timestamp"] == puzzle_time
    assert puzzle["possibilities"][0]["orientation"] == "black"
    assert puzzle["fen_line"] == 1
    assert output.with_suffix(".puzzles.fen").read_text().strip() == start.fen()
    with output.with_suffix(".puzzles.pgn").open(encoding="utf-8") as file:
        solution = chess.pgn.read_game(file)
    assert solution is not None and not solution.errors
    assert solution.board().fen() == start.fen()
    assert list(solution.mainline_moves()) == [chess.Move.from_uci("e6e7")]

    games_only = tmp_path / "games.pgn"
    assert process_video(
        str(video), model_path=model, output_pgn=games_only, cache_dir=cache_dir,
        extract_comments=False, auto_download=False, mode="games",
    ) == games_only
    assert not games_only.with_suffix(".puzzles.json").exists()


def test_static_puzzle_does_not_guess_turn_or_castling() -> None:
    ordinary = chess.Board("6k1/8/4P3/8/8/8/8/K7 w - - 0 1")
    candidate, = detect_puzzles(_hold(ordinary, 0), [], orientation="white")
    assert candidate.status == "candidate"
    assert {option["turn"] for option in candidate.possibilities} == {"white", "black"}
    assert candidate.fen is None
    confirmed, = detect_puzzles(_hold(ordinary, 0), [], orientation="white", turn="white", forced=True)
    assert confirmed.fen == ordinary.fen()

    castle = chess.Board("6k1/8/8/8/8/8/8/4K2R w K - 0 1")
    unresolved, = detect_puzzles(_hold(castle, 0), [], orientation="white", turn="white", forced=True)
    assert unresolved.fen is None
    assert unresolved.possibilities[0]["unknown"] == ["castling"]
    next_board = castle.copy()
    next_board.push_san("O-O")
    confirmed, = detect_puzzles(_hold(castle, 0) + _hold(next_board, 3), [], orientation="white")
    assert confirmed.fen == castle.fen()


def test_en_passant_is_only_written_when_supported_by_the_demonstration() -> None:
    start = chess.Board("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1")
    candidate, = detect_puzzles(_hold(start, 0), [], orientation="white", turn="white", forced=True)
    assert candidate.fen is None
    assert candidate.possibilities[0]["unknown"] == ["en_passant"]
    after = start.copy()
    after.push_san("exd6")
    puzzle, = detect_puzzles(_hold(start, 0) + _hold(after, 3), [], orientation="white")
    assert puzzle.fen == start.fen()


def test_known_game_position_is_not_exported_as_a_puzzle() -> None:
    tracker = MoveTracker()
    first = chess.Board()
    tracker.step(board_to_matrix(first), 0)
    first.push_san("e4")
    tracker.step(board_to_matrix(first), 2)
    puzzle = chess.Board("6k1/8/4P3/8/8/8/8/K7 w - - 0 1")
    after = puzzle.copy()
    after.push_san("e7")
    observations = (
        _hold(first, 10, True) + [Observation(13, None, [], []), Observation(13.5, None, [], [])]
        + _hold(puzzle, 15) + _hold(after, 18)
    )
    detected, = detect_puzzles(observations, tracker.games)
    assert detected.timestamp == 15
    assert detected.fen == puzzle.fen()
