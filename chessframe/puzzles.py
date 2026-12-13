from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.pgn

from .move_tracker import GameRecord
from .observations import Observation
from .pgn_exporter import append_pgn_comment, format_timestamp
from .pipeline_cache import PipelineCache


@dataclass(frozen=True)
class PositionRun:
    pieces: str | None
    start: float
    end: float
    evaluation_bar: bool


@dataclass(frozen=True)
class Puzzle:
    timestamp: float
    end: float
    status: str
    possibilities: list[dict]
    fen: str | None
    solution: list[tuple[str, float]]


def _position_runs(observations: list[Observation]) -> list[PositionRun]:
    runs: list[PositionRun] = []
    if not observations:
        return runs
    first = last = observations[0]
    for observation in observations[1:]:
        if observation.pieces != first.pieces or observation.time - last.time > 1.5:
            end = min(observation.time, last.time + 0.65)
            runs.append(PositionRun(first.pieces, first.time, end, first.evaluation_bar))
            first = observation
        last = observation
    runs.append(PositionRun(first.pieces, first.time, last.time, first.evaluation_bar))
    return runs


def _placement(pieces: str, flipped: bool) -> str:
    screen = pieces[::-1] if flipped else pieces
    board = chess.Board(None)
    for index, symbol in enumerate(screen):
        if symbol != ".":
            board.set_piece_at(chess.square(index % 8, 7 - index // 8), chess.Piece.from_symbol(symbol))
    return board.board_fen()


def _potential_castling(board: chess.Board) -> int:
    rights = chess.BB_EMPTY
    for color, king, rooks in (
        (chess.WHITE, chess.E1, (chess.A1, chess.H1)),
        (chess.BLACK, chess.E8, (chess.A8, chess.H8)),
    ):
        if board.piece_at(king) == chess.Piece(chess.KING, color):
            for square in rooks:
                if board.piece_at(square) == chess.Piece(chess.ROOK, color):
                    rights |= chess.BB_SQUARES[square]
    return rights


def _potential_en_passant(board: chess.Board) -> list[chess.Square]:
    last_color = not board.turn
    rank, direction = (3, 1) if last_color else (4, -1)
    pawn = chess.Piece(chess.PAWN, last_color)
    targets = []
    for file in range(8):
        destination = chess.square(file, rank)
        origin = chess.square(file, rank - 2 * direction)
        target = chess.square(file, rank - direction)
        if board.piece_at(destination) != pawn or board.piece_at(origin) or board.piece_at(target):
            continue
        current = board.copy(stack=False)
        current.ep_square = target
        if not current.has_legal_en_passant():
            continue
        previous = board.copy(stack=False)
        previous.turn = last_color
        previous.remove_piece_at(destination)
        previous.set_piece_at(origin, pawn)
        if previous.is_valid() and chess.Move(origin, destination) in previous.legal_moves:
            targets.append(target)
    return targets


def _matching_moves(board: chess.Board, placement: str) -> list[chess.Move]:
    matches = []
    for move in list(board.legal_moves):
        board.push(move)
        if board.board_fen() == placement:
            matches.append(move)
        board.pop()
    return matches


def _read_puzzle(
    run: PositionRun, continuations: list[PositionRun], orientation: str,
    turn: str | None, forced: bool,
) -> Puzzle | None:
    assert run.pieces is not None
    boards: dict[tuple[str, bool], chess.Board] = {}
    matches: dict[tuple[str, bool], set[chess.Move]] = {}
    for side, flipped in (("white", False), ("black", True)):
        if orientation != "auto" and orientation != side:
            continue
        placement = _placement(run.pieces, flipped)
        for color in (chess.WHITE, chess.BLACK):
            if turn is not None and color != (turn == "white"):
                continue
            board = chess.Board(f"{placement} {'w' if color else 'b'} - - 0 1")
            if not board.is_valid():
                continue
            key = (side, color)
            boards[key] = board
            if continuations:
                next_pieces = continuations[0].pieces
                assert next_pieces is not None
                target = _placement(next_pieces, flipped)
                trial = board.copy(stack=False)
                trial.castling_rights = _potential_castling(trial)
                for ep_square in [None, *_potential_en_passant(trial)]:
                    trial.ep_square = ep_square
                    for move in _matching_moves(trial, target):
                        matches.setdefault(key, set()).add(move)
    if not boards:
        return None
    if matches:
        boards = {key: boards[key] for key in matches}
    possibilities = []
    export_board = None
    for (side, color), board in boards.items():
        legal_first_moves = matches.get((side, color), set())
        observed_move = next(iter(legal_first_moves)) if len(legal_first_moves) == 1 else None
        castling_options = _potential_castling(board)
        demonstrated_castling = chess.BB_EMPTY
        demonstrated_ep = None
        if observed_move is not None:
            trial = board.copy(stack=False)
            trial.castling_rights = castling_options
            if trial.is_castling(observed_move):
                rook = chess.H1 if trial.is_kingside_castling(observed_move) else chess.A1
                if not color:
                    rook += 56
                demonstrated_castling = chess.BB_SQUARES[rook]
            if board.piece_type_at(observed_move.from_square) == chess.PAWN:
                for ep in _potential_en_passant(board):
                    trial.ep_square = ep
                    if trial.is_en_passant(observed_move):
                        demonstrated_ep = ep
                        break
        board.castling_rights = demonstrated_castling
        board.ep_square = demonstrated_ep
        unknown = []
        if castling_options & ~demonstrated_castling:
            unknown.append("castling")
        if demonstrated_ep is None and _potential_en_passant(board):
            # If the demonstrated move was not en passant, the initial
            # en passant right still cannot be inferred just from that move.
            unknown.append("en_passant")
        possibilities.append({
            "orientation": side, "piece_placement": board.board_fen(),
            "turn": "white" if color else "black",
            "turn_source": "option" if turn else "demonstrated_move" if matches else "legal_position",
            "castling": None if "castling" in unknown else board.castling_xfen(),
            "en_passant": None if "en_passant" in unknown else chess.square_name(demonstrated_ep) if demonstrated_ep is not None else "-",
            "unknown": unknown,
        })
        if len(boards) == 1 and not unknown:
            export_board = board

    status = "detected" if forced or matches else "candidate"
    solution = []
    end = run.end
    fen = None
    if len(boards) == 1 and matches:
        end = continuations[0].end
    if export_board is not None and status == "detected":
        fen = export_board.fen(en_passant="fen")
        flipped = next(iter(boards))[0] == "black"
        for following in continuations:
            assert following.pieces is not None
            moves = _matching_moves(export_board, _placement(following.pieces, flipped))
            if len(moves) != 1:
                break
            move = moves[0]
            solution.append((move.uci(), following.start))
            end = following.end
            export_board.push(move)
    return Puzzle(run.start, end, status, possibilities, fen, solution)


def detect_puzzles(
    observations: list[Observation], games: list[GameRecord], *,
    orientation: str = "auto", turn: str | None = None, forced: bool = False,
) -> list[Puzzle]:
    """Find stable, nonstandard positions outside the tracked games and reviews."""
    known_placements = set()
    windows = []
    for game in games:
        windows.append((game.start_timestamp_sec - 1, max(
            (ts for _, ts in game.move_timeline), default=game.start_timestamp_sec
        ) + 2))
        known_placements.update(node.board().board_fen() for node, _ in game.move_timeline)
    known_placements.add(chess.Board().board_fen())
    windows.sort()
    coverage: list[tuple[float, float]] = []
    for start, end in windows:
        if coverage and start <= coverage[-1][1]:
            coverage[-1] = (coverage[-1][0], max(end, coverage[-1][1]))
        else:
            coverage.append((start, end))
    starts = [start for start, _ in coverage]

    def tracked(ts: float) -> bool:
        index = bisect_right(starts, ts) - 1
        return index >= 0 and ts <= coverage[index][1]

    def known(pieces: str) -> bool:
        return any(_placement(pieces, flipped) in known_placements for flipped in (False, True))

    runs = [run for run in _position_runs(observations) if run.end - run.start >= 0.25]
    puzzles = []
    consumed_until = -1.0
    for index, run in enumerate(runs):
        pieces = run.pieces
        if pieces is None or run.start < consumed_until or run.end - run.start < 1.5:
            continue
        if tracked(run.start) or known(pieces):
            continue
        previous = runs[index - 1] if index else None
        cut = previous is None or previous.pieces is None or run.start - previous.end >= 0.8
        if previous is not None and previous.pieces is not None:
            cut |= sum(a != b for a, b in zip(pieces, previous.pieces)) >= 8
        if not cut and not (forced and not puzzles):
            continue
        # An evaluation panel can mark an unlinked review. Preserve the
        # position as a candidate unless the caller selected puzzle mode.
        following_positions = []
        for following in runs[index + 1:]:
            if following.pieces is None or tracked(following.start) or known(following.pieces):
                break
            if following.pieces == pieces and not following_positions:
                continue
            following_positions.append(following)
        evidence = following_positions if not run.evaluation_bar or forced else []
        puzzle = _read_puzzle(run, evidence, orientation, turn, forced)
        if puzzle is not None:
            puzzles.append(puzzle)
            consumed_until = puzzle.end
    return puzzles


def export_puzzles(
    puzzles: list[Puzzle],
    output: Path,
    event: str,
    *,
    extra_headers: dict[str, str] | None = None,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Write the manifest and available FENs and demonstrated solutions."""
    manifest = output.with_suffix(".puzzles.json")
    fen_path = output.with_suffix(".puzzles.fen")
    pgn_path = output.with_suffix(".puzzles.pgn")
    entries = []
    fens = []
    solutions = []
    for index, puzzle in enumerate(puzzles, 1):
        entry = asdict(puzzle)
        entry["id"] = index
        entry["fen_line"] = None
        entry["solution_round"] = None
        if puzzle.fen is not None:
            fens.append(puzzle.fen)
            entry["fen_line"] = len(fens)
            if puzzle.solution:
                game = chess.pgn.Game()
                game.setup(chess.Board(puzzle.fen))
                game.headers["Event"] = event
                game.headers["Round"] = str(index)
                game.headers["ChessFrameType"] = "puzzle_solution"
                game.headers["ChessFrameAt"] = format_timestamp(puzzle.timestamp)
                if extra_headers:
                    for key, value in extra_headers.items():
                        game.headers[key] = value
                node: chess.pgn.GameNode = game
                for uci, ts in puzzle.solution:
                    node = node.add_variation(chess.Move.from_uci(uci))
                    append_pgn_comment(node, f"[{format_timestamp(ts)}]")
                solutions.append(str(game))
                entry["solution_round"] = index
        entries.append(entry)
    output.parent.mkdir(parents=True, exist_ok=True)
    PipelineCache.write_text(fen_path, "\n".join(fens) + ("\n" if fens else ""))
    PipelineCache.write_text(pgn_path, "\n\n".join(solutions) + ("\n" if solutions else ""))
    manifest_payload: dict[str, object] = {
        "schema": 1, "timestamp_unit": "seconds", "fen_counters": "0 1",
        "puzzles": entries,
    }
    if metadata:
        manifest_payload.update(metadata)
    PipelineCache.write(manifest, manifest_payload)
    return manifest
