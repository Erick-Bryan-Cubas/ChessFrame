from __future__ import annotations

from dataclasses import asdict
from enum import Enum
from io import StringIO
from pathlib import Path

import chess
import chess.pgn
import cv2

from .detector import flip_matrix
from .move_tracker import GameRecord, MoveTracker, board_to_flat, flat_distance, matrix_to_flat
from .observations import Observation
from .pgn_exporter import format_timestamp
from .progress import progress_bar


class TrackingState(str, Enum):
    LOOKING = "looking"
    TRACKING = "tracking"
    ANALYSIS = "analysis"
    REVIEW = "review"
    RECOVERING = "recovering"


def _stable_matrix(
    observation: Observation, previous: Observation | None, following: Observation | None,
) -> list[list[str]] | None:
    matrix = observation.matrix()
    if (matrix is None or previous is None or following is None
        or previous.pieces is None or following.pieces is None
        or following.time - previous.time > 0.6 or len(observation.confidence) != 64
        or len(previous.confidence) != 64 or len(following.confidence) != 64):
        return matrix
    for square, (before, after) in enumerate(zip(previous.pieces, following.pieces)):
        row, column = divmod(square, 8)
        if (before == after and before != "." and before != matrix[row][column]
            and observation.confidence[square] < 0.55
            and min(previous.confidence[square], following.confidence[square]) >= 0.60):
            matrix[row][column] = before
    return matrix


def _drag_in_progress(
    game: GameRecord, matrix: list[list[str]], following: list[list[str]],
) -> bool:
    def oriented(raw: list[list[str]]) -> list[str]:
        return matrix_to_flat(flip_matrix(raw) if game.flipped else raw)

    current, future = oriented(matrix), oriented(following)
    if sum(a != b for a, b in zip(current, future)) != 2:
        return False
    board = game.current_node.board()
    def matching_move(layout: list[str]) -> chess.Move | None:
        for move in board.legal_moves:
            piece = board.piece_at(move.from_square)
            if piece is None or layout[move.from_square] != "." or layout[move.to_square] != piece.symbol():
                continue
            board.push(move)
            matches = board_to_flat(board) == layout
            board.pop()
            if matches:
                return move
        return None

    first = matching_move(current)
    if first is None:
        return False
    second = matching_move(future)
    return second is not None and first.from_square == second.from_square


def track_observations(
    observations: list[Observation], tracker: MoveTracker,
    *, debug: list[dict] | None = None, show_progress: bool = False,
) -> None:
    state = TrackingState.LOOKING
    gap_start: float | None = None
    gap_game: GameRecord | None = None
    position_index: dict[tuple[str, ...], dict[int, tuple[GameRecord, chess.pgn.GameNode]]] = {}
    stable_for = [0.0] * len(observations)
    next_change = [len(observations) - 1] * len(observations)
    for index in range(len(observations) - 2, -1, -1):
        current, following = observations[index:index + 2]
        duration = following.time - current.time
        stable_for[index] = duration
        if current.pieces == following.pieces and duration <= 0.65:
            stable_for[index] += stable_for[index + 1]
            next_change[index] = next_change[index + 1]
        else:
            next_change[index] = index + 1

    def close_gap(end: float) -> None:
        nonlocal gap_start, gap_game
        if gap_game is not None and gap_start is not None and end - gap_start >= 2:
            gap_game.uncertain_intervals.append((gap_start, end))
        gap_start = gap_game = None

    with progress_bar(len(observations), "Extraindo PGN", enabled=show_progress) as progress:
        run_start = 0
        for index, observation in enumerate(observations):
            previous = observations[index - 1] if index else None
            following = observations[index + 1] if index + 1 < len(observations) else None
            matrix = _stable_matrix(observation, previous, following)
            if previous is None or previous.pieces != observation.pieces:
                run_start = index
            # Discard isolated fluctuations bracketed by the same observation.
            transient = (
                previous is not None and following is not None
                and previous.pieces == following.pieces and previous.pieces != observation.pieces
                and following.time - previous.time < 0.5
            )
            if transient or (
                matrix is not None and following is not None
                and stable_for[run_start] < 0.19
            ):
                if debug is not None:
                    debug.append({**asdict(observation), "state": state.value, "reason": "transient_frame"})
                progress()
                continue
            game_before = tracker.current_game
            changed_at = next_change[index]
            if (matrix is not None and game_before is not None
                and (not observation.evaluation_bar or game_before.move_count == 0)
                and changed_at > index and observations[changed_at].time - observation.time <= 0.55
                and stable_for[changed_at] >= 0.19):
                next_matrix = observations[changed_at].matrix()
                if next_matrix is not None and _drag_in_progress(game_before, matrix, next_matrix):
                    if debug is not None:
                        debug.append({**asdict(observation), "state": state.value, "reason": "drag_in_progress"})
                    progress()
                    continue
            node_before = game_before.current_node if game_before else None
            events = []
            tracker.position_confirmed = False
            if matrix is not None:
                highlights = observation.highlights
                if len(highlights) == 2 and sum(
                    matrix[square // 8][square % 8] != "." for square in highlights
                ) != 1:
                    highlights = []
                events = tracker.step(
                    matrix, observation.time, timestamp_formatter=format_timestamp,
                    highlights=highlights, opponent=observation.opponent,
                    evaluation_bar=observation.evaluation_bar,
                )
                # Index exact piece layouts while retaining the full board and
                # move history on each PGN node. A layout alone cannot identify
                # a game when more than one game reached it.
                if tracker.position_confirmed and tracker.current_game is not None and events:
                    record = tracker.current_game
                    for node, flat in record.visited_nodes[-tracker.max_plies:]:
                        if node.ply() >= 8:
                            position_index.setdefault(tuple(flat), {})[record.game_index] = (record, node)
                if not tracker.position_confirmed and observation.evaluation_bar and game_before is not None:
                    matches = {}
                    for flipped in (False, True):
                        if tracker.orientation != "auto" and flipped != (tracker.orientation == "black"):
                            continue
                        flat = matrix_to_flat(flip_matrix(matrix) if flipped else matrix)
                        for key, (record, node) in position_index.get(tuple(flat), {}).items():
                            if record is not game_before and record.move_count and record.review_of is None:
                                matches[key] = (record, node, flipped)
                    if len(matches) == 1 and (game_before.move_count or game_before.review_of is None):
                        original, node, flipped = next(iter(matches.values()))
                        if following is not None and following.pieces == observation.pieces:
                            origin_round = sum(r.move_count > 0 for r in tracker.games[:original.game_index])
                            tracker.start_review(node.board().fen(), flipped, observation.time, origin_round)
            game = tracker.current_game
            if game is not game_before:
                close_gap(observation.time)
            if tracker.position_confirmed:
                close_gap(observation.time)
                if game is not None and game.review_of is not None:
                    state = TrackingState.REVIEW
                elif any(event.kind == "variation_backtrack" for event in events):
                    state = TrackingState.ANALYSIS
                elif state != TrackingState.ANALYSIS or game is not game_before:
                    state = TrackingState.TRACKING
            elif game is not None:
                if gap_start is None:
                    gap_start, gap_game = observation.time, game
                state = TrackingState.RECOVERING

            if debug is not None and (events or not tracker.position_confirmed):
                mismatch = None
                if matrix is not None and node_before is not None and game_before is not None:
                    oriented = flip_matrix(matrix) if game_before.flipped else matrix
                    mismatch = flat_distance(board_to_flat(node_before.board()), matrix_to_flat(oriented))
                debug.append({
                    **asdict(observation), "state": state.value, "mismatches": mismatch,
                    "events": [asdict(event) for event in events],
                })
            progress()
    if observations:
        close_gap(observations[-1].time + 0.5)


def serialize_games(games: list[GameRecord]) -> list[dict]:
    def path(node: chess.pgn.GameNode) -> list[str]:
        moves = []
        while node.parent is not None:
            moves.append(node.move.uci())
            node = node.parent
        return moves[::-1]

    return [{
        "game_index": game.game_index, "initial_fen": game.initial_fen,
        "flipped": game.flipped, "start_timestamp_sec": game.start_timestamp_sec,
        "pgn": str(game.pgn_game), "move_count": game.move_count,
        "move_timeline": [(path(node), ts) for node, ts in game.move_timeline],
        "analysis_timestamps": game.analysis_timestamps, "review_of": game.review_of,
        "review_start": game.review_start, "activity": game.activity,
        "analysis_of": game.analysis_of,
        "opponent": game.opponent, "evaluation_bar": game.evaluation_bar,
        "uncertain_intervals": game.uncertain_intervals,
    } for game in games]


def deserialize_games(entries: list[dict]) -> list[GameRecord]:
    games = []
    for entry in entries:
        values = dict(entry)
        pgn = chess.pgn.read_game(StringIO(values.pop("pgn")))
        if pgn is None or pgn.errors:
            raise ValueError("PGN inválido no cache")
        timeline = []
        for moves, ts in values.pop("move_timeline"):
            node: chess.pgn.GameNode = pgn
            for move in moves:
                node = node.variation(chess.Move.from_uci(move))
            timeline.append((node, ts))
        games.append(GameRecord(
            pgn_game=pgn, current_node=pgn.end(), move_timeline=timeline, **values
        ))
    return games


def save_debug_frames(video: Path, output: Path, games: list[GameRecord]) -> None:
    times = sorted({ts for game in games for ts in (
        game.start_timestamp_sec, *game.analysis_timestamps,
        *(boundary for gap in game.uncertain_intervals for boundary in gap),
    )})[:40]
    if not times:
        return
    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    try:
        for ts in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
            ok, frame = cap.read()
            if ok:
                name = output / f"{ts:010.3f}.jpg"
                encoded, data = cv2.imencode(".jpg", frame)
                if encoded:
                    name.write_bytes(data.tobytes())
    finally:
        cap.release()
