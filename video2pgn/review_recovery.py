from __future__ import annotations

from bisect import bisect_right

import chess.pgn

from .detector import flip_matrix
from .move_tracker import GameRecord, board_to_flat, matrix_to_flat
from .observations import Observation
from .pgn_exporter import append_pgn_comment, format_timestamp


def _position(node: chess.pgn.GameNode) -> str:
    return " ".join(node.board().fen().split()[:4])


def _stable_positions(
    observations: list[Observation], start: float, end: float, flipped: bool,
) -> dict[str, list[float]]:
    times: dict[str, list[float]] = {}
    for observation, following in zip(observations, observations[1:]):
        if observation.time < start or observation.time >= end:
            continue
        if observation.pieces != following.pieces and following.time - observation.time < 0.19:
            continue
        matrix = observation.matrix()
        if matrix is not None:
            flat = matrix_to_flat(flip_matrix(matrix) if flipped else matrix)
            times.setdefault("".join(flat), []).append(observation.time)
    return times


def recover_mates_seen_in_live_play(
    games: list[GameRecord], observations: list[Observation], max_plies: int,
) -> None:
    """Recover a short bridge when a replay and the live video confirm the same mate."""
    for round_number, game in enumerate(games, 1):
        if game.activity != "game" or game.pgn_game.end().board().is_checkmate():
            continue
        reviews = [record for record in games if record.review_of == round_number]
        if not reviews:
            continue
        cutoff = min(
            [review.start_timestamp_sec for review in reviews]
            + [other.start_timestamp_sec for other in games[round_number:] if other.activity == "game"]
        )
        original_nodes = {}
        for node, ts in game.move_timeline:
            if ts < cutoff:
                original_nodes.setdefault(_position(node), {})[id(node)] = (node, ts)
        positions = None
        candidates = {}
        for review in reviews:
            endings = {id(node): node for node, _ in review.move_timeline if node.board().is_checkmate()}
            for mate in endings.values():
                if positions is None:
                    positions = _stable_positions(observations, game.start_timestamp_sec, cutoff, game.flipped)
                if "".join(board_to_flat(mate.board())) not in positions:
                    continue
                route = []
                from_node = mate
                while from_node.parent is not None:
                    route.append(from_node)
                    from_node = from_node.parent
                route.append(from_node)
                route.reverse()
                for anchor_index in range(len(route) - 2, -1, -1):
                    matches = original_nodes.get(_position(route[anchor_index]), {})
                    if len(matches) != 1:
                        continue
                    anchor, anchor_time = next(iter(matches.values()))
                    steps = route[anchor_index + 1:]
                    timeline: list[tuple[chess.Move, float]] = []
                    current_time = anchor_time
                    pending = []
                    for step in steps:
                        pending.append(step.move)
                        seen_at = positions.get("".join(board_to_flat(step.board())), [])
                        index = bisect_right(seen_at, current_time)
                        if len(pending) > max_plies:
                            break
                        if index < len(seen_at):
                            current_time = seen_at[index]
                            timeline.extend((move, current_time) for move in pending)
                            pending.clear()
                    if len(timeline) == len(steps):
                        line = tuple(anchor.board().move_stack + [move for move, _ in timeline])
                        candidates[line] = (anchor, timeline)
                        break
        if len(candidates) != 1:
            continue
        anchor, timeline = next(iter(candidates.values()))
        parent = anchor
        for move, ts in timeline:
            if parent.has_variation(move):
                node = parent.variation(move)
            else:
                node = parent.add_variation(move)
                game.move_count += 1
            append_pgn_comment(node, f"[{format_timestamp(ts)}] Confirmado na revisão")
            game.move_timeline.append((node, ts))
            parent = node
        while parent.parent is not None:
            parent.parent.promote_to_main(parent)
            parent = parent.parent
        # A gap ends when a replay-supported position is visible again.
        first_confirmed = timeline[0][1]
        last_confirmed = timeline[-1][1]
        remaining_gaps = []
        for start, end in game.uncertain_intervals:
            if end <= first_confirmed or start >= last_confirmed:
                remaining_gaps.append((start, end))
                continue
            if start < first_confirmed:
                remaining_gaps.append((start, first_confirmed))
            if last_confirmed < end:
                remaining_gaps.append((last_confirmed, end))
        game.uncertain_intervals = remaining_gaps
