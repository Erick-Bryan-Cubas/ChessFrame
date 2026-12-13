from __future__ import annotations

from dataclasses import dataclass, field
import chess
import chess.pgn

from .detector import flip_matrix
from .pgn_exporter import append_pgn_comment


def board_to_matrix(board: chess.Board) -> list[list[str]]:
    """Retorna matriz 8x8 (rank 8 -> rank 1, file a -> h) com símbolos FEN ou '.'."""
    matrix: list[list[str]] = []
    for rank in range(7, -1, -1):
        row: list[str] = []
        for file in range(8):
            piece = board.piece_at(chess.square(file, rank))
            row.append(piece.symbol() if piece else ".")
        matrix.append(row)
    return matrix


def board_to_flat(board: chess.Board) -> list[str]:
    """Retorna lista de 64 casas (índice 0=a1 .. 63=h8) para comparação rápida."""
    flat = ["."] * 64
    for sq, piece in board.piece_map().items():
        flat[sq] = piece.symbol()
    return flat


def matrix_to_flat(matrix: list[list[str]]) -> list[str]:
    """Converte matriz 8x8 (rank 8 -> 1, a -> h) em lista de 64 casas (a1..h8)."""
    flat = ["."] * 64
    for r in range(8):
        rank = 7 - r
        row = matrix[r]
        for c in range(8):
            flat[chess.square(c, rank)] = row[c]
    return flat


def flat_distance(flat_a: list[str], flat_b: list[str]) -> int:
    return sum(1 for a, b in zip(flat_a, flat_b) if a != b)


def matrix_distance(mat_a: list[list[str]], mat_b: list[list[str]]) -> int:
    """Conta quantas casas diferem entre duas matrizes 8x8."""
    return sum(
        1
        for r in range(8)
        for c in range(8)
        if mat_a[r][c] != mat_b[r][c]
    )


def _changed_squares_match_flat(
    before_flat: list[str],
    after_flat: list[str],
    observed_flat: list[str],
) -> bool:
    for sq in range(64):
        if before_flat[sq] != after_flat[sq] and observed_flat[sq] != after_flat[sq]:
            return False
    return True


@dataclass(frozen=True)
class DetectedEvent:
    """Evento confirmado pelo rastreador (nova partida, lance ou retorno para variação)."""

    kind: str  # "game_start" | "move" | "variation_backtrack"
    game_index: int
    timestamp_sec: float
    san: str | None = None
    orientation: str | None = None  # "white" | "black"


@dataclass
class GameRecord:
    """Representa uma partida (com árvore de variações e linha do tempo) detectada no vídeo."""

    game_index: int
    initial_fen: str
    flipped: bool
    start_timestamp_sec: float
    pgn_game: chess.pgn.Game
    current_node: chess.pgn.GameNode
    move_count: int = 0
    visited_nodes: list[tuple[chess.pgn.GameNode, list[str]]] = field(
        default_factory=list
    )
    move_timeline: list[tuple[chess.pgn.GameNode, float]] = field(
        default_factory=list
    )
    analysis_timestamps: list[float] = field(default_factory=list)
    review_of: int | None = None


def _merge_pgn_tree(
    source: chess.pgn.GameNode,
    target: chess.pgn.GameNode,
    node_map: dict[int, chess.pgn.GameNode],
) -> None:
    node_map[id(source)] = target
    comments = getattr(source, "comments", None)
    if isinstance(comments, str):
        source_comments = [comments] if comments else []
    elif comments is not None:
        source_comments = list(comments)
    else:
        comment = getattr(source, "comment", "")
        source_comments = [comment] if comment else []

    for comment in source_comments:
        append_pgn_comment(target, comment)
    target.nags.update(getattr(source, "nags", ()))

    for source_child in source.variations:
        target_child = (
            target.variation(source_child.move)
            if target.has_variation(source_child.move)
            else target.add_variation(source_child.move)
        )
        _merge_pgn_tree(source_child, target_child, node_map)


def _count_tree_moves(node: chess.pgn.GameNode) -> int:
    return sum(1 + _count_tree_moves(child) for child in node.variations)


def _mainline_moves(game: GameRecord) -> list[chess.Move]:
    return [node.move for node in game.pgn_game.mainline()]


def _shared_prefix(left: GameRecord, right: GameRecord) -> int:
    count = 0
    for first, second in zip(_mainline_moves(left), _mainline_moves(right)):
        if first != second:
            break
        count += 1
    return count


def mark_possible_reviews(games: list[GameRecord]) -> None:
    """Marca possíveis replays longos e acelerados, sem descartá-los."""
    for index, game in enumerate(games):
        game.review_of = None
        current_moves = _mainline_moves(game)
        if len(current_moves) < 8 or len(game.move_timeline) < 2:
            continue
        current_times = sorted(ts for _, ts in game.move_timeline)
        current_duration = current_times[-1] - current_times[0]
        for original_index in range(index - 1, -1, -1):
            original = games[original_index]
            original_moves = _mainline_moves(original)
            if (
                original.review_of is not None
                or original.flipped != game.flipped
                or original.initial_fen != game.initial_fen
                or len(original.move_timeline) < 2
            ):
                continue
            shared = _shared_prefix(original, game)
            if shared < 8 or shared < 0.8 * min(len(original_moves), len(current_moves)):
                continue
            original_times = sorted(ts for _, ts in original.move_timeline)
            original_duration = original_times[-1] - original_times[0]
            if original_duration > 0 and current_duration <= original_duration * 0.65:
                game.review_of = original_index + 1
                break


def group_nearby_game_variations(
    games: list[GameRecord],
    max_gap_sec: float = 30.0,
) -> list[GameRecord]:
    """Agrupa trechos próximos com uma sequência inicial compartilhada."""
    if max_gap_sec < 0:
        raise ValueError("max_gap_sec deve ser >= 0.")

    grouped_games: list[GameRecord] = []
    last_activity_sec: dict[int, float] = {}

    for game in games:
        if game.move_count <= 0:
            continue
        game_end_sec = max(
            [game.start_timestamp_sec]
            + [timestamp for _, timestamp in game.move_timeline]
        )
        target = grouped_games[-1] if grouped_games else None
        if (
            target is not None
            and target.initial_fen == game.initial_fen
            and target.flipped == game.flipped
            and not target.pgn_game.end().board().is_game_over()
            and _shared_prefix(target, game) >= 4
            and 0
            <= game.start_timestamp_sec - last_activity_sec[id(target)]
            <= max_gap_sec
        ):
            node_map: dict[int, chess.pgn.GameNode] = {}
            _merge_pgn_tree(game.pgn_game, target.pgn_game, node_map)
            target.move_timeline.append((target.pgn_game, game.start_timestamp_sec))
            target.move_timeline.extend(
                (node_map[id(node)], timestamp)
                for node, timestamp in game.move_timeline
            )
            target.analysis_timestamps.extend(game.analysis_timestamps)

            known_nodes = {id(node) for node, _ in target.visited_nodes}
            target.visited_nodes.extend(
                (node_map[id(node)], flat)
                for node, flat in game.visited_nodes
                if id(node_map[id(node)]) not in known_nodes
            )
            target.current_node = node_map[id(game.current_node)]
            target.move_count = _count_tree_moves(target.pgn_game)
            last_activity_sec[id(target)] = max(
                last_activity_sec[id(target)], game_end_sec
            )
            continue

        grouped_games.append(game)
        last_activity_sec[id(game)] = game_end_sec

    mark_possible_reviews(grouped_games)
    return grouped_games


class MoveTracker:
    """
    Rastreador automático de múltiplas partidas, orientação (brancas/pretas),
    lances legais (1-ply e 2-ply para lances rápidos/premoves) e variações.
    """

    def __init__(
        self,
        initial_fen: str = chess.STARTING_FEN,
        debounce_frames: int = 1,
        max_mismatches: int = 2,
        max_plies: int = 3,
        orientation: str = "auto",  # "auto" | "white" | "black"
        allow_variations: bool = True,
        auto_split_games: bool = True,
    ) -> None:
        if debounce_frames < 1:
            raise ValueError("debounce_frames deve ser >= 1.")
        if max_plies < 1 or max_plies > 4:
            raise ValueError("max_plies deve ser entre 1 e 4.")
        if orientation not in ("auto", "white", "black"):
            raise ValueError("orientation deve ser 'auto', 'white' ou 'black'.")

        self.initial_fen = initial_fen
        self.debounce_frames = debounce_frames
        self.max_mismatches = max_mismatches
        self.max_plies = max_plies
        self.orientation = orientation
        self.allow_variations = allow_variations
        self.auto_split_games = auto_split_games

        self._start_flat = board_to_flat(chess.Board(chess.STARTING_FEN))
        self._initial_flat = board_to_flat(chess.Board(initial_fen))

        self.games: list[GameRecord] = []
        self.current_game: GameRecord | None = None

        self._pending_key: tuple | None = None
        self._pending_count: int = 0
        self._pending_first_ts: float = 0.0
        self._last_sequence_cache_key: tuple[int, tuple[str, ...]] | None = None
        self._last_sequence_cache_result: (
            tuple[list[chess.Move], list[str], int] | None
        ) = None

    @staticmethod
    def board_to_matrix(board: chess.Board) -> list[list[str]]:
        return board_to_matrix(board)

    def _check_flat_match_with_orientation(
        self, raw_matrix: list[list[str]], target_flat: list[str]
    ) -> tuple[bool, int] | None:
        candidates: list[tuple[int, bool]] = []
        if self.orientation in ("auto", "white"):
            dist_w = flat_distance(matrix_to_flat(raw_matrix), target_flat)
            if dist_w <= self.max_mismatches:
                candidates.append((dist_w, False))
        if self.orientation in ("auto", "black"):
            dist_b = flat_distance(matrix_to_flat(flip_matrix(raw_matrix)), target_flat)
            if dist_b <= self.max_mismatches:
                candidates.append((dist_b, True))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        best_dist, best_flipped = candidates[0]
        return best_flipped, best_dist

    def _start_new_game(
        self, fen: str, flipped: bool, timestamp_sec: float
    ) -> GameRecord:
        game_index = len(self.games) + 1
        pgn_game = chess.pgn.Game()
        if fen != chess.STARTING_FEN:
            pgn_game.setup(chess.Board(fen))
        root_flat = board_to_flat(pgn_game.board())
        record = GameRecord(
            game_index=game_index,
            initial_fen=fen,
            flipped=flipped,
            start_timestamp_sec=timestamp_sec,
            pgn_game=pgn_game,
            current_node=pgn_game,
            move_count=0,
            visited_nodes=[(pgn_game, root_flat)],
            move_timeline=[],
        )
        self.games.append(record)
        self.current_game = record
        return record

    def _find_best_move_sequence(
        self,
        board: chess.Board,
        current_flat: list[str],
        observed_flat: list[str],
    ) -> tuple[list[chess.Move], list[str], int] | None:
        current_dist = flat_distance(current_flat, observed_flat)

        best_1: tuple[int, chess.Move, str] | None = None
        for move in board.legal_moves:
            san = board.san(move)
            board.push(move)
            next_flat = board_to_flat(board)
            board.pop()

            if not _changed_squares_match_flat(current_flat, next_flat, observed_flat):
                continue

            next_dist = flat_distance(next_flat, observed_flat)
            if next_dist <= self.max_mismatches and next_dist < current_dist:
                if best_1 is None or next_dist < best_1[0]:
                    best_1 = (next_dist, move, san)

        if best_1 is not None:
            return [best_1[1]], [best_1[2]], best_1[0]

        if self.max_plies < 2 or current_dist <= self.max_mismatches:
            return None

        changed_squares = {
            sq for sq in range(64) if current_flat[sq] != observed_flat[sq]
        }
        max_search_distance = max(10, 4 * self.max_plies) + self.max_mismatches
        if current_dist > max_search_distance:
            return None

        for depth in range(2, self.max_plies + 1):
            best: tuple[int, list[chess.Move], list[str]] | None = None

            def search(
                remaining: int, moves: list[chess.Move], sans: list[str]
            ) -> None:
                nonlocal best
                for move in list(board.legal_moves):
                    if move.from_square not in changed_squares:
                        continue

                    san = board.san(move)
                    board.push(move)
                    if remaining == 1:
                        next_flat = board_to_flat(board)
                        next_dist = flat_distance(next_flat, observed_flat)
                        if (
                            next_dist <= self.max_mismatches
                            and next_dist < current_dist
                            and _changed_squares_match_flat(
                                current_flat, next_flat, observed_flat
                            )
                            and (best is None or next_dist < best[0])
                        ):
                            best = (next_dist, moves + [move], sans + [san])
                    else:
                        search(remaining - 1, moves + [move], sans + [san])
                    board.pop()

                    if best is not None and best[0] == 0:
                        return

            search(depth, [], [])
            if best is not None:
                return best[1], best[2], best[0]

        return None

    def _find_backtrack_node_index(
        self, game: GameRecord, observed_flat: list[str]
    ) -> int | None:
        for idx in range(len(game.visited_nodes) - 1, -1, -1):
            node, node_flat = game.visited_nodes[idx]
            if node is game.current_node:
                continue
            if flat_distance(node_flat, observed_flat) <= self.max_mismatches:
                return idx
        return None

    def _accumulate_pending(self, key: tuple, timestamp_sec: float) -> tuple[bool, float]:
        if self._pending_key == key:
            self._pending_count += 1
        else:
            self._pending_key = key
            self._pending_count = 1
            self._pending_first_ts = timestamp_sec

        if self._pending_count >= self.debounce_frames:
            ts = self._pending_first_ts
            self._reset_pending()
            return True, ts
        return False, timestamp_sec

    def _reset_pending(self) -> None:
        self._pending_key = None
        self._pending_count = 0
        self._pending_first_ts = 0.0

    def step(
        self,
        raw_matrix: list[list[str]],
        timestamp_sec: float,
        timestamp_formatter=None,
    ) -> list[DetectedEvent]:
        """
        Recebe a matriz 8x8 na orientação da tela (sem pré-inversão) e retorna uma lista
        de eventos confirmados (0, 1 ou 2 lances caso tenha recuperado 2-ply).
        """
        if self.current_game is None:
            start_match = self._check_flat_match_with_orientation(
                raw_matrix, self._initial_flat
            )
            if start_match is None:
                self._reset_pending()
                return []

            flipped, _ = start_match
            ready, ts = self._accumulate_pending(("START_INITIAL", flipped), timestamp_sec)
            if ready:
                rec = self._start_new_game(self.initial_fen, flipped, ts)
                return [
                    DetectedEvent(
                        kind="game_start",
                        game_index=rec.game_index,
                        timestamp_sec=ts,
                        orientation="black" if flipped else "white",
                    )
                ]
            return []

        game = self.current_game
        observed_mat = flip_matrix(raw_matrix) if game.flipped else raw_matrix
        observed_flat = matrix_to_flat(observed_mat)
        board = game.current_node.board()
        current_flat = board_to_flat(board)
        current_dist = flat_distance(current_flat, observed_flat)

        search_key = (id(game.current_node), tuple(observed_flat))
        if search_key == self._last_sequence_cache_key:
            seq_match = self._last_sequence_cache_result
        else:
            seq_match = self._find_best_move_sequence(
                board, current_flat, observed_flat
            )
            self._last_sequence_cache_key = search_key
            self._last_sequence_cache_result = seq_match
        if seq_match is not None:
            moves, sans, _ = seq_match
            key = ("MOVES", tuple(m.uci() for m in moves))
            ready, ts = self._accumulate_pending(key, timestamp_sec)
            if ready:
                events: list[DetectedEvent] = []
                for move, san in zip(moves, sans):
                    existing_child = (
                        game.current_node.variation(move)
                        if game.current_node.has_variation(move)
                        else None
                    )
                    if existing_child is not None:
                        game.current_node = existing_child
                    else:
                        next_node = game.current_node.add_variation(move)
                        ts_label = (
                            f"[{timestamp_formatter(ts)}]"
                            if timestamp_formatter is not None
                            else f"[{int(ts)}s]"
                        )
                        append_pgn_comment(next_node, ts_label)
                        game.current_node = next_node
                        game.move_count += 1
                        game.visited_nodes.append(
                            (next_node, board_to_flat(next_node.board()))
                        )
                        game.move_timeline.append((next_node, ts))
                    events.append(
                        DetectedEvent(
                            kind="move",
                            game_index=game.game_index,
                            timestamp_sec=ts,
                            san=san,
                            orientation="black" if game.flipped else "white",
                        )
                    )
                return events
            return []

        if current_dist <= self.max_mismatches:
            self._reset_pending()
            return []

        if self.auto_split_games and game.move_count >= 2:
            new_start = self._check_flat_match_with_orientation(
                raw_matrix, self._start_flat
            )
            if new_start is not None:
                flipped, _ = new_start
                ready, ts = self._accumulate_pending(("NEW_GAME", flipped), timestamp_sec)
                if ready:
                    rec = self._start_new_game(chess.STARTING_FEN, flipped, ts)
                    return [
                        DetectedEvent(
                            kind="game_start",
                            game_index=rec.game_index,
                            timestamp_sec=ts,
                            orientation="black" if flipped else "white",
                        )
                    ]
                return []

        if self.allow_variations and game.move_count >= 1:
            back_idx = self._find_backtrack_node_index(game, observed_flat)
            if back_idx is not None:
                ready, ts = self._accumulate_pending(("BACKTRACK", back_idx), timestamp_sec)
                if ready:
                    game.current_node = game.visited_nodes[back_idx][0]
                    game.analysis_timestamps.append(ts)
                    game.move_timeline.append((game.current_node, ts))
                    return [
                        DetectedEvent(
                            kind="variation_backtrack",
                            game_index=game.game_index,
                            timestamp_sec=ts,
                            orientation="black" if game.flipped else "white",
                        )
                    ]
                return []

        self._reset_pending()
        return []
