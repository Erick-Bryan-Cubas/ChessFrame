from __future__ import annotations

from pathlib import Path
from bisect import bisect_right
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .move_tracker import GameRecord
    from .transcriber import TranscriptSegment


def format_timestamp(seconds: float) -> str:
    """Formata segundos em MM:SS ou HH:MM:SS."""
    total = max(0, int(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def sanitize_pgn_text(text: str) -> str:
    """Remove/substitui caracteres que quebram comentários PGN (como chaves '{' e '}')."""
    safe = text.replace("{", "(").replace("}", ")").replace(";", ",")
    return re.sub(r"\s+", " ", safe).strip()


def join_transcript_chunks(chunks: list[str]) -> str:
    """Junta palavras do ASR sem espaços antes de pontuação ou hífens internos."""
    text = " ".join(chunks)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"(?<=\w)\s+-(?=\w)", "-", text)
    return sanitize_pgn_text(text)


def has_pgn_comment(node: object) -> bool:
    """Verifica se um nó PGN já possui comentário (compatível com python-chess 1.x e 2.x)."""
    if hasattr(node, "comments"):
        return bool(getattr(node, "comments"))
    return bool(getattr(node, "comment", ""))


def append_pgn_comment(node: object, text: str) -> None:
    """
    Anexa comentário a um Game ou ChildNode em um único bloco `{ ... }`,
    compatível com python-chess 2.x (`node.comments`) e 1.x (`node.comment`).
    """
    clean_text = sanitize_pgn_text(text)
    if not clean_text:
        return

    if hasattr(node, "comments"):
        comments = getattr(node, "comments")
        if isinstance(comments, list):
            if not comments:
                comments.append(clean_text)
            elif clean_text not in comments[-1]:
                comments[-1] = f"{comments[-1]} {clean_text}".strip()
            return
        if isinstance(comments, str):
            if clean_text not in comments:
                new_val = f"{comments} {clean_text}".strip() if comments else clean_text
                setattr(node, "comments", new_val)
            return
        try:
            current_list = list(comments)
            if not current_list:
                current_list.append(clean_text)
            elif clean_text not in current_list[-1]:
                current_list[-1] = f"{current_list[-1]} {clean_text}".strip()
            setattr(node, "comments", current_list)
            return
        except Exception:
            pass

    if hasattr(node, "comment"):
        existing = getattr(node, "comment") or ""
        if clean_text in existing:
            return
        new_val = f"{existing} {clean_text}".strip() if existing else clean_text
        setattr(node, "comment", new_val)


def align_transcript_to_games(
    games: list[GameRecord],
    segments: list[TranscriptSegment],
    comment_offset_sec: float = 1.5,
    max_tail_sec: float | None = None,
) -> int:
    """
    Alinha segmentos transcritos aos nós (início de partida e lances) das partidas detectadas.

    Cada segmento é associado ao último evento cujo timestamp ajustado
    (`event_ts - comment_offset_sec`) ocorreu antes ou no ponto médio da fala.
    Por padrão, a primeira e a última janela também cobrem o início e o fim
    da transcrição. Um limite explícito de cauda restaura a janela limitada.
    Retorna a quantidade de nós que receberam comentário falado.
    """
    if not segments:
        return 0

    non_empty_games = [g for g in games if g.move_count > 0]
    if not non_empty_games:
        return 0

    if max_tail_sec is None:
        anchors = []
        for record in non_empty_games:
            root = record.pgn_game
            original_nodes = {}
            if record.review_of is not None and 1 <= record.review_of <= len(non_empty_games):
                original = non_empty_games[record.review_of - 1]
                stack = [original.pgn_game]
                while stack:
                    node = stack.pop()
                    position = " ".join(node.board().fen().split()[:4])
                    original_nodes.setdefault(position, []).append(node)
                    stack.extend(node.variations)
            anchors.append((record.start_timestamp_sec, root, record, "Análise" if record.activity == "analysis" else ""))
            visits = {}
            for node, _ in record.move_timeline:
                visits[id(node)] = visits.get(id(node), 0) + 1
            for node, ts in record.move_timeline:
                label = ""
                target = node
                if record.review_of is not None and (record.review_start is None or ts >= record.review_start):
                    position = " ".join(node.board().fen().split()[:4])
                    matches = original_nodes.get(position, [])
                    if len(matches) == 1:
                        target = matches[0]
                    label = "Revisão"
                elif record.activity == "analysis":
                    label = "Análise"
                elif ts in record.analysis_timestamps or visits[id(node)] > 1:
                    label = "Análise" if ts in record.analysis_timestamps else "Posição exibida"
                anchors.append((ts, target, record, label))
        anchors.sort(key=lambda item: item[0])
        times = [ts - comment_offset_sec for ts, _, _, _ in anchors]
        grouped = {}
        for seg in sorted(segments, key=lambda s: (s.start, s.end)):
            index = max(0, bisect_right(times, seg.midpoint) - 1)
            ts, node, record, label = anchors[index]
            gap = next((start for start, end in record.uncertain_intervals
                        if start <= seg.midpoint < end), None)
            if gap is None and record.review_start is not None and seg.midpoint < record.review_start - comment_offset_sec:
                if record.review_start - record.start_timestamp_sec > 20:
                    gap = record.start_timestamp_sec
            if gap is not None:
                label, ts, node = "Posição indeterminada", gap, record.pgn_game
            key = (id(node), ts, label)
            grouped.setdefault(key, (node, []))[1].append(seg.text)
        for (_, ts, label), (node, chunks) in grouped.items():
            comment = join_transcript_chunks(chunks)
            if label:
                comment = f"[{format_timestamp(ts)}] {label} | {comment}"
            append_pgn_comment(node, comment)
        return len({id(node) for node, _ in grouped.values()})

    windows: list[tuple[float, float, object]] = []
    for g_idx, record in enumerate(non_empty_games):
        next_game_start = (
            non_empty_games[g_idx + 1].start_timestamp_sec - comment_offset_sec
            if g_idx + 1 < len(non_empty_games)
            else None
        )

        anchors: list[tuple[float, object]] = [
            (record.start_timestamp_sec, record.pgn_game)
        ]
        for node, ts in sorted(record.move_timeline, key=lambda item: item[1]):
            anchors.append((ts, node))

        for a_idx, (ts, node) in enumerate(anchors):
            win_start = ts - comment_offset_sec
            if a_idx + 1 < len(anchors):
                win_end = anchors[a_idx + 1][0] - comment_offset_sec
            else:
                win_end = ts + max_tail_sec
                if next_game_start is not None:
                    win_end = min(win_end, next_game_start)

            if win_end > win_start:
                windows.append((win_start, win_end, node))

    if not windows:
        return 0

    texts_by_node_id: dict[int, list[str]] = {}
    node_by_id: dict[int, object] = {}

    w_idx = 0
    for seg in sorted(segments, key=lambda s: s.start):
        mid = seg.midpoint
        while w_idx < len(windows) and mid >= windows[w_idx][1]:
            w_idx += 1
        if w_idx >= len(windows):
            break
        win_start, win_end, node = windows[w_idx]
        if win_start <= mid < win_end:
            nid = id(node)
            node_by_id[nid] = node
            texts_by_node_id.setdefault(nid, []).append(seg.text)

    annotated_nodes = 0
    for nid, chunks in texts_by_node_id.items():
        combined = join_transcript_chunks(chunks)
        if combined:
            append_pgn_comment(node_by_id[nid], combined)
            annotated_nodes += 1

    return annotated_nodes


def export_games_pgn(
    games: list[GameRecord],
    output_path: Path,
    event_name: str = "ChessFrame",
    transcript_segments: list[TranscriptSegment] | None = None,
    comment_offset_sec: float = 1.5,
    max_tail_sec: float | None = None,
    extra_headers: dict[str, str] | None = None,
) -> Path:
    """Exporta partidas (com variações, timestamps e comentários falados) em um único .pgn."""
    non_empty_games = [g for g in games if g.move_count > 0]

    for idx, record in enumerate(non_empty_games, start=1):
        pgn_game = record.pgn_game
        pgn_game.headers["Event"] = event_name
        pgn_game.headers["Round"] = str(idx)
        if record.activity == "game" and pgn_game.headers.get("Result", "*") == "*":
            outcome = pgn_game.end().board().outcome()
            if outcome is not None:
                pgn_game.headers["Result"] = outcome.result()
        if record.review_of is not None:
            pgn_game.headers["Video2PGNType"] = "possible_review"
            pgn_game.headers["Video2PGNReviewOf"] = str(record.review_of)
            if record.review_start is not None:
                pgn_game.headers["Video2PGNReviewAt"] = format_timestamp(record.review_start)
        else:
            pgn_game.headers["Video2PGNType"] = record.activity
            if record.analysis_of is not None:
                pgn_game.headers["Video2PGNAnalysisOf"] = str(record.analysis_of)
        if record.analysis_timestamps:
            pgn_game.headers["Video2PGNAnalysisAt"] = ", ".join(
                format_timestamp(ts) for ts in record.analysis_timestamps
            )
        for field in ("Type", "ReviewOf", "ReviewAt", "AnalysisOf", "AnalysisAt"):
            if f"Video2PGN{field}" in pgn_game.headers:
                pgn_game.headers[f"ChessFrame{field}"] = pgn_game.headers[f"Video2PGN{field}"]
        if extra_headers:
            for key, value in extra_headers.items():
                pgn_game.headers[key] = value
        if not has_pgn_comment(pgn_game):
            orient = "Pretas embaixo" if record.flipped else "Brancas embaixo"
            append_pgn_comment(
                pgn_game,
                f"Início [{format_timestamp(record.start_timestamp_sec)}] | {orient}",
            )

    if transcript_segments:
        align_transcript_to_games(
            games=non_empty_games,
            segments=transcript_segments,
            comment_offset_sec=comment_offset_sec,
            max_tail_sec=max_tail_sec,
        )

    blocks = [str(record.pgn_game).strip() for record in non_empty_games]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n\n".join(blocks) + ("\n" if blocks else "")
    output_path.write_text(content, encoding="utf-8")
    return output_path
