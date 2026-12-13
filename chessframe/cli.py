from __future__ import annotations

import argparse
import gc
from dataclasses import asdict
from pathlib import Path
import re
import chess
import cv2

from .detector import PieceDetector
from .model_manager import DEFAULT_MODEL_PATH, ensure_model_weights
from .move_tracker import MoveTracker, group_nearby_game_variations
from .observations import Observation, scan_video
from .pgn_exporter import export_games_pgn
from .pipeline_cache import PipelineCache, file_identity
from .puzzles import Puzzle, detect_puzzles, export_puzzles
from .review_recovery import recover_mates_seen_in_live_play
from .tracking import deserialize_games, save_debug_frames, serialize_games, track_observations
from .transcriber import (
    DEFAULT_ASR_BACKEND,
    DEFAULT_LANGUAGE,
    DEFAULT_ASR_DEVICE,
    DEFAULT_ASR_DTYPE,
    DEFAULT_ASR_MODEL,
    DEFAULT_WHISPER_MODEL,
    TranscriptSegment,
    TranscriptionInterrupted,
    extract_transcript,
    save_transcript_srt,
)
from .video_source import resolve_video_source

DEFAULT_OUTPUT_DIR = Path("pgn")
DEFAULT_CACHE_DIR = Path(".cache/chessframe")


def select_board_roi(video_path: Path, start_sec: float = 0.0) -> tuple[int, int, int, int]:
    """Opcional: abre um frame do vídeo para seleção manual da região do tabuleiro."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")

    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Não foi possível ler o frame do vídeo.")

    roi = cv2.selectROI(
        "Selecione o tabuleiro 8x8 e pressione ENTER ou SPACE",
        frame,
        fromCenter=False,
        showCrosshair=True,
    )
    cv2.destroyAllWindows()

    x, y, w, h = (int(v) for v in roi)
    if w <= 0 or h <= 0:
        raise RuntimeError("Seleção cancelada ou região inválida.")
    print(f"ROI selecionada manualmente: --bbox {x} {y} {w} {h}")
    return (x, y, w, h)


def process_video(
    source: str,
    model_path: Path = DEFAULT_MODEL_PATH,
    output_pgn: Path | None = None,
    bbox: tuple[int, int, int, int] | None = None,
    select_roi: bool = False,
    fps_sample: float = 2.0,
    conf: float = 0.35,
    board_conf: float = 0.40,
    debounce: int = 1,
    max_mismatches: int = 2,
    max_plies: int = 3,
    variation_gap: float = 30.0,
    orientation: str = "auto",
    initial_fen: str = chess.STARTING_FEN,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    motion_threshold: float = 0.5,
    auto_download: bool = True,
    extract_comments: bool = True,
    subtitles_path: Path | None = None,
    asr_model: str = DEFAULT_WHISPER_MODEL,
    asr_backend: str = DEFAULT_ASR_BACKEND,
    language: str | None = DEFAULT_LANGUAGE,
    asr_device: str = DEFAULT_ASR_DEVICE,
    asr_dtype: str = DEFAULT_ASR_DTYPE,
    comment_offset: float = 1.5,
    max_comment_tail: float | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    retrack: bool = False,
    retranscribe: bool = False,
    debug: bool = False,
    mode: str = "auto",
    puzzle_turn: str | None = None,
    test_tag: bool = True,
) -> Path:
    """Extrai partidas, puzzles e transcrição de um vídeo."""
    if mode not in ("auto", "games", "puzzles") or puzzle_turn not in (None, "white", "black"):
        raise ValueError("Modo de extração ou lado a jogar inválido.")
    resolved = resolve_video_source(
        source,
        download_subtitles=extract_comments and subtitles_path is None,
        language=language,
    )
    video_path = resolved.video_path
    event_title = resolved.title
    effective_subtitles = subtitles_path if subtitles_path is not None else resolved.subtitle_path

    resolved_model = ensure_model_weights(model_path, auto_download=auto_download)

    selected_asr_model = _resolve_asr_model(asr_backend, asr_model)
    model_headers: dict[str, str] | None = None
    puzzle_metadata: dict[str, object] | None = None
    explicit_output = output_pgn is not None
    output_pgn = resolve_output_path(event_title, output_pgn, output_dir)
    if test_tag:
        file_tag, model_headers, puzzle_metadata = build_test_tag_metadata(
            resolved_model,
            extract_comments=extract_comments,
            subtitles_path=effective_subtitles,
            asr_backend=asr_backend,
            asr_model=selected_asr_model,
        )
        if not explicit_output:
            output_pgn = apply_filename_tag(output_pgn, file_tag)

    fixed_bbox: tuple[int, int, int, int] | None = bbox
    if select_roi:
        fixed_bbox = select_board_roi(video_path, start_sec=start_sec)

    if fps_sample <= 0 or start_sec < 0 or (end_sec is not None and end_sec <= start_sec):
        raise ValueError("Informe FPS positivo e um intervalo de vídeo válido.")
    cache = PipelineCache(
        video_path, cache_dir,
        legacy_root=Path(".cache/video2pgn") if cache_dir == DEFAULT_CACHE_DIR else None,
    )
    detection_settings = [1, file_identity(resolved_model), fixed_bbox, fps_sample,
                          conf, board_conf, start_sec, end_sec, motion_threshold]
    detection_path = cache.path("detections", detection_settings)
    timeline_settings = [10, detection_settings, initial_fen, debounce,
                         max_mismatches, max_plies, orientation, variation_gap]
    timeline_path = cache.path("timeline", timeline_settings)
    puzzle_path = cache.path("puzzles", [1, timeline_settings, mode, puzzle_turn])
    timeline = cache.load(timeline_path) if not retrack and not debug else None
    games = None
    puzzles: list[Puzzle] | None = [] if mode == "games" else None
    if puzzles is None and not retrack and not debug:
        saved_puzzles = cache.load(puzzle_path)
        if saved_puzzles is not None:
            try:
                puzzles = [Puzzle(**entry) for entry in saved_puzzles]
            except (KeyError, TypeError, ValueError):
                pass
    if timeline is not None:
        try:
            games = deserialize_games(timeline["games"])
        except (KeyError, TypeError, ValueError):
            timeline = None
    interrupted = False
    diagnostic = [] if debug else None
    yolo_calls = 0
    observations: list[Observation] = []
    detection_reused = False
    if games is None or puzzles is None:
        saved_detections = cache.load(detection_path)
        if saved_detections is not None:
            try:
                observations = [Observation(**entry) for entry in saved_detections["observations"]]
                detection_reused = True
            except (KeyError, TypeError, ValueError):
                pass
        if not detection_reused:
            detector = PieceDetector(model_path=resolved_model, conf=conf, verbose=False)
            try:
                yolo_calls = scan_video(
                    video_path, detector, observations, bbox=fixed_bbox, fps=fps_sample,
                    start=start_sec, end=end_sec, board_conf=board_conf,
                    motion_threshold=motion_threshold,
                )
                cache.write(detection_path, {
                    "calls": yolo_calls, "observations": [asdict(obs) for obs in observations],
                })
            except KeyboardInterrupt:
                interrupted = True
            finally:
                del detector
                gc.collect()
                import torch
                torch.cuda.empty_cache()
        sampled_frames = len(observations)
    else:
        sampled_frames = timeline["frames"]
    if games is None:
        tracker = MoveTracker(
            initial_fen=initial_fen, debounce_frames=debounce, max_mismatches=max_mismatches,
            max_plies=max_plies, orientation=orientation, reject_ambiguous=True,
        )
        try:
            track_observations(observations, tracker, debug=diagnostic, show_progress=detection_reused)
        except KeyboardInterrupt:
            interrupted = True
        games = group_nearby_game_variations(tracker.games, max_gap_sec=variation_gap)
        recover_mates_seen_in_live_play(games, observations, max_plies)
        if not interrupted:
            cache.write(timeline_path, {"games": serialize_games(games), "frames": sampled_frames})
    if puzzles is None:
        puzzles = detect_puzzles(
            observations, games, orientation=orientation, turn=puzzle_turn,
            forced=mode == "puzzles",
        )
        if not interrupted:
            cache.write(puzzle_path, [asdict(puzzle) for puzzle in puzzles])
    if diagnostic is not None:
        diagnostic_path = output_pgn.with_suffix(".diagnostico.json")
        cache.write(diagnostic_path, {
            "frames": diagnostic, "timeline": serialize_games(games),
            "puzzles": [asdict(puzzle) for puzzle in puzzles],
        })
    valid_games = [game for game in games if game.move_count > 0]
    manifest = None
    if mode != "games" and (puzzles or mode == "puzzles" or output_pgn.with_suffix(".puzzles.json").exists()):
        manifest = export_puzzles(
            puzzles, output_pgn, event_title,
            extra_headers=model_headers, metadata=puzzle_metadata,
        )
    write_games = mode == "games" or (mode == "auto" and (valid_games or not puzzles))
    transcript_segments: list[TranscriptSegment] = []
    if extract_comments and not interrupted:
        selected_model = selected_asr_model
        subtitle_identity = file_identity(effective_subtitles) if effective_subtitles and effective_subtitles.is_file() else None
        transcript_cache_path = cache.path("transcript", [1, subtitle_identity, asr_backend, selected_model,
                                                         language, asr_device, asr_dtype, start_sec, end_sec, event_title])
        try:
            cached_segments = cache.read(transcript_cache_path) if not retranscribe else None
            if cached_segments is not None:
                try:
                    transcript_segments = [TranscriptSegment(**entry) for entry in cached_segments]
                except (TypeError, ValueError):
                    cached_segments = None
            if cached_segments is None:
                transcript_segments = extract_transcript(
                    video_path=video_path, subtitle_path=effective_subtitles, asr_model=selected_model,
                    backend=asr_backend, language=language, device=asr_device, dtype=asr_dtype,
                    start_sec=start_sec, end_sec=end_sec, video_title=event_title,
                )
                cache.write(transcript_cache_path, [asdict(segment) for segment in transcript_segments])
        except TranscriptionInterrupted as exc:
            interrupted = True
            transcript_segments = exc.segments
            print("\nTranscrição interrompida. Salvando os trechos concluídos...")
        except KeyboardInterrupt:
            interrupted = True
            print(
                "\nTranscrição interrompida pelo usuário. Salvando PGN apenas com timestamps..."
            )
        except Exception:
            if manifest is not None:
                print(f"Posições salvas em: {manifest}")
            if not write_games:
                raise
            partial_path = output_pgn.with_suffix(".parcial.pgn")
            suffix = 2
            while partial_path.exists():
                partial_path = output_pgn.with_suffix(f".parcial-{suffix}.pgn")
                suffix += 1
            export_games_pgn(
                games=games,
                output_path=partial_path,
                event_name=event_title,
                extra_headers=model_headers,
            )
            print(f"Falha na transcrição. Lances salvos em: {partial_path}")
            raise

    if transcript_segments:
        transcript_path = output_pgn.with_suffix(".transcricao.srt")
        if effective_subtitles is not None and transcript_path.resolve() == effective_subtitles.resolve():
            transcript_path = output_pgn.with_suffix(".transcricao-extraida.srt")
        save_transcript_srt(transcript_segments, transcript_path)

    saved_path = manifest
    if write_games:
        saved_path = export_games_pgn(
            games=games,
            output_path=output_pgn,
            event_name=event_title,
            transcript_segments=transcript_segments,
            comment_offset_sec=comment_offset,
            max_tail_sec=max_comment_tail,
            extra_headers=model_headers,
        )

    total_moves = sum(g.move_count for g in valid_games)
    possible_reviews = sum(g.review_of is not None for g in valid_games)
    analyses = sum(g.activity == "analysis" for g in valid_games)
    game_count = sum(g.activity == "game" for g in valid_games)
    uncertain_count = len(valid_games) - possible_reviews - analyses - game_count
    status = "Parcial salvo" if interrupted else "Concluído"
    if write_games:
        print(
            f"{status}! PGN salvo em: {saved_path} "
            f"({game_count} partida(s) detectada(s), {analyses} análise(s), "
            f"{possible_reviews} possível(is) revisão(ões), {uncertain_count} sem classificação segura, "
            f"{total_moves} lance(s), "
            f"{len(transcript_segments)} trechos de comentário, "
            f"{yolo_calls} inferências YOLO em {sampled_frames} frames amostrados)."
        )
    if manifest is not None:
        fen_count = sum(puzzle.fen is not None for puzzle in puzzles)
        print(f"Posições salvas em: {manifest} ({len(puzzles)} registro(s), {fen_count} FEN(s)).")
    if transcript_segments:
        print(f"Transcrição salva em: {transcript_path}")
    if diagnostic is not None:
        save_debug_frames(video_path, output_pgn.with_suffix(".diagnostico"), games)
        print(f"Diagnóstico salvo em: {diagnostic_path}")
    assert saved_path is not None
    return saved_path


def _resolve_asr_model(asr_backend: str, asr_model: str) -> str:
    if asr_backend == "whisper" and asr_model == DEFAULT_ASR_MODEL:
        return DEFAULT_WHISPER_MODEL
    if asr_backend == "qwen" and asr_model == DEFAULT_WHISPER_MODEL:
        return DEFAULT_ASR_MODEL
    return asr_model


def _sanitize_filename_tag(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    return cleaned.strip("-.") or "model"


def build_test_tag_metadata(
    vision_model: Path,
    *,
    extract_comments: bool,
    subtitles_path: Path | None,
    asr_backend: str,
    asr_model: str,
) -> tuple[str, dict[str, str], dict[str, object]]:
    """Monta a tag de teste com os modelos usados para nomes de arquivo e cabeçalhos."""
    vision_name = vision_model.name
    if not extract_comments:
        asr_label = "none"
        file_tag = _sanitize_filename_tag(f"yolo-{vision_model.stem}")
    elif subtitles_path is not None:
        asr_label = f"subtitles:{subtitles_path.name}"
        file_tag = _sanitize_filename_tag(f"subtitles-yolo-{vision_model.stem}")
    else:
        asr_label = f"{asr_backend}/{asr_model}"
        short_model = asr_model.rsplit("/", 1)[-1]
        file_tag = _sanitize_filename_tag(f"{asr_backend}-{short_model}")
    headers = {
        "ChessFrameTestTag": file_tag,
        "ChessFrameVisionModel": vision_name,
        "ChessFrameASRModel": asr_label,
    }
    metadata: dict[str, object] = {
        "test_tag": file_tag,
        "models": {"vision": vision_name, "asr": asr_label},
    }
    return file_tag, headers, metadata


def apply_filename_tag(path: Path, tag: str) -> Path:
    """Anexa a tag ao nome base do arquivo preservando a extensão."""
    return path.with_name(f"{path.stem}-{tag}{path.suffix}")


def resolve_output_path(
    event_title: str,
    output_pgn: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Resolve o PGN padrão na pasta de saída ou preserva o caminho explícito."""
    if output_pgn is not None:
        return output_pgn
    return output_dir / f"{event_title}.pgn"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chessframe",
        description="Extrai partidas, puzzles e comentários de vídeos de xadrez.",
    )
    parser.add_argument(
        "source",
        type=str,
        help="Caminho de vídeo local (.mp4, .mkv, ...) OU link do YouTube.",
    )
    parser.add_argument(
        "--mode", choices=("auto", "games", "puzzles"), default="auto",
        help="Por padrão, detecta partidas e puzzles. Use games ou puzzles para limitar a saída.",
    )
    parser.add_argument(
        "--puzzle-turn", choices=("white", "black"),
        help="Informa o lado a jogar nos puzzles do trecho selecionado.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Caminho do PGN e nome base dos arquivos de puzzle e da transcrição.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Pasta dos PGNs gerados quando --output não é informado (padrão: pgn).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Pesos .pt do modelo YOLO (padrão: {DEFAULT_MODEL_PATH}, baixado automaticamente).",
    )
    parser.add_argument(
        "--no-auto-download",
        action="store_true",
        help="Desativa o download automático do modelo YOLO caso o .pt não exista.",
    )
    parser.add_argument(
        "--no-comments",
        action="store_true",
        help="Desativa a extração automática de comentários falados (grava apenas timestamps).",
    )
    parser.add_argument(
        "--subtitles",
        type=Path,
        default=None,
        help="Opcional: arquivo de legenda .vtt/.srt para extrair comentários sem rodar transcrição.",
    )
    parser.add_argument(
        "--asr-backend",
        choices=("whisper", "qwen"),
        default=DEFAULT_ASR_BACKEND,
        help="Motor de transcrição: whisper (padrão) ou qwen.",
    )
    parser.add_argument(
        "--asr-model",
        "--whisper-model",
        dest="asr_model",
        type=str,
        default=DEFAULT_WHISPER_MODEL,
        help=f"Modelo ASR (padrão: {DEFAULT_WHISPER_MODEL} para whisper; {DEFAULT_ASR_MODEL} para qwen).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=DEFAULT_LANGUAGE,
        help="Idioma do áudio/legenda (ex.: pt, en). Padrão: detecção automática.",
    )
    parser.add_argument(
        "--asr-device",
        "--whisper-device",
        dest="asr_device",
        type=str,
        choices=("cuda",),
        default=DEFAULT_ASR_DEVICE,
        help="Dispositivo de inferência. Apenas cuda é permitido.",
    )
    parser.add_argument(
        "--asr-dtype",
        "--whisper-compute",
        dest="asr_dtype",
        type=str,
        choices=("float16",),
        default=DEFAULT_ASR_DTYPE,
        help="Precisão usada pelo modelo ASR (float16).",
    )
    parser.add_argument(
        "--comment-offset",
        type=float,
        default=1.5,
        help="Recuo em segundos para alinhar falas ditas logo antes do lance (padrão: 1.5).",
    )
    parser.add_argument(
        "--max-comment-tail",
        type=float,
        default=None,
        help="Limita comentários após o último lance de cada partida; por padrão não há limite.",
    )
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Opcional: fixa o recorte (X Y W H) em vez de detectar automaticamente.",
    )
    parser.add_argument(
        "--select-roi",
        action="store_true",
        help="Opcional: abre janela para selecionar o tabuleiro manualmente.",
    )
    parser.add_argument(
        "--orientation",
        choices=("auto", "white", "black"),
        default="auto",
        help="Orientação do tabuleiro (padrão: auto).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Frames amostrados por segundo (padrão: 2.0).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confiança mínima do YOLO para peças (padrão: 0.35).",
    )
    parser.add_argument(
        "--board-conf",
        type=float,
        default=0.40,
        help="Confiança mínima do YOLO para detectar o tabuleiro (padrão: 0.40).",
    )
    parser.add_argument(
        "--debounce",
        type=int,
        default=1,
        help="Frames consecutivos consistentes para confirmar um lance (padrão: 1).",
    )
    parser.add_argument(
        "--max-mismatches",
        type=int,
        default=2,
        help="Tolerância de casas divergentes por ruído/setas (padrão: 2).",
    )
    parser.add_argument(
        "--max-plies",
        type=int,
        choices=(1, 2, 3, 4),
        default=3,
        help="Recupera até N meios-lances seguidos entre frames (padrão: 3).",
    )
    parser.add_argument(
        "--variation-gap",
        type=float,
        default=30.0,
        help=(
            "Intervalo máximo, em segundos, para agrupar registros adjacentes "
            "com o mesmo FEN inicial como variações (padrão: 30)."
        ),
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Segundo inicial para começar a análise (padrão: 0).",
    )
    parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="Segundo final opcional para encerrar a análise.",
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.5,
        help="Limiar de mudança de pixel para pular YOLO em frames parados (padrão: 0.5).",
    )
    parser.add_argument(
        "--initial-fen",
        type=str,
        default=chess.STARTING_FEN,
        help="FEN inicial customizado caso o vídeo comece no meio de uma posição.",
    )
    parser.add_argument("--retrack", action="store_true", help="Refaz o rastreamento com as detecções em cache.")
    parser.add_argument("--retranscribe", action="store_true", help="Refaz a etapa de transcrição.")
    parser.add_argument("--no-cache", action="store_true", help="Processa as etapas sem ler ou gravar cache.")
    parser.add_argument("--debug", action="store_true", help="Salva diagnóstico das posições e capturas de pontos relevantes.")
    parser.add_argument(
        "--test-tag",
        "--tag-teste",
        dest="test_tag",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Inclui o nome do modelo usado nos arquivos exportados e nos cabeçalhos PGN/JSON (padrão: ativo; use --no-test-tag para desativar).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    process_video(
        source=args.source,
        model_path=args.model,
        output_pgn=args.output,
        bbox=tuple(args.bbox) if args.bbox is not None else None,
        select_roi=args.select_roi,
        fps_sample=args.fps,
        conf=args.conf,
        board_conf=args.board_conf,
        debounce=args.debounce,
        max_mismatches=args.max_mismatches,
        max_plies=args.max_plies,
        variation_gap=args.variation_gap,
        orientation=args.orientation,
        initial_fen=args.initial_fen,
        start_sec=args.start,
        end_sec=args.end,
        motion_threshold=args.motion_threshold,
        auto_download=not args.no_auto_download,
        extract_comments=not args.no_comments,
        subtitles_path=args.subtitles,
        asr_model=args.asr_model,
        asr_backend=args.asr_backend,
        language=args.language,
        asr_device=args.asr_device,
        asr_dtype=args.asr_dtype,
        comment_offset=args.comment_offset,
        max_comment_tail=args.max_comment_tail,
        output_dir=args.output_dir,
        cache_dir=None if args.no_cache else DEFAULT_CACHE_DIR,
        retrack=args.retrack,
        retranscribe=args.retranscribe,
        debug=args.debug,
        mode=args.mode,
        puzzle_turn=args.puzzle_turn,
        test_tag=args.test_tag,
    )


if __name__ == "__main__":
    main()
