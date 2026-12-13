from __future__ import annotations

import argparse
import gc
from pathlib import Path
import chess
import cv2
import numpy as np
from alive_progress import alive_bar

from .detector import PieceDetector
from .model_manager import DEFAULT_MODEL_PATH, ensure_model_weights
from .move_tracker import MoveTracker, group_nearby_game_variations
from .pgn_exporter import export_games_pgn, format_timestamp
from .transcriber import (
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


def _crop_signature(board_crop: np.ndarray) -> np.ndarray:
    """Assinatura leve em escala de cinza (128x128) para detectar se o tabuleiro mudou."""
    small = cv2.resize(board_crop, (128, 128), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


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
    asr_model: str = DEFAULT_ASR_MODEL,
    asr_backend: str = "qwen",
    language: str | None = DEFAULT_LANGUAGE,
    asr_device: str = DEFAULT_ASR_DEVICE,
    asr_dtype: str = DEFAULT_ASR_DTYPE,
    comment_offset: float = 1.5,
    max_comment_tail: float | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Pipeline automático completo: vídeo/URL -> YOLO -> transcrição -> arquivo PGN."""
    resolved = resolve_video_source(
        source,
        download_subtitles=extract_comments and subtitles_path is None,
        language=language,
    )
    video_path = resolved.video_path
    event_title = resolved.title
    effective_subtitles = subtitles_path if subtitles_path is not None else resolved.subtitle_path

    resolved_model = ensure_model_weights(model_path, auto_download=auto_download)

    output_pgn = resolve_output_path(event_title, output_pgn, output_dir)

    fixed_bbox: tuple[int, int, int, int] | None = bbox
    if select_roi:
        fixed_bbox = select_board_roi(video_path, start_sec=start_sec)

    detector = PieceDetector(model_path=resolved_model, conf=conf, verbose=False)
    tracker = MoveTracker(
        initial_fen=initial_fen,
        debounce_frames=debounce,
        max_mismatches=max_mismatches,
        max_plies=max_plies,
        orientation=orientation,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_duration = total_frames / native_fps if total_frames > 0 else 0.0
    frame_interval = max(1, int(round(native_fps / max(fps_sample, 0.1))))

    start_frame = max(0, int(round(start_sec * native_fps)))
    end_frame = (
        min(total_frames, int(round(end_sec * native_fps)))
        if (end_sec is not None and total_frames > 0)
        else (int(round(end_sec * native_fps)) if end_sec is not None else total_frames)
    )
    has_frame_limit = total_frames > 0 or end_sec is not None

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_bbox = fixed_bbox
    last_sig: np.ndarray | None = None
    last_raw_matrix: list[list[str]] | None = None
    yolo_calls = 0
    sampled_frames = 0

    frame_idx = start_frame
    interrupted = False
    progress_total = (
        max(1, (max(0, end_frame - start_frame) + frame_interval - 1) // frame_interval)
        if has_frame_limit
        else None
    )

    with alive_bar(
        progress_total,
        title="Extraindo PGN",
        enrich_print=False,
    ) as pgn_progress:
        try:
            while True:
                if has_frame_limit and frame_idx >= end_frame:
                    break

                is_sample = (frame_idx - start_frame) % frame_interval == 0
                if not is_sample:
                    if not cap.grab():
                        break
                    frame_idx += 1
                    continue

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                sampled_frames += 1
                pgn_progress()
                timestamp_sec = frame_idx / native_fps

                # 1. Detecção automática do tabuleiro (se não estiver fixado)
                if current_bbox is None:
                    detected_bbox = detector.detect_board_bbox(frame, board_conf=board_conf)
                    yolo_calls += 1
                    if detected_bbox is not None:
                        current_bbox = detected_bbox
                        last_sig = None
                        last_raw_matrix = None
                    else:
                        frame_idx += 1
                        continue

                x, y, w, h = current_bbox
                board_crop = frame[y : y + h, x : x + w]
                if board_crop.size == 0:
                    current_bbox = fixed_bbox
                    frame_idx += 1
                    continue

                # 2. Fast frame-diff: pula inferência YOLO quando o tabuleiro está parado
                sig = _crop_signature(board_crop)

                if (
                    last_sig is not None
                    and last_raw_matrix is not None
                    and float(np.mean(np.abs(sig - last_sig))) < motion_threshold
                ):
                    raw_matrix = last_raw_matrix
                else:
                    raw_matrix, piece_count = detector.detect_matrix(board_crop, flipped=False)
                    yolo_calls += 1

                    if piece_count < 4 and fixed_bbox is None:
                        new_bbox = detector.detect_board_bbox(frame, board_conf=board_conf)
                        yolo_calls += 1
                        if new_bbox is None:
                            current_bbox = None
                            last_sig = None
                            last_raw_matrix = None
                            frame_idx += 1
                            continue
                        current_bbox = new_bbox
                        x, y, w, h = current_bbox
                        board_crop = frame[y : y + h, x : x + w]
                        sig = _crop_signature(board_crop)
                        raw_matrix, _ = detector.detect_matrix(board_crop, flipped=False)
                        yolo_calls += 1

                    last_sig = sig
                    last_raw_matrix = raw_matrix

                # 3. Atualiza o rastreador
                tracker.step(
                    raw_matrix, timestamp_sec, timestamp_formatter=format_timestamp
                )

                frame_idx += 1
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrompido pelo usuário (Ctrl+C). Salvando o PGN coletado até aqui...")
        finally:
            cap.release()

    # YOLO is no longer needed; release its GPU allocations before loading both
    # Qwen models, especially important on GPUs with limited VRAM.
    del detector
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    # 5. Extração automática de comentários (legenda ou Qwen3-ASR)
    tracker.games = group_nearby_game_variations(
        tracker.games, max_gap_sec=variation_gap
    )
    valid_games = [g for g in tracker.games if g.move_count > 0]
    transcript_segments: list[TranscriptSegment] = []
    if extract_comments and not interrupted:
        effective_end = end_sec
        try:
            transcript_segments = extract_transcript(
                video_path=video_path,
                subtitle_path=effective_subtitles,
                asr_model=(DEFAULT_WHISPER_MODEL if asr_backend == "whisper" and asr_model == DEFAULT_ASR_MODEL else asr_model),
                backend=asr_backend,
                language=language,
                device=asr_device,
                dtype=asr_dtype,
                start_sec=start_sec,
                end_sec=effective_end,
                video_title=event_title,
            )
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
            partial_path = output_pgn.with_suffix(".parcial.pgn")
            suffix = 2
            while partial_path.exists():
                partial_path = output_pgn.with_suffix(f".parcial-{suffix}.pgn")
                suffix += 1
            export_games_pgn(
                games=tracker.games,
                output_path=partial_path,
                event_name=event_title,
            )
            print(f"Falha na transcrição. Lances salvos em: {partial_path}")
            raise

    if transcript_segments:
        transcript_path = output_pgn.with_suffix(".transcricao.srt")
        if effective_subtitles is not None and transcript_path.resolve() == effective_subtitles.resolve():
            transcript_path = output_pgn.with_suffix(".transcricao-extraida.srt")
        save_transcript_srt(transcript_segments, transcript_path)

    saved_path = export_games_pgn(
        games=tracker.games,
        output_path=output_pgn,
        event_name=event_title,
        transcript_segments=transcript_segments,
        comment_offset_sec=comment_offset,
        max_tail_sec=max_comment_tail,
    )

    total_moves = sum(g.move_count for g in valid_games)
    possible_reviews = sum(g.review_of is not None for g in valid_games)
    status = "Parcial salvo" if interrupted else "Concluído"
    print(
        f"{status}! PGN salvo em: {saved_path} "
        f"({len(valid_games) - possible_reviews} partida(s) ou análise(s), "
        f"{possible_reviews} possível(is) revisão(ões), {total_moves} lance(s), "
        f"{len(transcript_segments)} trechos de comentário, "
        f"{yolo_calls} inferências YOLO em {sampled_frames} frames amostrados)."
    )
    if transcript_segments:
        print(f"Transcrição salva em: {transcript_path}")
    return saved_path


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
        prog="video2pgn",
        description="CLI automática com YOLO + Qwen3-ASR para extrair PGN com comentários de vídeos de xadrez 2D.",
    )
    parser.add_argument(
        "source",
        type=str,
        help="Caminho de vídeo local (.mp4, .mkv, ...) OU link do YouTube.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Caminho completo do arquivo PGN (sobrepõe --output-dir).",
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
        help="Opcional: arquivo de legenda .vtt/.srt para extrair comentários sem rodar Qwen3-ASR.",
    )
    parser.add_argument(
        "--asr-backend",
        choices=("qwen", "whisper"),
        default="qwen",
        help="Motor de transcrição: qwen (padrão) ou whisper.",
    )
    parser.add_argument(
        "--asr-model",
        "--whisper-model",
        dest="asr_model",
        type=str,
        default=DEFAULT_ASR_MODEL,
        help=f"Modelo ASR (padrão: {DEFAULT_ASR_MODEL} para qwen; {DEFAULT_WHISPER_MODEL} para whisper).",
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
    )


if __name__ == "__main__":
    main()
