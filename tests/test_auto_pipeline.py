from pathlib import Path
import sys
import types
import pytest
import chess
import numpy as np

from chessframe.detector import (
    PieceDetector,
    detections_to_matrix,
    extract_board_bbox,
    flip_matrix,
    normalize_piece_label,
)
from chessframe.cli import build_parser, resolve_output_path
from chessframe.move_tracker import (
    MoveTracker,
    board_to_matrix,
    group_nearby_game_variations,
)
from chessframe.pgn_exporter import (
    append_pgn_comment,
    export_games_pgn,
    format_timestamp,
    has_pgn_comment,
    sanitize_pgn_text,
)
from chessframe.transcriber import (
    TranscriptSegment,
    parse_subtitle_file,
    transcribe_video_audio,
)


def test_cli_defaults_to_automatic_language_and_gpu() -> None:
    args = build_parser().parse_args(["video.mp4"])

    assert args.mode == "auto"
    assert args.language is None
    assert args.asr_backend == "whisper"
    assert args.asr_model == "large-v3-turbo"
    assert args.asr_device == "cuda"
    assert args.asr_dtype == "float16"
    assert args.end is None
    assert args.output is None
    assert args.output_dir == Path("pgn")
    assert args.motion_threshold == 0.5
    assert args.max_plies == 3
    assert args.variation_gap == 30.0


def test_cli_accepts_output_directory() -> None:
    args = build_parser().parse_args(["D:/videos/game.mp4", "--output-dir", "D:/pgn"])

    assert args.source == "D:/videos/game.mp4"
    assert args.output_dir == Path("D:/pgn")


def test_output_path_defaults_to_directory_and_respects_explicit_file() -> None:
    assert resolve_output_path("game") == Path("pgn/game.pgn")
    assert resolve_output_path("game", output_dir=Path("custom")) == Path(
        "custom/game.pgn"
    )
    assert resolve_output_path(
        "game", output_pgn=Path("chosen/game.pgn"), output_dir=Path("custom")
    ) == Path("chosen/game.pgn")


def test_cli_rejects_cpu_asr_device() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["video.mp4", "--asr-device", "cpu"])


def test_transcriber_rejects_cpu_device_before_decoding() -> None:
    with pytest.raises(ValueError, match="exclusivamente device='cuda'"):
        transcribe_video_audio(Path("unused.mp4"), device="cpu")


def test_qwen_transcriber_uses_forced_alignment_and_absolute_timestamps(monkeypatch) -> None:
    import chessframe.transcriber as transcriber

    captured: dict[str, object] = {}

    class FakeQwen3ASRModel:
        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs):
            captured["model_name"] = model_name
            captured["model_kwargs"] = kwargs
            return cls()

        def transcribe(self, **kwargs):
            captured["transcribe_kwargs"] = kwargs
            aligned_word = types.SimpleNamespace(
                start_time=0.25,
                end_time=0.8,
                text="Tenho",
            )
            timestamps = types.SimpleNamespace(items=[aligned_word])
            result = types.SimpleNamespace(
                language="Portuguese",
                text="Tenho",
                time_stamps=timestamps,
            )
            return [result]

    def fake_decode_audio(**kwargs) -> np.ndarray:
        assert kwargs["sample_rate"] == 16000
        return np.zeros(16000, dtype=np.float32)

    fake_qwen_asr = types.ModuleType("qwen_asr")
    fake_qwen_asr.__path__ = []
    fake_qwen_asr.Qwen3ASRModel = FakeQwen3ASRModel
    fake_qwen_inference = types.ModuleType("qwen_asr.inference")
    fake_qwen_inference.__path__ = []
    fake_qwen_utils = types.ModuleType("qwen_asr.inference.utils")
    fake_qwen_utils.MAX_FORCE_ALIGN_INPUT_SECONDS = 180
    fake_qwen_utils.SAMPLE_RATE = 16000
    fake_qwen_utils.split_audio_into_chunks = lambda waveform, sr, max_chunk_sec: [
        (waveform, 0.0)
    ]
    monkeypatch.setitem(sys.modules, "qwen_asr", fake_qwen_asr)
    monkeypatch.setitem(sys.modules, "qwen_asr.inference", fake_qwen_inference)
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", fake_qwen_utils)
    monkeypatch.setattr(transcriber, "_register_windows_cuda_dll_directories", lambda: None)
    monkeypatch.setattr(transcriber, "decode_audio_16k", fake_decode_audio)

    segments = transcribe_video_audio(
        Path("video-id.mp4"),
        start_sec=10.0,
        video_title="Campeonato Aberto",
    )

    import torch

    model_kwargs = captured["model_kwargs"]
    assert isinstance(model_kwargs, dict)
    assert captured["model_name"] == "Qwen/Qwen3-ASR-0.6B"
    assert model_kwargs["dtype"] is torch.float16
    assert model_kwargs["device_map"] == "cuda:0"
    assert model_kwargs["max_inference_batch_size"] == 1
    assert model_kwargs["max_new_tokens"] == 2048
    assert model_kwargs["forced_aligner"] == "Qwen/Qwen3-ForcedAligner-0.6B"
    assert model_kwargs["forced_aligner_kwargs"] == {
        "dtype": torch.float16,
        "device_map": "cuda:0",
    }

    transcribe_kwargs = captured["transcribe_kwargs"]
    assert isinstance(transcribe_kwargs, dict)
    assert transcribe_kwargs["language"] is None
    assert transcribe_kwargs["return_time_stamps"] is True
    assert transcribe_kwargs["context"] == transcriber.DEFAULT_SPEECH_CONTEXT
    assert segments == [TranscriptSegment(10.25, 10.8, "Tenho")]


def _matrix_after(sans: list[str], flipped: bool = False) -> list[list[str]]:
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    mat = board_to_matrix(board)
    return flip_matrix(mat) if flipped else mat


def test_auto_orientation_white_and_black_multi_game_with_comments(tmp_path: Path) -> None:
    tracker = MoveTracker(debounce_frames=1, max_mismatches=1, orientation="auto")

    tracker.step(_matrix_after([], flipped=False), 5.0, format_timestamp)
    tracker.step(_matrix_after(["e4"], flipped=False), 10.0, format_timestamp)
    tracker.step(_matrix_after(["e4", "e5"], flipped=False), 18.0, format_timestamp)

    # Partida 2 bem depois (minuto 03:00 = 180s)
    tracker.step(_matrix_after([], flipped=True), 180.0, format_timestamp)
    tracker.step(_matrix_after(["d4", "Nf6"], flipped=True), 190.0, format_timestamp)

    segments = [
        TranscriptSegment(5.0, 8.0, "Começando a primeira partida de brancas."),
        TranscriptSegment(9.0, 14.0, "Jogamos e4 para controlar o centro {ideia chave}."),
        TranscriptSegment(18.0, 23.0, "Ele respondeu e5 simetricamente."),
        # Conversa de lobby muito depois do fim da partida 1 (deve ser ignorada pela cauda)
        TranscriptSegment(120.0, 125.0, "Esperando o próximo oponente no lobby."),
        TranscriptSegment(190.0, 196.0, "Na segunda partida temos d4 e Cf6."),
    ]

    out = export_games_pgn(
        tracker.games,
        tmp_path / "sleeprun.pgn",
        event_name="Sleeprun",
        transcript_segments=segments,
        comment_offset_sec=1.5,
        max_tail_sec=30.0,
    )
    content = out.read_text(encoding="utf-8")
    assert '[Round "1"]' in content
    assert '[Round "2"]' in content
    assert "Começando a primeira partida de brancas." in content
    assert "Jogamos e4 para controlar o centro (ideia chave)." in content
    assert "Ele respondeu e5 simetricamente." in content
    assert "Esperando o próximo oponente no lobby." not in content
    assert "Na segunda partida temos d4 e Cf6." in content


def test_parse_vtt_deduplicates_rolling_youtube_captions(tmp_path: Path) -> None:
    vtt_file = tmp_path / "aula.pt.vtt"
    vtt_file.write_text(
        """WEBVTT

00:00:05.000 --> 00:00:08.000
<c>Aqui jogamos</c> e4

00:00:08.000 --> 00:00:11.000
Aqui jogamos e4 para dominar o centro

00:00:11.000 --> 00:00:14.500
dominar o centro e desenvolver o bispo
""",
        encoding="utf-8",
    )

    segs = parse_subtitle_file(vtt_file)
    assert len(segs) == 3
    assert segs[0].text == "Aqui jogamos e4"
    assert segs[1].text == "para dominar o centro"
    assert segs[2].text == "e desenvolver o bispo"


def test_two_ply_recovery_with_noise() -> None:
    tracker = MoveTracker(debounce_frames=1, max_mismatches=2, max_plies=2)
    tracker.step(_matrix_after([]), 1.0, format_timestamp)

    noisy = _matrix_after(["e4", "c5"])
    noisy[7][0] = "."

    evs = tracker.step(noisy, 6.0, format_timestamp)
    assert [e.san for e in evs] == ["e4", "c5"]


def test_three_ply_recovery() -> None:
    sans = [
        "e4", "e5", "Nc3", "Nf6", "f4", "d6", "fxe5", "d5",
        "Qf3", "Nxe4", "d3", "f5",
    ]
    tracker = MoveTracker(debounce_frames=1, max_mismatches=2, max_plies=3)
    tracker.step(_matrix_after([]), 1.0, format_timestamp)
    for index in range(len(sans)):
        tracker.step(_matrix_after(sans[: index + 1]), index + 2.0, format_timestamp)

    events = tracker.step(
        _matrix_after(sans + ["g3", "Nxc3", "bxc3"]), 20.0, format_timestamp
    )

    assert [event.san for event in events] == ["g3", "Nxc3", "bxc3"]


def test_variation_backtrack_creates_pgn_variation(tmp_path: Path) -> None:
    tracker = MoveTracker(debounce_frames=1, max_mismatches=1, allow_variations=True)
    tracker.step(_matrix_after([]), 1.0, format_timestamp)
    tracker.step(_matrix_after(["e4"]), 5.0, format_timestamp)
    tracker.step(_matrix_after(["e4", "c5"]), 10.0, format_timestamp)

    back = tracker.step(_matrix_after(["e4"]), 18.0, format_timestamp)
    assert len(back) == 1 and back[0].kind == "variation_backtrack"

    alt = tracker.step(_matrix_after(["e4", "e5"]), 22.0, format_timestamp)
    assert [e.san for e in alt] == ["e5"]

    out = export_games_pgn(tracker.games, tmp_path / "lesson.pgn", event_name="Lesson")
    content = out.read_text(encoding="utf-8")
    assert "c5" in content and "( 1... e5" in content


def test_group_nearby_games_does_not_merge_short_matching_openings() -> None:
    def tracked_game(sans: list[str], start: float) -> MoveTracker:
        tracker = MoveTracker(debounce_frames=1, max_mismatches=1)
        tracker.step(_matrix_after([]), start, format_timestamp)
        for index in range(len(sans)):
            tracker.step(_matrix_after(sans[: index + 1]), start + index + 1, format_timestamp)
        return tracker

    original = tracked_game(["e4", "e5", "Nf3"], 0).games[0]
    alternative = tracked_game(["e4", "e5", "Nc3"], 10).games[0]
    replay = tracked_game(["e4", "e5", "Nf3"], 20).games[0]

    distant_game = tracked_game(["e4", "e5", "d4"], 100).games[0]
    grouped = group_nearby_game_variations(
        [original, alternative, replay, distant_game]
    )

    assert grouped == [original, alternative, replay, distant_game]
    after_e5 = original.pgn_game.variation(chess.Move.from_uci("e2e4")).variation(
        chess.Move.from_uci("e7e5")
    )
    assert {move.uci() for move in after_e5.variations} == {"g1f3"}
    assert original.move_count == 3
    assert len(original.move_timeline) == 3


def test_review_and_uncertain_speech_survive_timeline_cache(tmp_path: Path) -> None:
    from chessframe.tracking import deserialize_games, serialize_games

    sans = ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6"]
    original = MoveTracker()
    replay = MoveTracker()
    for tracker, start, spacing, flipped in (
        (original, 0, 9, False), (replay, 180, 1, True)
    ):
        for ply in range(len(sans) + 1):
            tracker.step(_matrix_after(sans[:ply], flipped), start + spacing * ply, format_timestamp)
    original.games[0].uncertain_intervals.append((85, 175))

    games = group_nearby_game_variations(original.games + replay.games)
    cached = deserialize_games(serialize_games(games))
    assert cached[1].review_of == 1
    assert cached[1].review_start == 181

    pgn = export_games_pgn(
        cached, tmp_path / "review.pgn", comment_offset_sec=0,
        transcript_segments=[
            TranscriptSegment(9, 9.4, "Comentário durante o lance"),
            TranscriptSegment(105, 105.4, "Explicação com tabuleiro indeterminado"),
            TranscriptSegment(181, 181.4, "Comentário durante a revisão"),
        ],
    )
    with pgn.open(encoding="utf-8") as file:
        original_pgn = chess.pgn.read_game(file)
        review_pgn = chess.pgn.read_game(file)
    assert original_pgn is not None and review_pgn is not None
    assert review_pgn.headers["Video2PGNReviewOf"] == "1"
    assert "Posição indeterminada | Explicação" in str(original_pgn)
    assert "Revisão | Comentário durante a revisão" in str(original_pgn.next())
    assert "Comentário durante a revisão" not in str(review_pgn)


def test_srt_keeps_repeated_words_from_word_timed_transcript(tmp_path: Path) -> None:
    from chessframe.transcriber import save_transcript_srt

    words = [TranscriptSegment(5, 5.5, "sim"), TranscriptSegment(5.5, 6, "sim")]
    assert parse_subtitle_file(save_transcript_srt(words, tmp_path / "aula.srt")) == words


def test_tracking_does_not_turn_an_animation_into_a_legal_half_move() -> None:
    from chessframe.observations import Observation
    from chessframe.tracking import track_observations

    tracker = MoveTracker(reject_ambiguous=True)
    observations = [
        Observation(time, "".join(map("".join, _matrix_after(sans))), [], [])
        for time, sans in [(0, []), (0.5, []), (1, ["e3"]), (1.13, ["e4"]),
                           (1.4, ["e4"]), (2, ["e4", "e5"]), (2.5, ["e4", "e5"])]
    ]
    track_observations(observations, tracker)
    assert [node.san() for node in tracker.games[0].pgn_game.mainline()] == ["e4", "e5"]


def test_review_can_recover_mate_only_if_it_was_also_seen_live() -> None:
    from chessframe.observations import Observation
    from chessframe.review_recovery import recover_mates_seen_in_live_play

    sans = ["f3", "e5", "g4", "Qh4#"]
    original = MoveTracker()
    review = MoveTracker()
    for tracker, count, start in [(original, 2, 0), (review, 4, 60)]:
        for ply in range(count + 1):
            tracker.step(_matrix_after(sans[:ply]), start + ply, format_timestamp)
    original.games[0].activity = "game"
    review.games[0].review_of = 1
    records = original.games + review.games
    mate_layout = "".join(map("".join, _matrix_after(sans)))
    review_only = [Observation(t, mate_layout, [], []) for t in [64, 65]]
    recover_mates_seen_in_live_play(records, review_only, max_plies=2)
    assert original.games[0].move_count == 2

    live = [Observation(t, mate_layout, [], []) for t in [10, 11]]
    recover_mates_seen_in_live_play(records, live + review_only, max_plies=2)
    assert original.games[0].move_count == 4
    assert original.games[0].pgn_game.end().board().is_checkmate()
    assert original.games[0].move_timeline[-1][1] == 10


def test_extract_board_bbox_ignores_tiny_false_boards() -> None:
    boxes = np.array(
        [
            [227, 214, 408, 391],
            [145, 70, 1085, 1010],
        ],
        dtype=np.float32,
    )
    class_ids = np.array([0, 0])
    confs = np.array([0.92, 0.88], dtype=np.float32)
    names = {0: "board"}

    bbox = extract_board_bbox(boxes, class_ids, names, frame_w=1920, frame_h=1080, confidences=confs)
    assert bbox == (145, 70, 940, 940)

    only_tiny = extract_board_bbox(
        boxes[:1], class_ids[:1], names, frame_w=1920, frame_h=1080, confidences=confs[:1]
    )
    assert only_tiny is None


def test_chess_v2_comments_compatibility_and_sanitization() -> None:
    class FakeChessV2Node:
        def __init__(self) -> None:
            self.comments: list[str] = []

    class FakeChessV1Node:
        def __init__(self) -> None:
            self.comment: str = ""

    assert sanitize_pgn_text("Oi {teste}; ok\nlinha") == "Oi (teste), ok linha"

    v2 = FakeChessV2Node()
    assert not has_pgn_comment(v2)
    append_pgn_comment(v2, "[00:10]")
    append_pgn_comment(v2, "Bom lance {forte}")
    assert has_pgn_comment(v2)
    assert v2.comments == ["[00:10] Bom lance (forte)"]

    v1 = FakeChessV1Node()
    assert not has_pgn_comment(v1)
    append_pgn_comment(v1, "[00:10]")
    append_pgn_comment(v1, "Bom lance {forte}")
    assert has_pgn_comment(v1)
    assert v1.comment == "[00:10] Bom lance (forte)"


def test_detections_to_matrix_and_labels() -> None:
    assert normalize_piece_label("white_king") == "K"
    assert normalize_piece_label("black_pawn") == "p"
    assert normalize_piece_label("board") is None

    boxes = np.array([[10, 10, 90, 90]], dtype=np.float32)
    class_ids = np.array([0])
    names = {0: "black_rook"}
    mat, count = detections_to_matrix(boxes, class_ids, names, 800, 800)
    assert mat[0][0] == "r" and count == 1


def test_piece_detector_requires_cuda(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "weights.pt"
    model_path.touch()

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(RuntimeError, match="GPU CUDA é obrigatória"):
        PieceDetector(model_path)


def test_pyav_decoder_does_not_pass_metadata_errors() -> None:
    import sys
    import types
    from chessframe.transcriber import _decode_audio_with_pyav

    called_kwargs = {}

    class FakeFrame:
        def __init__(self, arr, pts):
            self._arr = arr
            self.pts = pts
            self.time_base = 1.0

        def to_ndarray(self):
            return self._arr

    class FakeResampler:
        def __init__(self, format, layout, rate):
            assert format == "s16" and layout == "mono" and rate == 16000

        def resample(self, frame):
            if frame is None:
                return []
            return [frame]

    class FakeStream:
        type = "audio"

    class FakeContainer:
        def __init__(self):
            self.streams = [FakeStream()]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def decode(self, stream):
            yield FakeFrame(np.full((1, 16000), 16384, dtype=np.int16), pts=0)
            yield FakeFrame(np.full((1, 16000), -16384, dtype=np.int16), pts=1)
            yield FakeFrame(np.full((1, 16000), 8192, dtype=np.int16), pts=2)

    def fake_open(path, mode="r"):
        called_kwargs["mode"] = mode
        return FakeContainer()

    fake_av = types.ModuleType("av")
    fake_av.open = fake_open
    fake_av.AudioResampler = FakeResampler

    old_av = sys.modules.get("av")
    sys.modules["av"] = fake_av
    try:
        wf = _decode_audio_with_pyav(Path("dummy.mp4"), sample_rate=16000, start_sec=1.0, end_sec=2.0)
        assert called_kwargs["mode"] == "r"
        assert wf.dtype == np.float32
        assert len(wf) == 16000
        assert np.allclose(wf, -0.5, atol=1e-4)
    finally:
        if old_av is None:
            sys.modules.pop("av", None)
        else:
            sys.modules["av"] = old_av


def test_register_windows_cuda_dll_directories(tmp_path: Path, monkeypatch) -> None:
    import chessframe.transcriber as transcriber

    site_packages = tmp_path / "site-packages"
    cublas_bin = site_packages / "nvidia" / "cublas" / "bin"
    cudnn_bin = site_packages / "nvidia" / "cudnn" / "bin"
    cublas_bin.mkdir(parents=True)
    cudnn_bin.mkdir(parents=True)

    registered: list[str] = []
    monkeypatch.setattr(transcriber.sys, "platform", "win32")
    monkeypatch.setattr(transcriber.sys, "path", [str(site_packages)])
    monkeypatch.setattr(transcriber.os, "add_dll_directory", lambda path: registered.append(path))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "Program Files"))
    transcriber._CUDA_DLL_DIRECTORY_HANDLES.clear()

    transcriber._register_windows_cuda_dll_directories()

    assert set(registered) == {str(cublas_bin), str(cudnn_bin)}


def test_test_tag_formats_filenames_and_headers(tmp_path: Path) -> None:
    import json
    from chessframe.cli import apply_filename_tag, build_test_tag_metadata
    from chessframe.puzzles import Puzzle, export_puzzles

    args = build_parser().parse_args(["video.mp4"])
    assert args.test_tag is True
    assert build_parser().parse_args(["video.mp4", "--test-tag"]).test_tag is True
    assert build_parser().parse_args(["video.mp4", "--tag-teste"]).test_tag is True
    assert build_parser().parse_args(["video.mp4", "--no-test-tag"]).test_tag is False

    tag, headers, metadata = build_test_tag_metadata(
        Path("models/chess_pieces_yolo.pt"),
        extract_comments=True,
        subtitles_path=None,
        asr_backend="whisper",
        asr_model="large-v3-turbo",
    )
    assert tag == "whisper-large-v3-turbo"
    assert headers["ChessFrameTestTag"] == "whisper-large-v3-turbo"
    assert headers["ChessFrameVisionModel"] == "chess_pieces_yolo.pt"
    assert headers["ChessFrameASRModel"] == "whisper/large-v3-turbo"

    tagged_pgn = apply_filename_tag(tmp_path / "aula.pgn", tag)
    assert tagged_pgn.name == "aula-whisper-large-v3-turbo.pgn"
    assert tagged_pgn.with_suffix(".transcricao.srt").name == "aula-whisper-large-v3-turbo.transcricao.srt"

    tracker = MoveTracker()
    for ply in range(3):
        tracker.step(_matrix_after(["e4", "e5"][:ply]), float(ply), format_timestamp)
    export_games_pgn(tracker.games, tagged_pgn, extra_headers=headers)
    with tagged_pgn.open(encoding="utf-8") as file:
        exported = chess.pgn.read_game(file)
    assert exported is not None
    assert exported.headers["ChessFrameTestTag"] == "whisper-large-v3-turbo"
    assert exported.headers["ChessFrameVisionModel"] == "chess_pieces_yolo.pt"
    assert exported.headers["ChessFrameASRModel"] == "whisper/large-v3-turbo"

    puzzle = Puzzle(
        timestamp=10.0,
        end=15.0,
        status="detected",
        possibilities=[],
        fen="6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
        solution=[("e1e8", 12.0)],
    )
    manifest_path = export_puzzles(
        [puzzle], tagged_pgn, "aula", extra_headers=headers, metadata=metadata
    )
    assert manifest_path.name == "aula-whisper-large-v3-turbo.puzzles.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["test_tag"] == "whisper-large-v3-turbo"
    assert manifest_data["models"] == {
        "vision": "chess_pieces_yolo.pt",
        "asr": "whisper/large-v3-turbo",
    }
    with tagged_pgn.with_suffix(".puzzles.pgn").open(encoding="utf-8") as file:
        puzzle_game = chess.pgn.read_game(file)
    assert puzzle_game is not None
    assert puzzle_game.headers["ChessFrameASRModel"] == "whisper/large-v3-turbo"

    qwen_tag, qwen_headers, _ = build_test_tag_metadata(
        Path("models/chess_pieces_yolo.pt"),
        extract_comments=True,
        subtitles_path=None,
        asr_backend="qwen",
        asr_model="Qwen/Qwen3-ASR-0.6B",
    )
    assert qwen_tag == "qwen-Qwen3-ASR-0.6B"
    assert qwen_headers["ChessFrameASRModel"] == "qwen/Qwen/Qwen3-ASR-0.6B"
