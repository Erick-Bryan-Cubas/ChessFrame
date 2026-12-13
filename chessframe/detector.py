from __future__ import annotations

from pathlib import Path
from typing import Mapping
import numpy as np


CLASS_NAME_TO_FEN: dict[str, str] = {
    # Notação FEN direta
    "P": "P",
    "N": "N",
    "B": "B",
    "R": "R",
    "Q": "Q",
    "K": "K",
    "p": "p",
    "n": "n",
    "b": "b",
    "r": "r",
    "q": "q",
    "k": "k",
    # Padrão curto wP / bK
    "wp": "P",
    "wn": "N",
    "wb": "B",
    "wr": "R",
    "wq": "Q",
    "wk": "K",
    "bp": "p",
    "bn": "n",
    "bb": "b",
    "br": "r",
    "bq": "q",
    "bk": "k",
    # Padrão descritivo (NAKSTStudio / Roboflow)
    "white-pawn": "P",
    "white-knight": "N",
    "white-bishop": "B",
    "white-rook": "R",
    "white-queen": "Q",
    "white-king": "K",
    "black-pawn": "p",
    "black-knight": "n",
    "black-bishop": "b",
    "black-rook": "r",
    "black-queen": "q",
    "black-king": "k",
    "white_pawn": "P",
    "white_knight": "N",
    "white_bishop": "B",
    "white_rook": "R",
    "white_queen": "Q",
    "white_king": "K",
    "black_pawn": "p",
    "black_knight": "n",
    "black_bishop": "b",
    "black_rook": "r",
    "black_queen": "q",
    "black_king": "k",
    "white pawn": "P",
    "white knight": "N",
    "white bishop": "B",
    "white rook": "R",
    "white queen": "Q",
    "white king": "K",
    "black pawn": "p",
    "black knight": "n",
    "black bishop": "b",
    "black rook": "r",
    "black queen": "q",
    "black king": "k",
}

BOARD_CLASS_NAMES = {"board", "chessboard", "chess_board", "chess-board"}


def normalize_piece_label(raw_label: str) -> str | None:
    """Converte o rótulo do modelo YOLO para o símbolo FEN correspondente."""
    cleaned = raw_label.strip()
    if cleaned in CLASS_NAME_TO_FEN:
        return CLASS_NAME_TO_FEN[cleaned]
    return CLASS_NAME_TO_FEN.get(cleaned.lower())


def flip_matrix(matrix: list[list[str]]) -> list[list[str]]:
    """Rotaciona a matriz 8x8 em 180 graus (perspectiva das pretas <-> brancas)."""
    return [row[::-1] for row in matrix[::-1]]


def extract_board_bbox(
    boxes_xyxy: np.ndarray,
    class_ids: np.ndarray,
    names: Mapping[int, str],
    frame_w: int,
    frame_h: int,
    confidences: np.ndarray | None = None,
    min_size_ratio: float = 0.30,
    min_size_px: int = 160,
) -> tuple[int, int, int, int] | None:
    """
    Encontra automaticamente o bounding box (x, y, w, h) do tabuleiro principal no frame.
    Ignora detecções muito pequenas (mini-tabuleiros/popups) e prioriza o maior tabuleiro
    quadrado de alta confiança.
    """
    confs = (
        confidences
        if confidences is not None
        else np.ones(len(class_ids), dtype=np.float32)
    )

    min_dim = max(min_size_px, int(min(frame_w, frame_h) * min_size_ratio))

    model_has_board_class = any(
        str(v).strip().lower() in BOARD_CLASS_NAMES for v in names.values()
    )

    best_board: tuple[float, tuple[int, int, int, int]] | None = None
    piece_boxes: list[np.ndarray] = []

    for box, cls_id, score in zip(boxes_xyxy, class_ids, confs):
        label = str(names.get(int(cls_id), "")).strip().lower()
        x1, y1, x2, y2 = (float(v) for v in box)
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue

        if label in BOARD_CLASS_NAMES:
            aspect = w / h
            if w >= min_dim and h >= min_dim and 0.80 <= aspect <= 1.25:
                cx1 = max(0, int(round(x1)))
                cy1 = max(0, int(round(y1)))
                cx2 = min(frame_w, int(round(x2)))
                cy2 = min(frame_h, int(round(y2)))
                bw = cx2 - cx1
                bh = cy2 - cy1
                if bw >= min_dim and bh >= min_dim:
                    rank_score = float(score) * float(bw * bh)
                    if best_board is None or rank_score > best_board[0]:
                        best_board = (rank_score, (cx1, cy1, bw, bh))
        elif normalize_piece_label(label) is not None:
            piece_boxes.append(box)

    if best_board is not None:
        return best_board[1]

    if not model_has_board_class and len(piece_boxes) >= 12:
        arr = np.array(piece_boxes, dtype=np.float32)
        x1 = float(np.min(arr[:, 0]))
        y1 = float(np.min(arr[:, 1]))
        x2 = float(np.max(arr[:, 2]))
        y2 = float(np.max(arr[:, 3]))
        w = x2 - x1
        h = y2 - y1
        if w >= min_dim and h >= min_dim and 0.75 <= (w / h) <= 1.33:
            cx1 = max(0, int(round(x1)))
            cy1 = max(0, int(round(y1)))
            cx2 = min(frame_w, int(round(x2)))
            cy2 = min(frame_h, int(round(y2)))
            return (cx1, cy1, cx2 - cx1, cy2 - cy1)

    return None


def detections_to_matrix(
    boxes_xyxy: np.ndarray,
    class_ids: np.ndarray,
    names: Mapping[int, str],
    board_w: int,
    board_h: int,
    confidences: np.ndarray | None = None,
    flipped: bool = False,
    *,
    square_confidences: list[list[float]] | None = None,
) -> tuple[list[list[str]], int]:
    """
    Converte detecções (xyxy + class_id) dentro do recorte do tabuleiro
    em uma matriz 8x8 (rank 8 -> rank 1, file a -> h) e retorna (matriz, num_pecas).
    """
    if board_w <= 0 or board_h <= 0:
        raise ValueError("As dimensões do tabuleiro (board_w, board_h) devem ser > 0.")

    matrix = [["." for _ in range(8)] for _ in range(8)]
    best_conf = [[-1.0 for _ in range(8)] for _ in range(8)]

    sq_w = board_w / 8.0
    sq_h = board_h / 8.0

    confs = (
        confidences
        if confidences is not None
        else np.ones(len(class_ids), dtype=np.float32)
    )

    for box, cls_id, score in zip(boxes_xyxy, class_ids, confs):
        raw_label = str(names.get(int(cls_id), ""))
        fen_symbol = normalize_piece_label(raw_label)
        if not fen_symbol:
            continue

        x1, y1, x2, y2 = box
        cx = float((x1 + x2) * 0.5)
        cy = float(y1 + (y2 - y1) * 0.65)

        col = min(7, max(0, int(cx / sq_w)))
        row = min(7, max(0, int(cy / sq_h)))

        if flipped:
            row = 7 - row
            col = 7 - col

        score_val = float(score)
        if score_val > best_conf[row][col]:
            best_conf[row][col] = score_val
            matrix[row][col] = fen_symbol

    piece_count = sum(1 for r in matrix for cell in r if cell != ".")
    if square_confidences is not None:
        square_confidences[:] = best_conf
    return matrix, piece_count


class PieceDetector:
    """Wrapper sobre Ultralytics YOLO para detectar tabuleiro e peças 2D automaticamente."""

    def __init__(
        self, model_path: Path | str, conf: float = 0.35, verbose: bool = True
    ) -> None:
        import torch

        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Arquivo de modelo YOLO não encontrado: {model_file}")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "A GPU CUDA é obrigatória para o YOLO, mas não está disponível no PyTorch. "
                "Instale a versão CUDA do PyTorch antes de executar."
            )

        from ultralytics import YOLO

        self.model = YOLO(str(model_file))
        self.device = 0
        self.conf = conf
        if verbose:
            print(f"YOLO usando GPU CUDA: {torch.cuda.get_device_name(self.device)}")

    def detect_board_bbox(
        self, frame: np.ndarray, board_conf: float = 0.40
    ) -> tuple[int, int, int, int] | None:
        """Detecta automaticamente a localização (x, y, w, h) do tabuleiro no frame."""
        frame_h, frame_w = frame.shape[:2]
        results = self.model.predict(
            frame,
            conf=board_conf,
            imgsz=640,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None

        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else None
        return extract_board_bbox(
            boxes_xyxy=xyxy,
            class_ids=cls_ids,
            names=self.model.names,
            frame_w=frame_w,
            frame_h=frame_h,
            confidences=confs,
        )

    def detect_matrix(
        self, board_crop: np.ndarray, flipped: bool = False, *,
        square_confidences: list[list[float]] | None = None,
    ) -> tuple[list[list[str]], int]:
        """Executa inferência no recorte do tabuleiro e retorna (matriz 8x8, qtd_pecas)."""
        board_h, board_w = board_crop.shape[:2]
        results = self.model.predict(
            board_crop,
            conf=self.conf,
            imgsz=640,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            return [["." for _ in range(8)] for _ in range(8)], 0

        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else None

        return detections_to_matrix(
            boxes_xyxy=xyxy,
            class_ids=cls_ids,
            names=self.model.names,
            board_w=board_w,
            board_h=board_h,
            confidences=confs,
            flipped=flipped,
            square_confidences=square_confidences,
        )
