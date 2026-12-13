from __future__ import annotations

from pathlib import Path
import urllib.request

DEFAULT_MODEL_URL = (
    "https://huggingface.co/NAKSTStudio/yolov8m-chess-piece-detection/resolve/main/best.pt"
)
DEFAULT_MODEL_PATH = Path("models/chess_pieces.pt")


def ensure_model_weights(
    model_path: Path = DEFAULT_MODEL_PATH,
    model_url: str = DEFAULT_MODEL_URL,
    auto_download: bool = True,
) -> Path:
    """Garante que o arquivo .pt do YOLO exista localmente, baixando se necessário."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    if not auto_download:
        raise FileNotFoundError(
            f"Modelo YOLO não encontrado em {model_path} e --no-auto-download está ativo."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".pt.part")

    print(f"Modelo não encontrado em '{model_path}'. Baixando automaticamente...")
    print(f"Origem: {model_url}")

    last_pct = -1

    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        nonlocal last_pct
        if total_size <= 0:
            return
        downloaded = min(total_size, block_num * block_size)
        pct = int((downloaded * 100) / total_size)
        if pct != last_pct and (pct % 10 == 0 or pct == 100):
            mb_done = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"  Download dos pesos: {pct:3d}% ({mb_done:.1f}/{mb_total:.1f} MB)")
            last_pct = pct

    try:
        urllib.request.urlretrieve(model_url, tmp_path, reporthook=_reporthook)
        tmp_path.replace(model_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Falha ao baixar o modelo automaticamente ({exc}). "
            f"Baixe manualmente de {model_url} e salve em {model_path}."
        ) from exc

    print(f"Modelo salvo com sucesso em: {model_path}")
    return model_path
