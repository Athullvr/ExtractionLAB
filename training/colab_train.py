"""Supporting script for Google Colab Free QLoRA pilot training and evaluation."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml


def detect_gpu_info() -> dict[str, Any]:
    """Detect allocated GPU, VRAM, CUDA, and PyTorch details."""
    if not torch.cuda.is_available():
        return {"cuda_available": False, "gpu_name": None, "vram_gb": 0.0}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "gpu_name": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    }


def load_baseline_record_ids(path: str | Path = "reports/phase3_5_baseline_100.json") -> list[str]:
    """Load the exact 100 validation record_ids for before/after comparison."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = data.get("record_ids", [])
    if not ids:
        raise ValueError(f"No record_ids found in {path}")
    return ids


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return path to latest checkpoint-* directory if present, else None."""
    out = Path(output_dir)
    if not out.exists():
        return None
    ckpts = [
        p for p in out.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")
    ]
    if not ckpts:
        return None
    ckpts.sort(key=lambda p: int(p.name.split("-")[-1]))
    return str(ckpts[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/qlora_colab.yaml")
    parser.add_argument("--info-only", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gpu = detect_gpu_info()
    latest_ckpt = find_latest_checkpoint(cfg["training"]["output_dir"])
    print(json.dumps({"gpu": gpu, "latest_checkpoint": latest_ckpt}, indent=2))
    if args.info_only:
        return


if __name__ == "__main__":
    main()
