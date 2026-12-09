#!/usr/bin/env python3
"""从魔搭 ModelScope 下载模型权重到 models/cohere-transcribe-2.0-nano。

国内直连 HuggingFace 基本下不动（实测 hf-mirror 镜像 55 分钟只有 12MB），
魔搭 912MB 用 4 分 43 秒就完了，所以默认走魔搭。

    python download_model.py
    python download_model.py --repo CohereLabs/cohere-transcribe-2.0-nano
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = "CohereLabs/cohere-transcribe-2.0-nano"
DEFAULT_DEST = ROOT / "models" / "cohere-transcribe-2.0-nano"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--source", default="modelscope", choices=["modelscope", "hf"])
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if args.source == "modelscope":
        try:
            from modelscope import snapshot_download
        except ImportError:
            print("缺少 modelscope，先运行: pip install modelscope")
            return 1
        print(f"[魔搭] 下载 {args.repo} -> {dest}")
        path = snapshot_download(args.repo, local_dir=str(dest))
    else:
        from huggingface_hub import snapshot_download

        print(f"[HF] 下载 {args.repo} -> {dest}")
        path = snapshot_download(args.repo, local_dir=str(dest))

    print(f"完成: {path}")
    total = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"占用: {total / 1024 ** 2:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
