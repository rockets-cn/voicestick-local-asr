#!/usr/bin/env python3
"""bench 1：三语种 × 两模式（verbatim / clean）对比，看 clean 到底删了什么。

    python bench/bench_modes.py
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL = ROOT / "models" / "cohere-transcribe-2.0-nano"
SAMPLES = ROOT / "samples"

TESTS = [
    ("英文 / 自动识别语种", "bcn_weather.mp3", None),
    ("西语 / 指定 es", "fleur_es_sample.wav", "es"),
    ("中文 / 指定 zh（含填充词）", "zh_fillers.mp3", "zh"),
    ("中文 / 指定 zh（含重复词）", "zh_repeat.mp3", "zh"),
]

print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), flush=True)

t0 = time.time()
processor = AutoProcessor.from_pretrained(str(MODEL))
model = AutoModelForSpeechSeq2Seq.from_pretrained(str(MODEL), dtype=torch.float32)
model.eval()
n_param = sum(p.numel() for p in model.parameters()) / 1e6
print(f"[加载] {time.time() - t0:.1f}s | 参数量 {n_param:.0f}M", flush=True)


def run(audio, language, mode):
    inputs = processor.apply_transcription_request(
        audio, language=language, transcript_mode=mode
    ).to(model.device, dtype=model.dtype)
    t = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs)
    seqs = out.sequences if hasattr(out, "sequences") else out
    texts = processor.decode(seqs, skip_special_tokens=True)
    if isinstance(texts, str):
        texts = [texts]
    return "".join(t.strip() for t in texts), time.time() - t


for name, fname, lang in TESTS:
    path = SAMPLES / fname
    if not path.exists():
        print(f"\n!! 缺少 {path}，先运行: python make_samples.py")
        continue
    print(f"\n{'=' * 60}\n### {name}  ({fname})\n{'=' * 60}", flush=True)
    for mode in ("verbatim", "clean"):
        text, dt = run(str(path), lang, mode)
        print(f"[{mode:8s}] {dt:5.1f}s -> {text}", flush=True)
