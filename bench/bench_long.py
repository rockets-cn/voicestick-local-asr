#!/usr/bin/env python3
"""bench 3：长音频吞吐 + 分块拼接 + 时间戳覆盖。

这是最容易踩坑的一项：超过 35 秒的音频会被自动切块，
`generate` 返回的 sequences 形状是 (块数, token数)，
`processor.decode()` 返回的是「每块一条转录」的列表。
只取 [0] 会丢掉后面所有内容 —— 本脚本演示正确做法（全部拼接）。

    python make_samples.py --long     # 先生成 10 分钟音频
    python bench/bench_long.py
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import librosa
import numpy as np
import psutil
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL = ROOT / "models" / "cohere-transcribe-2.0-nano"
AUDIO = ROOT / "samples" / "zh_long.mp3"
OUT = ROOT / "out"

if not AUDIO.exists():
    print(f"缺少 {AUDIO}\n先运行: python make_samples.py --long")
    sys.exit(1)

print(f"加载模型 {MODEL}", flush=True)
processor = AutoProcessor.from_pretrained(str(MODEL))
model = AutoModelForSpeechSeq2Seq.from_pretrained(str(MODEL), dtype=torch.float32).eval()

audio, sr = librosa.load(str(AUDIO), sr=16000, mono=True)
audio = audio.astype(np.float32)
dur = len(audio) / sr
print(f"音频 {dur:.1f}s", flush=True)

t0 = time.time()
inputs = processor.apply_transcription_request(
    audio, language="zh", transcript_mode="clean"
).to(model.device, dtype=model.dtype)
print(f"预处理 {time.time() - t0:.1f}s | input_features {tuple(inputs['input_features'].shape)}", flush=True)

t1 = time.time()
with torch.inference_mode():
    out = model.generate(**inputs, return_alignment_logits=True, max_new_tokens=2048)
gen = time.time() - t1

texts = processor.decode(out.sequences, skip_special_tokens=True)
if isinstance(texts, str):
    texts = [texts]
print(f"生成 {gen:.1f}s | RTFx x{dur / gen:.1f} | sequences {tuple(out.sequences.shape)} | 解出 {len(texts)} 条转录")
print(f"内存 {psutil.Process().memory_info().rss / 1024 ** 3:.2f} GB")

full = "".join(t.strip() for t in texts)
print(f"\n拼接后总字数 {len(full)}")

t2 = time.time()
res = processor.align_word_timestamps(
    texts, out.alignment_logits, inputs["attention_mask"],
    language="zh", audio_chunk_index=inputs["audio_chunk_index"],
)
al = time.time() - t2
r = res if isinstance(res, dict) else res[0]
chunks = r["chunks"] if isinstance(r, dict) else sum((x["chunks"] for x in res), [])
print(
    f"对齐 {al:.1f}s | chunks={len(chunks)} | "
    f"覆盖 {chunks[0]['timestamp'][0]:.2f}s -> {chunks[-1]['timestamp'][1]:.2f}s"
)

OUT.mkdir(exist_ok=True)
(OUT / "zh_long_full.txt").write_text(full, encoding="utf-8")
json.dump(chunks, open(OUT / "zh_long_chunks.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("\n--- 开头 120 字 ---\n" + full[:120])
print("\n--- 结尾 120 字 ---\n" + full[-120:])
print("\n--- 时间戳抽样（每 20 条取 1）---")
for c in chunks[::20][:12]:
    print(f"  {c['timestamp'][0]:7.2f} -> {c['timestamp'][1]:7.2f}  {c['text']}")
print(f"\n产物: {OUT / 'zh_long_full.txt'}")
print(f"      {OUT / 'zh_long_chunks.json'}")
