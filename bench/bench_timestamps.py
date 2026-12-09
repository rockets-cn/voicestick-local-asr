#!/usr/bin/env python3
"""bench 2：词级时间戳。

重点：正确 API 是 `return_alignment_logits=True` + `processor.align_word_timestamps`。
网上很多文档写的 `return_timestamps=True` 在 transformers 里会被静默忽略，拿不到时间戳。

    python bench/bench_timestamps.py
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

processor = AutoProcessor.from_pretrained(str(MODEL))
model = AutoModelForSpeechSeq2Seq.from_pretrained(str(MODEL), dtype=torch.float32).eval()


def ts_test(fname, lang, mode="clean", n=6):
    path = SAMPLES / fname
    if not path.exists():
        print(f"!! 缺少 {path}，先运行: python make_samples.py")
        return None
    print(f"\n{'=' * 66}\n时间戳 | {fname} | lang={lang} | mode={mode}\n{'=' * 66}", flush=True)
    t0 = time.time()
    inputs = processor.apply_transcription_request(str(path), language=lang, transcript_mode=mode)
    inputs = inputs.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, return_alignment_logits=True)
    txt = processor.decode(out.sequences, skip_special_tokens=True)[0]
    dt = time.time() - t0
    print(f"  转录: {txt}")
    res = processor.align_word_timestamps(
        [txt],
        out.alignment_logits,
        inputs["attention_mask"],
        language=lang,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    r = res if isinstance(res, dict) else res[0]
    chunks = r["chunks"]
    print(f"  chunks={len(chunks)}  unaligned={len(r.get('unaligned_words', []))}  耗时={dt:.1f}s")
    for c in chunks[:n]:
        print(f"    {c['timestamp'][0]:6.2f} -> {c['timestamp'][1]:6.2f}  {c['text']}")
    if len(chunks) > n:
        print(f"    ... 末条: {chunks[-1]['timestamp']}  {chunks[-1]['text']}")
    return chunks


ts_test("bcn_weather.mp3", "en", "clean")
ts_test("bcn_weather.mp3", "en", "verbatim")
ts_test("zh_fillers.mp3", "zh", "clean")

# 80ms 分辨率（vLLM 对外提供的那一档）
print(f"\n{'=' * 66}\n80ms 分辨率（CTC word_timestamp_logits）\n{'=' * 66}")
path = SAMPLES / "bcn_weather.mp3"
if path.exists():
    inputs = processor.apply_transcription_request(str(path), language="en").to(
        model.device, dtype=model.dtype
    )
    with torch.inference_mode():
        out = model.generate(**inputs, return_word_timestamp_logits=True)
    txt = processor.decode(out.sequences, skip_special_tokens=True)[0]
    print("  text:", txt)
    al = getattr(out.alignment_logits, "word_timestamp_logits", None)
    print("  word_timestamp_logits shape:", tuple(al.shape) if al is not None else None)
