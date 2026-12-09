#!/usr/bin/env python3
"""用 edge-tts 生成测试音频到 samples/（需要联网，仅首次准备用）。

    python make_samples.py            # 4 段短音频
    python make_samples.py --long     # 额外生成 10 分钟长音频（验证分块拼接）

为什么用 TTS 而不是录音：干净无噪声，方便判断是模型识别问题还是音频质量问题。
填充词是故意加的，正好用来验证 clean 模式到底删不删。
"""

import argparse
import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "samples"

FILLERS_ZH = (
    "嗯，那个，我们今天呢，主要是测一下这个语音识别的模型，啊，"
    "就是那个 Cohere 的 Transcribe 2.0 Nano，它的参数呢大概只有四亿五千万，嗯，跑起来还挺快的。"
)
REPEAT_ZH = "我们我们接下来呢，就是说就是说要看一下这个模型的，呃，中文表现，嗯，就是那个效果怎么样。"

LONG_BASE = (
    "今天我们来讲一下这个语音识别模型在实际场景里面的表现。它是基于 conformer 架构的编码解码器，"
    "支持十四种语言，包括中文、英文、日文、韩文还有越南语。模型的参数量只有四亿五千万，"
    "所以跑在普通的电脑上面也是可以接受的。我们接下来会测试它的准确率、速度，还有时间戳的精度。"
    "如果在嘈杂的环境里面录音，比如说咖啡厅、地铁站或者户外的马路旁边，它的表现会打一点折扣，"
    "但是总体来说还是可以用的。另外这个模型还支持强制对齐，也就是说你可以给它一段现成的文稿，"
    "它能够帮你把每个字的时间点标出来，这对做字幕来说非常方便。"
)


async def say(text: str, voice: str, path: Path):
    import edge_tts

    await edge_tts.Communicate(text, voice).save(str(path))
    print(f"  -> {path.name}  {path.stat().st_size / 1024:.0f} KB")


async def main(long: bool):
    import edge_tts  # noqa: F401  提前暴露缺依赖

    OUT.mkdir(exist_ok=True)
    print("生成中文填充词样本（验证 clean 模式）")
    await say(FILLERS_ZH, "zh-CN-XiaoxiaoNeural", OUT / "zh_fillers.mp3")
    print("生成中文重复词样本（验证 clean 模式对重复词的处理）")
    await say(REPEAT_ZH, "zh-CN-YunxiNeural", OUT / "zh_repeat.mp3")

    print("下载英文/西语公开样本")
    import urllib.request

    base = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/"
    for name in ("bcn_weather.mp3", "fleur_es_sample.wav"):
        dest = OUT / name
        if dest.exists():
            print(f"  -> {name} 已存在，跳过")
            continue
        try:
            urllib.request.urlretrieve(base + name, dest)
            print(f"  -> {name}  {dest.stat().st_size / 1024:.0f} KB")
        except Exception as exc:  # noqa: BLE001
            print(f"  !! {name} 下载失败（{exc}），可手动放到 samples/")

    if long:
        print("生成长音频（约 10 分钟，TTS 需要一会儿）")
        await say(LONG_BASE * 12, "zh-CN-XiaoxiaoNeural", OUT / "zh_long.mp3")
    print("\nsamples 准备完成")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", action="store_true", help="额外生成长音频")
    asyncio.run(main(ap.parse_args().long))
