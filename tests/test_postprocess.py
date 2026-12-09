#!/usr/bin/env python3
"""后处理单测：直接跑 `python tests/test_postprocess.py`，无第三方依赖。"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from postprocess import clean_cn, correct_hotwords, extract_hotwords, process  # noqa: E402

CASES = [
    # (说明, 输入, 期望, 不该出现的片段)
    (
        "句首与夹在标点间的填充词",
        "嗯,那个,我们今天呢,主要是测一下这个模型,啊,就是那个Cohere的模型。",
        "我们今天呢,主要是测一下这个模型,就是那个Cohere的模型。",
        ["嗯", "啊"],
    ),
    (
        "重复词：我们我们 / 就是说就是说",
        "我们我们接下来呢就是说就是说要看一下这个效果嗯就是那个效果怎么样",
        "我们接下来呢就是说要看一下这个效果就是那个效果怎么样",
        ["我们我们", "就是说就是说", "嗯"],
    ),
    (
        "正常叠用不能删：看看 / 研究研究 / 慢慢",
        "你先看看吧，我们再研究研究，慢慢来。",
        "你先看看吧，我们再研究研究，慢慢来。",
        [],
    ),
    (
        "句首语气词 + 后续标点收敛",
        "啊，这个方案我觉得可以。",
        "这个方案我觉得可以。",
        ["啊"],
    ),
    (
        "反复出现三次以上的单字重复",
        "我我我说的是这个意思。",
        "我说的是这个意思。",
        [],
    ),
    (
        "英文不该被动",
        "Yesterday it was 35 degrees in Barcelona.",
        "Yesterday it was 35 degrees in Barcelona.",
        [],
    ),
    (
        "句首「那个」+人称代词是废话",
        "那个我们用星火大模型来做提示词。",
        "我们用星火大模型来做提示词。",
        [],
    ),
    (
        "句首「那个」+名词是实指，不能删",
        "那个模型只有四亿五千万参数。",
        "那个模型只有四亿五千万参数。",
        [],
    ),
]

HOTWORD_CASES = [
    (
        "空格不敏感：紧凑写法补回空格",
        "嗯,那个Cohere的Transcribe2.0Nano,参数只有四亿五千万。",
        ["Transcribe 2.0 Nano"],
        "Transcribe 2.0 Nano",
    ),
    (
        "大小写不敏感",
        "我用的是 cohere transcribe。",
        ["Cohere Transcribe"],
        "Cohere Transcribe",
    ),
    (
        "中文热词近似纠正（编辑距离 1）",
        "这个是我们自己做的星火大摸型。",
        ["星火大模型"],
        "星火大模型",
    ),
    (
        "不相关的话不能被改",
        "今天我们来讲一下语音识别的原理。",
        ["星火大模型", "Cohere Transcribe"],
        "语音识别的原理",
    ),
]


def check(label: str, got: str, want: str, forbidden=None) -> bool:
    ok = got == want
    if ok and forbidden:
        ok = all(bad not in got for bad in forbidden)
    flag = "PASS" if ok else "FAIL"
    print(f"[{flag}] {label}")
    if not ok:
        print(f"       期望: {want}")
        print(f"       实际: {got}")
    return ok


def main() -> int:
    passed = total = 0

    print("== 填充词 / 重复词 ==")
    for label, src, want, forbidden in CASES:
        total += 1
        passed += check(label, clean_cn(src), want, forbidden)

    print("\n== 热词纠正 ==")
    for label, src, hws, must_have in HOTWORD_CASES:
        total += 1
        got, _ = correct_hotwords(src, hws)
        total_ok = must_have in got
        print(f"[{'PASS' if total_ok else 'FAIL'}] {label}")
        if not total_ok:
            print(f"       期望包含: {must_have}")
            print(f"       实际: {got}")
        passed += total_ok

    print("\n== 同音纠正（需要 pypinyin）==")
    try:
        import pypinyin  # noqa: F401

        has_pinyin = True
    except ImportError:
        has_pinyin = False
    if has_pinyin:
        total += 1
        # 两个字都错、但拼音完全一样，只有同音匹配能救回来
        got, changes = correct_hotwords("这次发布会请到了章三峰老师。", ["张三丰"])
        ok = "张三丰" in got
        print(f"[{'PASS' if ok else 'FAIL'}] 章三峰 -> 张三丰")
        if not ok:
            print(f"       实际: {got}")
        passed += ok

        total += 1
        got, _ = correct_hotwords("我们今天讨论的是语音识别的原理。", ["星火大模型"])
        ok = got == "我们今天讨论的是语音识别的原理。"
        print(f"[{'PASS' if ok else 'FAIL'}] 同音匹配不误伤无关内容")
        if not ok:
            print(f"       实际: {got}")
        passed += ok
    else:
        print("[SKIP] 没装 pypinyin，跳过同音匹配（uv pip install pypinyin 后可测）")

    print("\n== 热词解析（真实协议 payload）==")
    total += 1
    payload = {
        "user": {"uid": "voice-stick-local"},
        "audio": {"format": "ogg", "codec": "opus", "rate": 16000, "bits": 16, "channel": 1},
        "request": {
            "model_name": "bigmodel",
            "enable_nonstream": True,
            "result_type": "full",
            "resource_id": "volc.seedasr.sauc.duration",
            "corpus": {
                "context": json.dumps(
                    {"hotwords": [{"word": "小智"}, {"word": "VoiceStick"}]},
                    ensure_ascii=False,
                )
            },
        },
    }
    got = extract_hotwords(json.dumps(payload, ensure_ascii=False))
    ok = got == ["小智", "VoiceStick"]
    print(f"[{'PASS' if ok else 'FAIL'}] 双层转义的 corpus.context")
    if not ok:
        print(f"       实际: {got}")
    passed += ok

    total += 1
    wrapped = {"namespace": "BidirectionalASR", "event": 0, "req_params": payload}
    got = extract_hotwords(json.dumps(wrapped, ensure_ascii=False))
    ok = got == ["小智", "VoiceStick"]
    print(f"[{'PASS' if ok else 'FAIL'}] req_params 外层包装（FinishSession）")
    if not ok:
        print(f"       实际: {got}")
    passed += ok

    total += 1
    ok = extract_hotwords(b"{}") == []
    print(f"[{'PASS' if ok else 'FAIL'}] 无热词返回空列表")
    passed += ok

    print("\n== 组合入口 ==")
    total += 1
    got, changes = process(
        "嗯,那个我们用星火大摸型来做这个,就是说就是说要做热词纠正。",
        ["星火大模型"],
        mode="clean",
    )
    print(f"[INFO] 组合结果: {got}")
    print(f"[INFO] 热词改动: {changes}")
    ok = "嗯" not in got and "星火大模型" in got and "就是说就是说" not in got
    print(f"[{'PASS' if ok else 'FAIL'}] clean 模式同时做两件事")
    passed += ok

    total += 1
    got, _ = process("嗯,这个嗯就是那个效果。", ["小智"], mode="verbatim")
    ok = "嗯" in got
    print(f"[{'PASS' if ok else 'FAIL'}] verbatim 模式不动填充词")
    if not ok:
        print(f"       实际: {got}")
    passed += ok

    print(f"\n{passed}/{total} 通过")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
