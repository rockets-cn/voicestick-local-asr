"""识别结果后处理：中文填充词清理 + 热词纠正。

为什么只能做后处理，而不是喂给模型：

* 填充词 —— 模型的 ``transcript_mode="clean"`` 实测只对英文有效（英文的 uh/重复词能删干净），
  中文只删掉"呃"，"嗯""那个""我们我们""就是说就是说"全部保留，所以中文得自己处理。
* 热词 —— 模型 README 的 Limitations 写得很直接：
  "No unstructured prompting. Conditioning is limited to the built-in language and
   transcript-mode controls; free-form text prompts and custom vocabulary lists are
   not supported." 也就是说没有词表偏置，只能在识别结果上做纠正。

对外只有两个入口：

    clean_cn(text)                          # 填充词 + 重复词
    correct_hotwords(text, hotwords)        # 热词纠正
    process(text, hotwords, mode)           # 按模式组合上面两步

热词纠正做三档匹配，从严到宽：
    1. 空格/大小写/连字符不敏感（"Transcribe2.0Nano" -> "Transcribe 2.0 Nano"）
    2. 同音（装了 pypinyin 才生效，"小志" -> "小智"）
    3. 编辑距离 <= 1（仅对长度 >= 3 的热词）
"""

from __future__ import annotations

import json
import re

CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 现代汉语里几乎不构成词的字，见到就当语气词删掉
HARD_FILLERS = "嗯呃唔诶欸"

# 这些字在有意义的位置上是正常词（啊呀哦额…），只在独立出现时删
SOFT_FILLERS = "啊呀哦噢额哎唉"

# 口语里独立成句时是废话的实词，两侧都有标点才删（避免误伤"那个 Cohere 模型"）
STANDALONE_WORDS = ("那个", "这个", "然后", "就是说")

# 合法的单字重叠（看看 / 想想 / 慢慢 / 天天…），不能折叠
REDUP_KEEP = set(
    "看想试说走坐站等问听读写玩学查找聊谈帮谢笑哭慢快轻重合渐常刚恰稍微悄静默"
    "个天人家处种样步声字句点分批片回趟遍顿下上里次类份双对群每各明"
)

# 口语里会成双出现的双字组（"我们我们" / "就是就是"），折叠；其余 ABAB 视为正常叠用（研究研究）
DISFLUENCY_BIGRAMS = {
    "我们", "你们", "他们", "她们", "咱们", "大家",
    "就是", "那个", "这个", "然后", "因为", "所以", "但是", "如果", "可以",
    "其实", "那么", "这样", "那样", "的话", "这是", "它是", "还是", "或者",
}

PUNCT = "，,。.、；;！!？?：:…"


# ---------------------------------------------------------------- 填充词


def _strip_fillers(text: str) -> str:
    # 1. 硬填充词：无条件删，连它后面的分隔逗号一起
    text = re.sub(f"[{HARD_FILLERS}][，,、]?", "", text)

    # 2. 软填充词：句首的删掉（含后面的逗号）
    text = re.sub(rf"^\s*[{SOFT_FILLERS}][，,、\s]*", "", text)
    # 3. 软填充词：被标点夹住的删掉，保留第一个标点
    text = re.sub(
        rf"[{PUNCT}]\s*[{SOFT_FILLERS}]\s*[{PUNCT}]",
        lambda m: m.group(0)[0],
        text,
    )
    # 4. 软填充词：标点后紧跟、到句尾的删掉
    text = re.sub(rf"[{PUNCT}]\s*[{SOFT_FILLERS}]\s*$", lambda m: m.group(0)[0], text)

    # 5. 独立成句的实词（"嗯,那个,我们今天" -> "我们今天"）
    for word in STANDALONE_WORDS:
        text = re.sub(
            rf"(?:^|(?<=[{PUNCT}]))\s*{word}\s*(?=[{PUNCT}]|$)",
            "",
            text,
        )

    # 6. 句首的"那个/这个"+人称代词也是废话；但"那个模型"是实指，不能删
    text = re.sub(rf"^\s*(?:那个|这个)\s*(?=[我们你他她它您咱大伙])", "", text)
    return text


def _tidy_punct(text: str) -> str:
    text = re.sub(rf"^\s*[{PUNCT}]\s*", "", text)                # 句首标点
    text = re.sub(rf"([{PUNCT}])\s*(?:[{PUNCT}])+", r"\1", text)  # 连续标点
    text = re.sub(r"[，,、]\s*(?=[。.！!？?])", "", text)          # 逗号紧邻句末
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------- 重复词


def _collapse_repeats(text: str) -> str:
    def fix_until_stable(pattern: re.Pattern, repl, s: str) -> str:
        while True:
            new = pattern.sub(repl, s)
            if new == s:
                return s
            s = new

    # 3~4 字的整段重复（"就是说就是说"），直接折叠
    for n in (4, 3):
        text = fix_until_stable(re.compile(rf"(.{{{n}}})\1+"), r"\1", text)

    # 2 字重复（"我们我们"）：只折叠典型口语重复，保住"研究研究"这类正常叠用
    text = fix_until_stable(
        re.compile(r"(.{2})\1"),
        lambda m: m.group(1) if m.group(1) in DISFLUENCY_BIGRAMS else m.group(0),
        text,
    )

    # 单字重复（"我我"）：白名单里的正常重叠原样保留
    def one(m: re.Match) -> str:
        ch = m.group(1)
        if ch in REDUP_KEEP:
            return m.group(0)
        return ch

    return fix_until_stable(re.compile(r"([\u4e00-\u9fff])\1"), one, text)


def clean_cn(text: str) -> str:
    """去掉中文填充词与口语重复，顺手收拾被删空的标点。"""
    if not text:
        return text
    return _tidy_punct(_collapse_repeats(_strip_fillers(text)))


# ---------------------------------------------------------------- 热词


def _compact(text: str) -> str:
    """去掉空白与常见连接符并转小写，用于跨格式匹配。"""
    return re.sub(r"[\s\-_·]+", "", text).lower()


def _dist(a: str, b: str) -> int:
    """Levenshtein 距离（片段都短，直接 DP）。"""
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _to_pinyin(text: str) -> str | None:
    """装了 pypinyin 才能拿到拼音；没装就返回 None，调用方退化为编辑距离。"""
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        return None
    return "".join(lazy_pinyin(text))


def _match_spans(text: str, target: str) -> list[tuple[int, int]]:
    """在 text 里找出与 target 对应的片段，返回原文下标区间。

    target 已 compact 化；匹配在 compact 后的串上做，再映射回原文，
    这样 "Transcribe2.0Nano" 和 "Transcribe 2.0 Nano" 能对上。
    """
    # compact 串 + 每个字符在原文里的位置
    idx: list[int] = []
    chars: list[str] = []
    for i, ch in enumerate(text):
        if re.match(r"[\s\-_·]", ch):
            continue
        chars.append(ch.lower())
        idx.append(i)
    comp = "".join(chars)

    if not comp or not target:
        return []

    want_py = _to_pinyin(target)
    spans: list[tuple[int, int]] = []
    n = len(target)
    i = 0
    while i <= len(comp) - n:
        span = comp[i : i + n]
        ok = False
        if span == target:
            ok = True
        elif n >= 3 and _dist(span, target) <= 1:
            ok = True
        elif want_py is not None:
            got_py = _to_pinyin(span)
            if got_py and got_py == want_py:
                ok = True
        if ok:
            spans.append((idx[i], idx[i + n - 1] + 1))
            i += n
        else:
            i += 1
    return spans


def correct_hotwords(text: str, hotwords) -> tuple[str, list[tuple[str, str]]]:
    """把热词的近似写法纠正成规范写法。返回 (新文本, [(原, 新), ...])。"""
    if not text or not hotwords:
        return text, []

    changes: list[tuple[str, str]] = []
    spans: list[tuple[int, int, str]] = []
    for hw in sorted({h.strip() for h in hotwords if h and h.strip()}, key=len, reverse=True):
        for start, end in _match_spans(text, _compact(hw)):
            got = text[start:end]
            if got == hw:
                continue
            spans.append((start, end, hw))

    if not spans:
        return text, []

    # 从左到右应用，重叠的只取靠前的那个（长词优先已在排序里体现）
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out: list[str] = []
    cursor = 0
    for start, end, hw in spans:
        if start < cursor:
            continue
        out.append(text[cursor:start])
        out.append(hw)
        changes.append((text[start:end], hw))
        cursor = end
    out.append(text[cursor:])
    return "".join(out), changes


# ---------------------------------------------------------------- 组合入口


def process(
    text: str,
    hotwords=None,
    mode: str = "clean",
    cn_clean: bool | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """按模式组合后处理。cn_clean=None 表示自动（clean 模式且含中文时才清）。"""
    if not text:
        return text, []
    has_cn = bool(CJK_RE.search(text))
    if cn_clean is None:
        cn_clean = mode == "clean" and has_cn
    if cn_clean:
        text = clean_cn(text)
    if hotwords:
        text, changes = correct_hotwords(text, hotwords)
    else:
        changes = []
    return text, changes


def extract_hotwords(payload: bytes | str) -> list[str]:
    """从会话帧 payload 里取热词。

    客户端把热词塞在 ``request.corpus.context`` 里，而且内容是一段**再转义一次**的
    JSON 字符串：``{"hotwords":[{"word":"小智"},{"word":"VoiceStick"}]}``。
    FinishSession 的 payload 外面还多包了一层 ``req_params``，两种都兼容。
    """
    if not payload:
        return []
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8", "ignore")
    try:
        data = json.loads(payload)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, dict):
        return []

    req = data.get("req_params") if isinstance(data.get("req_params"), dict) else data
    # 正常帧是 {user, audio, request:{...}}，热词在 request.corpus 里
    if isinstance(req.get("request"), dict):
        req = req["request"]
    words: list[str] = []

    def take(items) -> None:
        for item in items or []:
            if isinstance(item, dict):
                item = item.get("word") or item.get("text") or ""
            if isinstance(item, str) and item.strip():
                words.append(item.strip())

    corpus = req.get("corpus") if isinstance(req.get("corpus"), dict) else {}
    context = corpus.get("context")
    if isinstance(context, str):
        try:
            context = json.loads(context)
        except ValueError:
            context = None
    if isinstance(context, dict):
        take(context.get("hotwords"))
    take(corpus.get("hotwords"))
    take(req.get("hotwords"))

    seen: set[str] = set()
    uniq: list[str] = []
    for w in words:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    return uniq
