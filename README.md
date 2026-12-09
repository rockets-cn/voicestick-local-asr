# VoiceStick 本地离线语音识别

把 VoiceStick（M5Stack StickS3 语音棒，十方融海开源，MIT）的 ASR 从云端换成**本机离线推理**，
后端用 [Cohere Transcribe 2.0 Nano](https://modelscope.cn/models/CohereLabs/cohere-transcribe-2.0-nano)
（456M 参数，Apache 2.0）。

**不改一行 C++、不重编桌面端** —— 桌面端的 ASR 地址本来就是配置项，本服务说完相同的
二进制 WebSocket 协议，把配置指过来即可。

```
StickS3 ──BLE──> VoiceStick 桌面端 ──ws://127.0.0.1:8877──> 本服务 ──> Cohere Transcribe 2.0 Nano
                (录音/Opus/交互)      (Ogg Opus 音频)        (本地识别)        (纯离线)
```

## 快速开始

```bash
pip install -r requirements.txt

python download_model.py        # 从魔搭下模型，912MB 约 5 分钟
python make_samples.py          # 生成测试音频到 samples/（可选，验证用）

# 终端 1：启动服务（首次约 35 秒：torch 冷导入 30s + 模型加载 5s）
python start.py --language zh

# 终端 2：协议级自测（不需要真的语音棒）
python test_client.py samples/zh_fillers.mp3
```

看到 `最终识别结果: ...` 说明链路通了。

## 接到 VoiceStick 桌面端

> **版本差异很重要**：开源的 `78/voicestick`（旧版）接受 `ws://` 明文；
> 而 **VoiceStickPlus 2.5.0+** 起强制 TLS，`ws://` 会在建连前就被判 `Invalid ASR URL`
> （设备屏幕显示 15 字节错误），必须走 `wss://`。下面按新版写，旧版把 `wss` 换回 `ws` 即可。

### 第一步：生成并信任本地证书

```bash
./gen_certs.sh --install      # 生成 certs/ 并把 CA 装入 Windows 当前用户受信任根
```

自签证书没法被系统默认信任，不装的话客户端会报证书校验失败。
装的是**当前用户**范围，不需要管理员权限，也不影响其他账户。反悔时删掉即可：

```
certutil -user -delstore Root <CA指纹>
```

### 第二步：启动服务（默认已带 TLS）

```bash
python server.py --language zh
# 日志: 本地 ASR 服务已启动: wss://127.0.0.1:8877/
```

不需要 TLS 时加 `--cert ""` 退回明文 `ws://`（仅旧版客户端适用）。

### 第三步：改配置

编辑 `%APPDATA%\VoiceStick\config.toml`：

```toml
asr_provider = "voicestick_cloud"
voicestick_cloud_url = "wss://127.0.0.1:8877/"
voicestick_api_key = "local"          # 占位即可，客户端不允许为空
```

重启桌面端，按住语音棒说话 → 松开 → 文字由本机模型识别后自动粘贴。

> **密钥不能留空**：`AsrClientWin::Start` 里写死了空 key 直接报 `Missing ASR API key`
> 并拒绝启动。填任意占位值，本服务会忽略该字段。

> **配置会被覆盖**：新版桌面端在**退出时**把内存里的配置写回 config.toml。
> 所以改配置必须「先完全退出 App → 再改文件 → 再启动」，否则改动会被冲掉。

## 命令行参数

`server.py` / `start.py`：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` | `127.0.0.1` | 只监听本机，不对外暴露 |
| `--port` | `8877` | `start.py` 会自动找空闲端口 |
| `--model` | `models/cohere-transcribe-2.0-nano` | 模型目录 |
| `--language` | 自动检测 | 填 `zh` 强制中文；**短音频（<4s）建议显式指定** |
| `--mode` | `clean` | `clean` 去填充词，`verbatim` 保留原话 |
| `--cert` | `certs/server.crt` | TLS 证书；**置空 `--cert ""` 则跑明文 `ws://`** |
| `--key` | `certs/server.key` | TLS 私钥 |
| `--cn-post` | `auto` | 中文填充词清理：`auto`（clean 且含中文）/ `on` / `off` |

## 实测数据（纯 CPU，Intel Arc 集显机器，无独显）

| 音频 | 耗时 | RTFx |
|---|---|---|
| 11.0s 英文 | 2.99s | 3.7 |
| 9.5s 中文 | ~1.8s | ~5 |
| 625.7s 中文长音频 | 49.8s | 12.6 |

- 模型常驻内存约 **3.1 GB**。
- 识别是**非流式**的：录音结束才开始算，1–3 秒出结果，和「按住说话 → 松开出字」天然契合。
- 长音频（10 分钟）字符匹配率 **98.63%**，26 处差异全是数字写法归一化
  （`十四→14`），无实质性错字。

## 中文填充词清理 & 热词纠正

这两件事**模型自己做不到**，都在 `postprocess.py` 里做后处理：

* **填充词** —— 模型的 `transcript_mode="clean"` 实测只对英文有效：英文的 `uh`、`go go`
  能删干净，中文只删掉「呃」，「嗯」「那个」「我们我们」「就是说就是说」全部保留。
* **热词** —— 模型 README 的 Limitations 写得很直接：
  *"No unstructured prompting. Conditioning is limited to the built-in language and
  transcript-mode controls; free-form text prompts and custom vocabulary lists are not supported."*
  也就是**没有词表偏置**，只能在识别结果上纠正。

### 填充词规则（只在 `clean` 模式且结果含中文时生效）

| 规则 | 例子 |
|---|---|
| 语气词见到就删 | `嗯` `呃` `唔` `诶` |
| 仅在独立时删（避免误伤） | `啊，` `，哦，` `呀` |
| 独立成句的实词删掉 | `嗯,那个,我们今天` → `我们今天` |
| 句首「那个/这个」+人称代词 | `那个我们用…` → `我们用…`（`那个模型` 保留） |
| 口语重复折叠 | `我们我们`→`我们`，`就是说就是说`→`就是说`，`我我我`→`我` |
| 正常叠用不动 | `看看` `研究研究` `慢慢` `天天` |

`verbatim` 模式完全不动填充词，但对热词仍然生效（热词是写法规范化，不属于删内容）。

### 热词：三档匹配，从严到宽

热词由桌面端的 `asr_hotwords` 下发，走 `request.corpus.context`（**双层转义的 JSON**）：

```
asr_hotwords = "VoiceStick,Cohere,Transcribe 2.0 Nano"
```

| 档 | 依据 | 例子 |
|---|---|---|
| 1 | 空格 / 大小写 / 连字符不敏感 | `Transcribe2.0Nano` → `Transcribe 2.0 Nano` |
| 2 | 同音（需装 `pypinyin`） | `章三峰` → `张三丰` |
| 3 | 编辑距离 ≤ 1（仅长度 ≥ 3 的热词） | `星火大摸型` → `星火大模型` |

同音档只有在装了 `pypinyin` 时才启用，没装会自动退化为第 1、3 档。

### 实测对比（同一段音频，`samples/zh_fillers.mp3`）

```
原始模型输出（clean 模式）
  嗯,那个,我们今天呢,主要是测一下这个语音识别的模型,啊,就是那个Cohere的Transcribe2.0Nano,
  它的参数呢,大概只有四亿五千万。嗯,跑起来还挺快的。

后处理后（热词 "Transcribe 2.0 Nano"）
  我们今天呢,主要是测一下这个语音识别的模型,就是那个Cohere的Transcribe 2.0 Nano,
  它的参数呢,大概只有四亿五千万。跑起来还挺快的。
```

自己跑一遍：

```bash
python tests/test_postprocess.py             # 19 个用例，无需模型
python tests/e2e_hotwords.py                # 真模型 + 真实协议，需要 models/
python test_client.py --hotwords "小智,VoiceStick"
```

## 已知限制

1. **短音频（<4s）自动语种检测可能出错**，建议 `--language zh`。
2. **首次启动慢**：torch/transformers 冷导入实测约 30 秒，之后每句 1–3 秒。
3. 时间戳本服务没做，但模型支持，见 `bench/bench_timestamps.py`。
4. **中文 clean 模式和热词都靠后处理**，原因见下一节 —— 模型本身这两件事都做不了。

## 两个坑（踩过，记下来）

**1. 长音频必须拼接所有分块。**
超过 35 秒的音频会被自动切块，`generate` 返回的 `sequences` 形状是 `(块数, token数)`，
`processor.decode()` 返回的是「每块一条转录」的**列表**。只取 `[0]` 就只拿到第一块 ——
10 分钟音频只能出 169 字（原文 3048 字），而且加大 `max_new_tokens` 完全没用。

**2. 时间戳的正确 API 不是 `return_timestamps`。**
网上文档写的那个在 transformers 里会被**静默忽略**，要的是：

```python
out = model.generate(**inputs, return_alignment_logits=True)   # 10ms 精度
chunks = processor.align_word_timestamps(
    texts, out.alignment_logits, inputs["attention_mask"],
    language="en", audio_chunk_index=inputs["audio_chunk_index"],
)[0]["chunks"]      # [{'text': 'Yesterday', 'timestamp': (0.93, 1.52)}, ...]
```

英文按词、中文按字，另有 80ms 的 `return_word_timestamp_logits=True`
（`word_timestamp_logits`，就是 vLLM 对外提供的那一档）。

## 协议说明

帧格式与上游 `desktop/windows/src/asr_protocol.cc` 完全一致：

```
[0x11][(type<<4)|flags][(serial<<4)][0x00]
BE32 event
BE32 len + session_id
BE32 len + payload
```

交互时序：

| 客户端 | 服务端 |
|---|---|
| `1` StartConnection | → `50` ConnectionStarted |
| `100` StartSession | → `150` SessionStarted（回显 session_id） |
| `200` TaskRequest × N（Ogg Opus 分片） | 累积缓冲区 |
| `102` FinishSession | → `451` AsrResponse → `152` SessionFinished（`{"text": ...}`） |
| `101` CancelSession | → `151` SessionCanceled |

音频按设备实际格式解码：Ogg 容器 + Opus 编码 + 16kHz 单声道，libsndfile 直接支持，
和模型输入格式天然对齐。

## 文件结构

```
.
├─ server.py              # 主服务：协议实现 + Cohere 推理
├─ postprocess.py         # 中文填充词清理 + 热词纠正
├─ start.py               # 一键启动，自动挑空闲端口并打印配置
├─ test_client.py         # 模拟桌面端的协议级测试客户端（支持 --hotwords）
├─ e2e_test.py            # 单进程端到端（服务端+客户端同一循环，随机端口）
├─ gen_certs.sh           # 生成自签 CA + localhost 证书（--install 装信任）
├─ download_model.py      # 从魔搭下模型权重
├─ make_samples.py        # 用 edge-tts 生成测试音频
├─ tests/
│  ├─ test_postprocess.py # 后处理单测（19 个用例，不需要模型）
│  └─ e2e_hotwords.py     # 热词/填充词的真模型端到端对比
├─ bench/
│  ├─ bench_modes.py      # 三语种 × verbatim/clean 对比
│  ├─ bench_timestamps.py # 词级时间戳（10ms / 80ms）
│  └─ bench_long.py       # 长音频吞吐 + 分块拼接 + 对齐覆盖
├─ models/                # 模型权重（gitignore）
├─ samples/               # 测试音频（gitignore）
└─ out/                   # bench 产物（gitignore）
```

## 上游对照

协议实现对照的是 VoiceStick 官方源码：
`github.com/78/voicestick` → `desktop/windows/src/asr_protocol.cc`、`asr_client_win.cc`。

## License

本项目代码 MIT。模型权重为 Apache 2.0，版权归 Cohere Labs。
