#!/usr/bin/env python3
"""VoiceStick 本地离线 ASR 服务。

说 VoiceStick Cloud 的二进制 WebSocket 协议，后端用 Cohere Transcribe 2.0 Nano
在本地推理。桌面端只需把 voicestick_cloud_url 指到本服务即可，无需改一行 C++。

用法:
    python server.py                        # 默认 127.0.0.1:8877，自动检测语种
    python server.py --language zh          # 强制中文，短音频更稳
    python server.py --mode verbatim        # 保留"嗯""啊"等填充词

协议帧格式 (与 VoiceStick desktop/windows/src/asr_protocol.cc 一致):
    [0x11][(type<<4)|flags][(serial<<4)][0x00]
    BE32 event
    BE32 len + session_id
    BE32 len + payload
"""

# 必须先设 HF_ENDPOINT 再 import transformers，否则镜像不生效
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import asyncio
import io
import json
import logging
import ssl
import struct
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import websockets
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

import postprocess

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "cohere-transcribe-2.0-nano"
DEFAULT_CERT = ROOT / "certs" / "server.crt"
DEFAULT_KEY = ROOT / "certs" / "server.key"

LOG = logging.getLogger("vs-asr")

# ---------------------------------------------------------------- 协议编解码

EV_START_CONNECTION = 1
EV_FINISH_CONNECTION = 2
EV_CONNECTION_STARTED = 50
EV_CONNECTION_FAILED = 51
EV_CONNECTION_FINISHED = 52
EV_START_SESSION = 100
EV_CANCEL_SESSION = 101
EV_FINISH_SESSION = 102
EV_SESSION_STARTED = 150
EV_SESSION_CANCELED = 151
EV_SESSION_FINISHED = 152
EV_TASK_REQUEST = 200
EV_ASR_RESPONSE = 451
EV_ASR_END = 459

MSG_FULL_SERVER_RESPONSE = 0x09
FLAG_EVENT = 0x04
SERIAL_JSON = 0x10


def parse_frame(data: bytes):
    """返回 (message_type, flags, serialization, event, session_id, payload)。"""
    if len(data) < 8:
        return None
    message_type = data[1] >> 4
    flags = data[1] & 0x0F
    serialization = data[2] >> 4
    offset = (data[0] & 0x0F) * 4
    if len(data) < offset + 4:
        return None
    (event,) = struct.unpack_from(">I", data, offset)
    offset += 4

    session_id = ""
    if len(data) >= offset + 4:
        (sid_len,) = struct.unpack_from(">I", data, offset)
        offset += 4
        if sid_len and len(data) >= offset + sid_len:
            session_id = data[offset : offset + sid_len].decode("utf-8", "ignore")
            offset += sid_len

    payload = b""
    if len(data) >= offset + 4:
        (plen,) = struct.unpack_from(">I", data, offset)
        offset += 4
        if plen:
            payload = data[offset : offset + plen]
    return message_type, flags, serialization, event, session_id, payload


def build_event(event: int, session_id: str = "", payload: bytes = b"") -> bytes:
    sid = session_id.encode("utf-8")
    body = struct.pack(">I", event)
    body += struct.pack(">I", len(sid)) + sid
    body += struct.pack(">I", len(payload)) + payload
    return bytes([0x11, (MSG_FULL_SERVER_RESPONSE << 4) | FLAG_EVENT, SERIAL_JSON, 0x00]) + body


# ---------------------------------------------------------------- 识别引擎


class Transcriber:
    def __init__(
        self,
        model_dir: str | Path,
        language: str | None,
        mode: str = "clean",
        cn_post: str = "auto",
    ):
        self.language = language
        self.mode = mode
        # auto = clean 模式且识别结果含中文时才清；on/off 强制
        self.cn_clean = {"auto": None, "on": True, "off": False}[cn_post]
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise SystemExit(
                f"找不到模型目录: {model_dir}\n"
                f"先运行:  python download_model.py"
            )
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(str(model_dir))
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(str(model_dir), dtype=torch.float32)
        self.model.eval()
        LOG.info("模型就绪 %.1fs", time.time() - t0)

    def _audio_from_ogg(self, blob: bytes) -> np.ndarray:
        data, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 16000:
            import librosa

            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        return np.ascontiguousarray(data, dtype=np.float32)

    def _run(self, audio: np.ndarray, language):
        inputs = self.processor.apply_transcription_request(
            audio, language=language, transcript_mode=self.mode
        ).to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=2048)
        # 不传 return_alignment_logits 时返回裸 Tensor，传了才返回带 .sequences 的对象
        seqs = out.sequences if hasattr(out, "sequences") else out
        texts = self.processor.decode(seqs, skip_special_tokens=True)
        if isinstance(texts, str):
            texts = [texts]
        # 超过 35 秒的音频会被自动切块，每块一条转录，必须全部拼接
        return "".join(t.strip() for t in texts).strip()

    def transcribe(self, ogg_blob: bytes, hotwords: list[str] | None = None) -> str:
        t0 = time.time()
        audio = self._audio_from_ogg(ogg_blob)
        dur = len(audio) / 16000
        text = self._run(audio, self.language)
        if not text and self.language is None:
            text = self._run(audio, "zh")
        dt = time.time() - t0
        LOG.info("音频 %.2fs -> %d 字, 耗时 %.2fs (RTFx %.1f)", dur, len(text), dt, dur / max(dt, 1e-6))

        raw = text
        text, changes = postprocess.process(
            text, hotwords, mode=self.mode, cn_clean=self.cn_clean
        )
        if changes:
            for old, new in changes:
                LOG.info("  热词纠正: %s -> %s", old, new)
        if text != raw:
            LOG.info("  原始: %s", raw)
        return text


# ---------------------------------------------------------------- 连接处理


async def handle_connection(ws, engine: Transcriber):
    peer = getattr(ws, "remote_address", ("?", 0))
    LOG.info("连接来自 %s", peer)
    sessions: dict[str, bytearray] = {}
    hotwords: dict[str, list[str]] = {}
    try:
        async for message in ws:
            if isinstance(message, str):
                continue
            parsed = parse_frame(message)
            if not parsed:
                LOG.warning("无法解析的帧 (%d bytes)", len(message))
                continue
            _mt, _flags, _ser, event, sid, payload = parsed

            if event == EV_START_CONNECTION:
                LOG.info("  -> 连接开始")
                await ws.send(build_event(EV_CONNECTION_STARTED))

            elif event == EV_FINISH_CONNECTION:
                await ws.send(build_event(EV_CONNECTION_FINISHED))
                break

            elif event == EV_START_SESSION:
                sessions[sid] = bytearray()
                # 客户端把热词放在 request.corpus.context 里（双层转义 JSON）
                words = postprocess.extract_hotwords(payload)
                if words:
                    hotwords[sid] = words
                    LOG.info("  -> 热词 %d 个: %s", len(words), ", ".join(words))
                await ws.send(build_event(EV_SESSION_STARTED, sid, b"{}"))

            elif event == EV_TASK_REQUEST:
                buf = sessions.setdefault(sid, bytearray())
                buf.extend(payload)

            elif event == EV_CANCEL_SESSION:
                sessions.pop(sid, None)
                hotwords.pop(sid, None)
                await ws.send(build_event(EV_SESSION_CANCELED, sid))

            elif event == EV_FINISH_SESSION:
                blob = bytes(sessions.pop(sid, b""))
                # FinishSession 的 payload 外面包了一层 req_params，热词可能只在这里
                late = postprocess.extract_hotwords(payload)
                words = late or hotwords.pop(sid, None)
                LOG.info("  -> 会话结束, 收到音频 %d bytes, 热词 %d 个", len(blob), len(words or []))
                try:
                    text = (
                        await asyncio.to_thread(engine.transcribe, blob, words) if blob else ""
                    )
                except Exception as exc:  # noqa: BLE001
                    LOG.exception("识别失败")
                    err = json.dumps({"message": str(exc)}, ensure_ascii=False).encode()
                    await ws.send(build_event(EV_CONNECTION_FAILED, sid, err))
                    continue
                body = json.dumps({"text": text}, ensure_ascii=False).encode()
                await ws.send(build_event(EV_ASR_RESPONSE, sid, body))
                await ws.send(build_event(EV_SESSION_FINISHED, sid, body))
                LOG.info("  -> 送出: %s", text)
    except websockets.ConnectionClosed:
        LOG.info("连接关闭 %s", peer)


async def main_async(args):
    engine = Transcriber(args.model, args.language, args.mode, args.cn_post)
    LOG.info("后处理: 中文填充词=%s, 热词=客户端通过 corpus.context 下发",
             {"auto": "自动(clean 且含中文)", "on": "开", "off": "关"}[args.cn_post])

    ssl_ctx = None
    scheme = "ws"
    if args.cert:
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(args.cert, args.key)
        scheme = "wss"

    async with websockets.serve(
        lambda ws: handle_connection(ws, engine),
        args.host,
        args.port,
        max_size=32 * 1024 * 1024,
        ping_interval=None,
        ssl=ssl_ctx,
    ):
        LOG.info("本地 ASR 服务已启动: %s://%s:%d/", scheme, args.host, args.port)
        LOG.info('桌面端配置: voicestick_cloud_url = "%s://127.0.0.1:%d/"', scheme, args.port)
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description="VoiceStick 本地离线 ASR 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="模型目录")
    parser.add_argument("--language", default=None, help="语种代码，如 zh / en；留空自动检测")
    parser.add_argument("--mode", default="clean", choices=["clean", "verbatim"])
    parser.add_argument(
        "--cn-post",
        default="auto",
        choices=["auto", "on", "off"],
        help="中文填充词清理：auto=clean 模式且识别结果含中文时才清",
    )
    parser.add_argument("--cert", default=str(DEFAULT_CERT), help="TLS 证书（给 wss:// 用；置空则跑明文 ws://）")
    parser.add_argument("--key", default=str(DEFAULT_KEY), help="TLS 私钥")
    args = parser.parse_args()
    if args.cert and not (Path(args.cert).is_file() and Path(args.key).is_file()):
        LOG.warning("证书缺失，退回明文 ws://（%s / %s）", args.cert, args.key)
        args.cert = ""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        LOG.info("已停止")


if __name__ == "__main__":
    main()
