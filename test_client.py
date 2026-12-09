#!/usr/bin/env python3
"""按 VoiceStick 客户端的行为，用完全相同的二进制帧格式测试本地 ASR 服务。

流程: StartConnection -> ConnectionStarted -> StartSession -> SessionStarted
      -> TaskRequest(ogg opus 分片) -> FinishSession -> AsrResponse + SessionFinished

用法:
    python test_client.py                          # 用 samples/ 里第一个音频
    python test_client.py samples/zh_fillers.mp3
    python test_client.py audio.wav --server ws://127.0.0.1:8877/
"""

import argparse
import asyncio
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parent

EV = {
    "start_connection": 1,
    "finish_connection": 2,
    "start_session": 100,
    "finish_session": 102,
    "task_request": 200,
}


def make_frame(message_type: int, flags: int, serialization: int, event: int,
               session_id: str, payload: bytes) -> bytes:
    sid = session_id.encode()
    body = struct.pack(">I", event)
    body += struct.pack(">I", len(sid)) + sid
    body += struct.pack(">I", len(payload)) + payload
    return bytes([0x11, (message_type << 4) | flags, serialization << 4, 0x00]) + body


def parse_frame(data: bytes):
    message_type = data[1] >> 4
    flags = data[1] & 0x0F
    offset = (data[0] & 0x0F) * 4
    (event,) = struct.unpack_from(">I", data, offset)
    offset += 4
    (sid_len,) = struct.unpack_from(">I", data, offset)
    offset += 4
    sid = data[offset:offset + sid_len].decode() if sid_len else ""
    offset += sid_len
    (plen,) = struct.unpack_from(">I", data, offset)
    offset += 4
    payload = data[offset:offset + plen]
    return message_type, flags, event, sid, payload


def to_ogg_opus(path: str | Path) -> bytes:
    """把任意音频转成 16kHz 单声道 Ogg Opus 字节流（模拟设备上报的格式）。"""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    buf = io.BytesIO()
    sf.write(buf, data, 16000, format="OGG", subtype="OPUS")
    return buf.getvalue()


async def run(audio_path: str | Path, server: str, ca: str | None = None, hotwords: list[str] | None = None):
    ogg = to_ogg_opus(audio_path)
    print(f"音频 {audio_path} -> Ogg Opus {len(ogg)} bytes")

    ssl_ctx = None
    if server.startswith("wss://") and ca:
        import ssl

        ssl_ctx = ssl.create_default_context(cafile=ca)

    async with websockets.connect(server, ssl=ssl_ctx) as ws:
        # 1. 建立连接
        await ws.send(make_frame(0x01, 0x04, 0x01, EV["start_connection"], "", b"{}"))
        _, _, ev, _, _ = parse_frame(await ws.recv())
        print(f"<- event={ev} (期望 50 ConnectionStarted)")
        assert ev == 50

        # 2. 开始会话（客户端自己生成 session id）
        session_id = "test-session-0001"
        request = {
            "model_name": "bigmodel", "enable_nonstream": True,
            "result_type": "full", "resource_id": "volc.seedasr.sauc.duration",
        }
        if hotwords:
            # 与 asr_protocol.cc 的 HotwordsCorpusJson 一致：context 是一段再转义的 JSON 字符串
            request["corpus"] = {
                "context": json.dumps(
                    {"hotwords": [{"word": w} for w in hotwords]}, ensure_ascii=False
                )
            }
        session_payload = json.dumps({
            "user": {"uid": "voice-stick-local"},
            "audio": {"format": "ogg", "codec": "opus", "rate": 16000, "bits": 16, "channel": 1},
            "request": request,
        }, ensure_ascii=False).encode()
        await ws.send(make_frame(0x01, 0x04, 0x01, EV["start_session"], session_id, session_payload))
        _, _, ev, sid, _ = parse_frame(await ws.recv())
        print(f"<- event={ev} sid={sid} (期望 150 SessionStarted)")
        assert ev == 150 and sid == session_id

        # 3. 分片上传音频（message_type=0x02, serialization=0x00 原始字节）
        step = 4096
        for i in range(0, len(ogg), step):
            await ws.send(make_frame(0x02, 0x04, 0x00, EV["task_request"], session_id, ogg[i:i + step]))
        print(f"-> 已发送 {len(ogg)} bytes 音频")

        # 4. 结束会话
        await ws.send(make_frame(0x01, 0x04, 0x01, EV["finish_session"], session_id, b"{}"))

        final = None
        while True:
            data = await asyncio.wait_for(ws.recv(), timeout=180)
            _, _, ev, sid, pl = parse_frame(data)
            body = pl.decode("utf-8", "ignore")
            print(f"<- event={ev} sid={sid} payload={body[:200]}")
            if ev == 152:
                final = json.loads(body).get("text", "")
                break
        print(f"\n最终识别结果:\n  {final}")
        return final


def main():
    ap = argparse.ArgumentParser(description="协议级测试客户端")
    ap.add_argument("audio", nargs="?", default=None, help="待识别音频，默认 samples/zh_fillers.mp3")
    ap.add_argument("--server", default="ws://127.0.0.1:8877/")
    ap.add_argument("--ca", default=str(ROOT / "certs" / "ca.crt"),
                    help="wss 时用于校验服务端证书的 CA")
    ap.add_argument("--hotwords", default="", help='热词，逗号分隔，如 "小智,VoiceStick"')
    args = ap.parse_args()

    hotwords = [w.strip() for w in args.hotwords.split(",") if w.strip()]

    audio = args.audio
    if audio is None:
        default = ROOT / "samples" / "zh_fillers.mp3"
        if not default.exists():
            print("没有默认样本，先运行: python make_samples.py")
            return 1
        audio = default
    asyncio.run(run(audio, args.server, args.ca, hotwords))
    return 0


if __name__ == "__main__":
    sys.exit(main())
