#!/usr/bin/env python3
"""单进程端到端测试：同一事件循环里起服务端 + 跑客户端，日志全部可见。

不需要先手动启动服务，也不依赖端口是否被占用 —— 直接用系统分配的随机端口。

    python e2e_test.py
    python e2e_test.py --model path/to/model
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import websockets

from server import DEFAULT_MODEL, Transcriber, handle_connection
from test_client import EV, make_frame, parse_frame, to_ogg_opus

CASES = ["zh_fillers.mp3", "bcn_weather.mp3", "zh_repeat.mp3"]


async def run_flow(port: int, audio_path: Path, tls: bool):
    ogg = to_ogg_opus(audio_path)
    print(f"\n[客户端] {audio_path.name} -> Ogg Opus {len(ogg)} bytes")

    scheme, cli_ssl = "ws", None
    if tls:
        import ssl

        scheme = "wss"
        cli_ssl = ssl.create_default_context(cafile=str(ROOT / "certs" / "ca.crt"))

    async with websockets.connect(f"{scheme}://127.0.0.1:{port}/", ssl=cli_ssl) as ws:
        await ws.send(make_frame(0x01, 0x04, 0x01, EV["start_connection"], "", b"{}"))
        _, _, ev, _, _ = parse_frame(await asyncio.wait_for(ws.recv(), 30))
        print(f"[客户端] <- {ev} ConnectionStarted")
        assert ev == 50

        sid = "e2e-session-1"
        payload = json.dumps({
            "audio": {"format": "ogg", "codec": "opus", "rate": 16000, "bits": 16, "channel": 1},
            "request": {"enable_nonstream": True, "result_type": "full"},
        }).encode()
        await ws.send(make_frame(0x01, 0x04, 0x01, EV["start_session"], sid, payload))
        _, _, ev, got, _ = parse_frame(await asyncio.wait_for(ws.recv(), 30))
        print(f"[客户端] <- {ev} SessionStarted sid={got}")
        assert ev == 150 and got == sid

        step = 4096
        for i in range(0, len(ogg), step):
            await ws.send(make_frame(0x02, 0x04, 0x00, EV["task_request"], sid, ogg[i:i + step]))
        print("[客户端] -> 上传音频完毕")

        await ws.send(make_frame(0x01, 0x04, 0x01, EV["finish_session"], sid, b"{}"))

        while True:
            data = await asyncio.wait_for(ws.recv(), 180)
            _, _, ev, _, pl = parse_frame(data)
            body = pl.decode("utf-8", "ignore")
            print(f"[客户端] <- {ev} {body[:160]}")
            if ev == 152:
                return json.loads(body).get("text", "")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--mode", default="clean", choices=["clean", "verbatim"])
    ap.add_argument("--language", default=None)
    ap.add_argument("--tls", action="store_true", help="用 certs/ 里的证书跑 wss，验证 TLS 链路")
    args = ap.parse_args()

    sample_dir = ROOT / "samples"
    cases = [sample_dir / c for c in CASES if (sample_dir / c).exists()]
    if not cases:
        print("samples/ 里没有音频，先运行: python make_samples.py")
        return 1

    srv_ssl = None
    if args.tls:
        import ssl

        srv_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        srv_ssl.load_cert_chain(str(ROOT / "certs" / "server.crt"),
                                str(ROOT / "certs" / "server.key"))

    engine = Transcriber(args.model, args.language, args.mode)
    async with websockets.serve(
        lambda ws: handle_connection(ws, engine), "127.0.0.1", 0, ssl=srv_ssl
    ) as server:
        port = server.sockets[0].getsockname()[1]
        print(f"[服务端] 监听 {'wss' if args.tls else 'ws'}://127.0.0.1:{port}")
        for path in cases:
            text = await run_flow(port, path, args.tls)
            print(f"[结果] {text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
