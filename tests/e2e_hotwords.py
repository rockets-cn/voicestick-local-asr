"""临时验证：热词 + 中文填充词在真实协议链路上是否生效（单进程，随机端口）。"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import websockets

import test_client
from server import Transcriber, handle_connection


async def main():
    engine = Transcriber(str(ROOT / "models" / "cohere-transcribe-2.0-nano"), None, "clean", "auto")
    async with websockets.serve(lambda ws: handle_connection(ws, engine), "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        print(f"[服务端] ws://127.0.0.1:{port}\n")

        print("=== A. 无热词（基线）===")
        base = await test_client.run(ROOT / "samples" / "zh_fillers.mp3", f"ws://127.0.0.1:{port}/")

        print("\n=== B. 带热词 ===")
        withhw = await test_client.run(
            ROOT / "samples" / "zh_fillers.mp3",
            f"ws://127.0.0.1:{port}/",
            hotwords=["Transcribe 2.0 Nano", "Cohere"],
        )

        print("\n=== C. verbatim 模式（不该清填充词）===")
        engine.mode = "verbatim"
        vera = await test_client.run(
            ROOT / "samples" / "zh_fillers.mp3",
            f"ws://127.0.0.1:{port}/",
            hotwords=["Transcribe 2.0 Nano"],
        )

        print("\n" + "=" * 60)
        print("基线  :", base)
        print("热词  :", withhw)
        print("原话  :", vera)
        print("=" * 60)
        checks = [
            ("填充词被清掉", "嗯" not in withhw),
            ("重复的'那个'单独出现被清", ",那个," not in withhw),
            ("热词补回空格", "Transcribe 2.0 Nano" in withhw),
            ("verbatim 保留填充词", "嗯" in vera),
        ]
        for name, ok in checks:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}")


asyncio.run(main())
