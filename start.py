#!/usr/bin/env python
"""一键启动 VoiceStick 本地离线 ASR 服务（自动挑空闲端口、打印桌面端配置）。"""
import argparse
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT_CANDIDATES = [8877, 8899, 8911, 8933, 8765]
CERT = ROOT / "certs" / "server.crt"
KEY = ROOT / "certs" / "server.key"


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) != 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--language", default=None)
    ap.add_argument("--mode", default="clean", choices=["clean", "verbatim"])
    ap.add_argument("--cn-post", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--model", default=str(ROOT / "models" / "cohere-transcribe-2.0-nano"))
    ap.add_argument("--cert", default=str(CERT), help='TLS 证书；传 "" 关闭 TLS（旧版客户端才需要明文）')
    ap.add_argument("--key", default=str(KEY))
    args = ap.parse_args()

    port = args.port
    if port is None:
        port = next((p for p in PORT_CANDIDATES if port_free(p)), None)
        if port is None:
            print("找不到空闲端口，请用 --port 指定")
            return 1

    has_cert = bool(args.cert) and Path(args.cert).is_file() and Path(args.key).is_file()
    scheme = "wss" if has_cert else "ws"

    print("=" * 62)
    print(" VoiceStick 本地离线 ASR")
    print("=" * 62)
    print(f" 服务地址 : {scheme}://127.0.0.1:{port}/")
    print(f" 模型目录 : {args.model}")
    print(f" 识别模式 : {args.mode}   语种: {args.language or '自动检测'}")
    print()
    print(r" 桌面端 %APPDATA%\VoiceStick\config.toml 填：")
    print('   asr_provider = "voicestick_cloud"')
    print(f'   voicestick_cloud_url = "{scheme}://127.0.0.1:{port}/"')
    print('   voicestick_api_key = "local"')
    print('   asr_hotwords = "VoiceStick,Cohere"      # 可选，热词用逗号分隔')
    if not has_cert:
        print()
        print(" [!] 没有找到证书，跑的是明文 ws://")
        print("     新版 VoiceStick (2.5.0+) 会拒绝 ws:// 并报 Invalid ASR URL")
        print("     修复: ./gen_certs.sh --install")
    print("=" * 62)
    print(" 首次启动约 35 秒（torch 冷导入），Ctrl+C 停止")
    print("=" * 62, flush=True)

    cmd = [
        sys.executable, "-u", str(ROOT / "server.py"),
        "--port", str(port), "--model", args.model, "--mode", args.mode,
        "--cert", args.cert if has_cert else "", "--key", args.key,
        "--cn-post", args.cn_post,
    ]
    if args.language:
        cmd += ["--language", args.language]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
