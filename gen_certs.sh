#!/usr/bin/env bash
# 生成本地自签 CA + 服务器证书（SAN: 127.0.0.1 / localhost / ::1）。
#
# 为什么需要：VoiceStick 2.5.0 起强制 TLS，ws:// 明文会被判 "Invalid ASR URL"，
# 所以本地服务必须跑 wss://。而浏览器/客户端只认受信任的证书链，所以：
#   1. 自建一个 CA
#   2. 用它签一张 localhost 证书
#   3. 把 CA 装进「当前用户」的受信任根（不装则客户端报证书错误）
#
# 用法:
#   ./gen_certs.sh            只生成证书到 certs/
#   ./gen_certs.sh --install  生成并装入 Windows 当前用户信任库（无需管理员）

set -euo pipefail
cd "$(dirname "$0")"

mkdir -p certs
cd certs

if [ -f ca.crt ] && [ -f server.crt ] && [ -f server.key ]; then
  echo "证书已存在，跳过生成（要重造就先删掉 certs/*.crt certs/*.key）"
else
  cat > ext.cnf <<'EOF'
basicConstraints=CA:FALSE
keyUsage=digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:localhost,IP:127.0.0.1,IP:::1
EOF
  openssl req -x509 -newkey rsa:2048 -sha256 -days 3650 -nodes \
    -keyout ca.key -out ca.crt \
    -subj "/CN=VoiceStick Local Root CA/O=voicestick-local-asr"
  openssl req -newkey rsa:2048 -nodes -keyout server.key -out server.csr \
    -subj "/CN=localhost"
  openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
    -out server.crt -days 3650 -sha256 -extfile ext.cnf
  rm -f server.csr ext.cnf
  echo "已生成: certs/ca.crt  certs/server.crt  certs/server.key"
fi

if [ "${1:-}" = "--install" ]; then
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
      powershell -NoProfile -Command "
        \$c = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2('$(pwd -W)/ca.crt')
        \$s = New-Object System.Security.Cryptography.X509Certificates.X509Store('Root','CurrentUser')
        \$s.Open('ReadWrite')
        if (-not (\$s.Certificates | Where-Object { \$_.Thumbprint -eq \$c.Thumbprint })) { \$s.Add(\$c); 'CA 已装入当前用户受信任根' }
        else { 'CA 已存在，跳过' }
        \$s.Close()"
      ;;
    Darwin)
      echo "macOS 请手动执行: sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain certs/ca.crt"
      ;;
    Linux)
      echo "Linux 请手动执行: sudo cp certs/ca.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates"
      ;;
  esac
fi

echo
echo "移除信任（如需反悔）:"
echo "  certutil -user -delstore Root E127879B88A3F108A2D99D87B869E4911732E210"
echo "  （或 certmgr.msc -> 受信任的根证书颁发机构 -> 删除 VoiceStick Local Root CA）"
