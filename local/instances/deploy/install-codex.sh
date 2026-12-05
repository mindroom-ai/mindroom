#!/bin/sh
# Install the Apache-2.0 static musl Codex CLI for Connections -> Model accounts device-code sign-in.
# Like build-sqlite.sh, stage the files for the final image to copy.
set -eu

version=0.174.0
case "${TARGETARCH:-}" in
  amd64)
    triple=x86_64-unknown-linux-musl
    sha256=f724403204e9c42ce4d4f7d4a3de15b1d7aadb267cd0dd86e1f8d6e6da54aca1
    ;;
  arm64)
    triple=aarch64-unknown-linux-musl
    sha256=0e9d1672dababe7ff0acdb78126d44faefaba7481805e7f1adad6f96e371275f
    ;;
  *)
    printf 'Unsupported TARGETARCH for Codex: %s\n' "${TARGETARCH:-<unset>}" >&2
    exit 1
    ;;
esac

apt-get update
apt-get install -y --no-install-recommends ca-certificates curl
cd /tmp
curl -fsSL "https://github.com/openai/codex/releases/download/rust-v${version}/codex-${triple}.tar.gz" -o codex.tar.gz
printf '%s  %s\n' "${sha256}" "codex.tar.gz" | sha256sum -c -
tar -xzf codex.tar.gz
install -D -m 0755 "codex-${triple}" /codex/usr/local/bin/codex
rm -f codex.tar.gz "codex-${triple}"

# The archive contains only the binary; ship the upstream license and notice with it.
license_url="https://raw.githubusercontent.com/openai/codex/rust-v${version}"
mkdir -p /codex/usr/local/share/doc/codex
cd /codex/usr/local/share/doc/codex
curl -fsSL "${license_url}/LICENSE" -o LICENSE "${license_url}/NOTICE" -o NOTICE
sha256sum -c - <<'EOF'
d17f227e4df5da1600391338865ce0f3055211760a36688f816941d58232d8dc  LICENSE
9d71575ecfd9a843fc1677b0efb08053c6ba9fd686a0de1a6f5382fd3c220915  NOTICE
EOF
