# Runs on the rented GPU. Installs Unsloth with Unsloth's own installer; nothing else is changed.
set -eu
export DEBIAN_FRONTEND=noninteractive
if [ ! -x "$HOME/.local/bin/unsloth" ]; then
  curl -fsSL https://unsloth.ai/install.sh | sh
fi
test -x "$HOME/.local/bin/unsloth"
