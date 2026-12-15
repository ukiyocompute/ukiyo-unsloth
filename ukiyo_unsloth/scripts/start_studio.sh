# Runs on the rented GPU. Starts Unsloth Studio on loopback only; it is reached through the SSH tunnel.
# Standard input carries one line: the Studio password.
set -eu
IFS= read -r UNSLOTH_STUDIO_PASSWORD
export UNSLOTH_STUDIO_PASSWORD
mkdir -p /root/ukiyo-unsloth
cd /root/ukiyo-unsloth
if ! curl -fsS -o /dev/null http://127.0.0.1:8888/ 2>/dev/null; then
  nohup "$HOME/.local/bin/unsloth" studio -H 127.0.0.1 -p 8888 > studio.log 2>&1 < /dev/null &
fi
i=0
while [ "$i" -lt 150 ]; do
  if curl -fsS -o /dev/null http://127.0.0.1:8888/ 2>/dev/null; then echo "studio-ready"; exit 0; fi
  i=$((i + 1)); sleep 2
done
tail -n 30 studio.log || true
exit 1
