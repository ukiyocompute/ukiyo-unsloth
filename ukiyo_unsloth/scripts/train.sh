# Runs on the rented GPU. Arguments: the config file name, then one data file name per local dataset.
# Standard input carries one line: the Hugging Face token, or an empty line.
set -eu
IFS= read -r TOKEN
if [ -n "$TOKEN" ]; then export HF_TOKEN="$TOKEN"; fi
cd /root/ukiyo-unsloth/run
config="$1"; shift
set -- --config "/root/ukiyo-unsloth/run/$config" --output-dir /root/ukiyo-unsloth/run/outputs $(for f in "$@"; do printf -- '--local-dataset /root/ukiyo-unsloth/run/%s ' "$f"; done)
exec "$HOME/.local/bin/unsloth" train "$@"
