# Runs on the rented GPU. Arguments: the config file name, then one uploaded dataset name per local dataset.
# Standard input carries one line: the Hugging Face token, or an empty line.
# `unsloth train` writes only below its own outputs folder and reads local datasets only from its own
# uploads folder, so the output folder and the datasets are given by name, not by path.
set -eu
IFS= read -r TOKEN
if [ -n "$TOKEN" ]; then export HF_TOKEN="$TOKEN"; fi
cd /root/ukiyo-unsloth/run
config="$1"; shift
set -- --config "/root/ukiyo-unsloth/run/$config" --output-dir ukiyo-run $(for f in "$@"; do printf -- '--local-dataset %s ' "$f"; done)
exec "$HOME/.local/bin/unsloth" train "$@"
