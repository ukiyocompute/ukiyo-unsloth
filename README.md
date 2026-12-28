# Ukiyo for Unsloth

Fine-tune with [Unsloth](https://unsloth.ai) on a rented [Ukiyo](https://u-kiyo.ai) GPU. One command rents the GPU, installs Unsloth on it with Unsloth's own installer, and opens **Unsloth Studio in your browser**. Training runs on the rented GPU: your config, the dataset files you name, the models and the results live there until you copy the results home. Your Ukiyo login stays on your computer.

> **Status: 0.1.1, pre-release; not yet on PyPI.** Verified on a live rented GPU (Dec 29, 2026): the rental, Unsloth's own installer finishing unattended, the headless Studio start with the session password, and a real QLoRA fine-tune (llama-1b-alpaca, 60 steps) on an RTX 5090 — the 6 result files were copied home, the session stopped by itself, the final charge was $0.29, and there were no errors. Your times, disk use and costs will vary.

This is an independent tool made by Ukiyo. It is not made or endorsed by Unsloth AI. It does not contain or redistribute Unsloth: your rented machine downloads Unsloth from unsloth.ai.

## Install

You need Python 3.9 or newer and the `ssh` program. macOS and Linux have both.

Install from this repository:

```bash
python3 -m pip install --user git+https://github.com/ukiyocompute/ukiyo-unsloth
```

Once the package is published on PyPI, `python3 -m pip install --user ukiyo-unsloth` and, with [uv](https://docs.astral.sh/uv/), `uvx ukiyo-unsloth` will install it from there.

If your shell cannot find `ukiyo-unsloth` after a `--user` install, run it as `python3 -m ukiyo_unsloth.cli`.

## 1. Account and funds

```bash
ukiyo-unsloth setup
```

It shows the Ukiyo Terms, asks for a lifetime spending limit for this login (at least $5.00) and creates the account. Then it prints a Stripe link to add funds by card ($5.00 minimum). No API key and no email are needed.

If you already use the Ukiyo CLI or the Ukiyo ComfyUI extension on this computer, you are signed in already: all three share `~/.ukiyo/credentials.json`.

## 2. Unsloth Studio on a rented GPU

```bash
ukiyo-unsloth studio --gpu "RTX 4090" --cap 3.00
```

`--cap` is required: the most this session may cost, in dollars — for example `--cap 5` for a small run. There is no default; if you leave it out you are asked.

What happens:

1. The GPU is rented under your cap. If Ukiyo cannot rent that GPU at that cap, it says why and nothing is charged.
2. Unsloth is installed on the GPU with Unsloth's official installer.
3. Unsloth Studio starts on the GPU, bound to loopback only, with a password made for this session.
4. An encrypted SSH tunnel is opened and your browser opens `http://127.0.0.1:<port>`. The password is printed in the terminal.
5. You fine-tune in Studio as described in [Unsloth's documentation](https://unsloth.ai/docs).

When you are done, press **Ctrl-C** in the terminal. You are asked whether to copy the results to your results folder (copying is billed time), then the session ends and the final charge is shown. Results go to the folder given with `--results`; by default `./unsloth-results/`, relative to the directory you run the command from.

## 3. Training from a config file

```bash
ukiyo-unsloth train config.yaml --data my-rows.jsonl --gpu "RTX 4090" --cap 3.00
```

This runs `unsloth train --config config.yaml` on the GPU, shows the log, copies the output folder to your results folder (`--results`; default `./unsloth-results/`, relative to the directory you run the command from) and ends the session by itself. The exit code is the training's exit code (or 1 if training succeeded but the results could not be copied home). See [`examples/llama-1b-alpaca.yaml`](examples/llama-1b-alpaca.yaml).

- `--data FILE` uploads a local dataset file (repeatable). Only the config and the files you name are sent.
- `--hf-token-from-env` passes `HF_TOKEN` from your terminal to the GPU, for gated models.

## Stopping and what you pay

- You pay for the time the GPU is active, at the hourly price shown, plus data transfer by volume. Installing Unsloth, downloading models and copying results are part of that time.
- **Session cap.** `--cap` is required (for example `--cap 5` for a small run). The session stops when your cap is reached, or when Ukiyo's provider spending guard fires (at 97% of Ukiyo's provider allocation for your session), whichever comes first. Any unused credit returns to your Ukiyo balance. The cap is enforced by Ukiyo, not by your computer, even if your computer is off.
- Ctrl-C, closing the terminal, or `ukiyo-unsloth stop` ends the session. If the tool is killed outright, the session keeps running until its cap: run `ukiyo-unsloth studio` to rejoin it or `ukiyo-unsloth stop` to end it.
- There is no idle auto-stop in this version.
- Nothing is kept on the GPU after the session ends. Copy your results home or push them to Hugging Face first.

## Privacy and security

- Your Ukiyo login never leaves your computer except to the Ukiyo API. It is never sent to the GPU.
- The SSH key for the GPU is held in memory and in a private temporary file only while `ssh` runs.
- Studio is never exposed to the internet. It listens on loopback on the GPU and is reached only through the SSH tunnel from your computer.
- The Studio password is kept in `~/.ukiyo/unsloth-session.json` (readable only by you) while the session lives, so a rejoin can show it again.
- Unsloth's own defaults are left untouched, including its usage statistics. See Unsloth's documentation to change them.

## Limits of this version

- macOS and Linux. Windows is not supported yet (WSL should work but is untested).
- One session at a time per computer. Single-GPU training.
- Nothing persists between sessions, so models download again next time.

## Development

```bash
python -m pip install aiohttp          # the tests use a fake Ukiyo API written with aiohttp
cd tests && PYTHONPATH=.. python -m unittest discover -s . -p 'test_*.py'
```

The package itself has no dependencies. `ukiyo_unsloth/core` (login, API client, SSH, rental lifecycle, launch flow) is shared code written to be reused by other Ukiyo integrations; `ukiyo_unsloth/unsloth.py` and `ukiyo_unsloth/scripts/` are the only Unsloth-specific parts.

MIT licensed. "Unsloth" is a trademark of Unsloth AI Inc.
