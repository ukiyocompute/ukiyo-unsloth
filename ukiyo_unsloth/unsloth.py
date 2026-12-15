"""What is specific to Unsloth: install it with its own installer, serve Studio through a tunnel,
or run `unsloth train` once. Everything else comes from ukiyo_unsloth.core."""
import os
import re
import secrets
import time
from pathlib import Path

from .core import launch, ssh

NAME = "unsloth"                                    # the session file is ~/.ukiyo/unsloth-session.json
WORK = "/root/ukiyo-unsloth"
STUDIO_HOME = "/root/.unsloth/studio"               # where Unsloth's installer puts it; Unsloth reads and writes only below this
RUN_NAME = "ukiyo-run"
RUN_OUTPUTS = f"{STUDIO_HOME}/outputs/{RUN_NAME}"   # `unsloth train` refuses an output folder outside its own outputs folder
DATA_UPLOADS = f"{STUDIO_HOME}/assets/datasets/uploads"   # and reads local datasets only from its own uploads folder
STUDIO_PORT = 8888
STUDIO_RESULTS = (STUDIO_HOME + "/outputs", STUDIO_HOME + "/exports")
CONFIG_TYPES = (".yaml", ".yml", ".json")
DATA_TYPE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
HF_TOKEN = re.compile(r"^[A-Za-z0-9_-]{8,200}$")
SCRIPTS = Path(__file__).parent / "scripts"


class UnslothError(Exception):
    pass


def _script(name):
    return (SCRIPTS / name).read_text(encoding="utf-8")


def _shell(script, *arguments):
    """A fixed script of ours as one quoted argument; only fixed names follow it."""
    return ["bash", "-c", script, "bash", *arguments]


def install(console, remote):
    console.say("Installing Unsloth on the GPU with Unsloth's own installer. This is billed time.")
    code = remote.stream(_shell(_script("install.sh")), on_line=lambda line: console.say("  " + line))
    if code != 0:
        raise UnslothError("Unsloth could not be installed on the GPU. The lines above say why.")


def _size(amount):
    return f"{amount / 1024 ** 3:.1f} GB" if amount >= 1024 ** 3 else f"{max(1, amount // 1024 ** 2)} MB"


def copy_home(console, remote, folders, results, *, ask=True):
    """Copy result folders from the GPU into a new local folder. Returns the folder, or None."""
    found = [(folder, remote.size_of(folder)) for folder in folders]
    found = [(folder, size) for folder, size in found if size]
    if not found:
        console.say("There are no result files on the GPU to copy.")
        return None
    total = sum(size for _, size in found)
    target = Path(results).expanduser().resolve() / time.strftime("%Y%m%d-%H%M%S")
    if ask and not console.confirm(f"Copy the results ({_size(total)}) to {target} before the GPU is destroyed? "
                                   "Copying is billed time.", default=True):
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    for folder, _ in found:
        name = target if len(found) == 1 else target / Path(folder).name
        if len(found) > 1:
            target.mkdir(exist_ok=True)
        remote.fetch_folder(folder, name)
    console.say(f"Results saved in {target}")
    return target


def studio(console, api, *, gpu, count, cap, results, make_remote=ssh.Remote, poll_seconds=15):
    """Rent, install, start Studio on the GPU, open it in the local browser, end the rental on exit."""
    rental, remote, fresh = launch.bring_up(console, api, NAME, gpu=gpu, count=count, cap=cap, make_remote=make_remote)
    tunnel = None
    try:
        password = rental.record.get("studioPassword")
        if not password:
            install(console, remote)
            password = secrets.token_urlsafe(12)
            rental.note(studioPassword=password)            # kept in the private session file so a rejoin can show it
        console.say("Starting Unsloth Studio on the GPU…")
        code = remote.stream(_shell(_script("start_studio.sh")), stdin=password + "\n", hide=(password,),
                             on_line=lambda line: None if line == "studio-ready" else console.say("  " + line))
        if code != 0:
            raise UnslothError("Unsloth Studio did not start on the GPU. The lines above say why.")
        tunnel = remote.tunnel(STUDIO_PORT)
        console.say("")
        console.say(f"Unsloth Studio is ready: {tunnel.url}")
        console.say(f"Studio password: {password}")
        console.say("It runs on your rented GPU and is reachable only from this computer.")
        console.say("Press Ctrl-C here when you are done. That ends the session and the billing.")
        console.open(tunnel.url)
        while True:
            console.sleep(poll_seconds)
            view = rental.status()
            if view.get("status") != "ACTIVE":
                console.say("The GPU session has ended at Ukiyo.")
                break
            if not tunnel.alive():
                console.say("The connection dropped. Reconnecting…")
                tunnel = remote.tunnel(STUDIO_PORT, local_port=tunnel.port)
    except KeyboardInterrupt:
        console.say("")
        try:
            copy_home(console, remote, STUDIO_RESULTS, results)
        except (ssh.RemoteError, OSError, KeyboardInterrupt) as error:
            console.say("The results were not copied: " + (getattr(error, "message", None) or str(error) or "interrupted"))
    finally:
        try:
            if tunnel:
                tunnel.close()
        finally:
            launch.finish(console, rental)                  # tidying up the tunnel never gets in the way of the stop
    return 0


def _plan_uploads(config, data):
    """(local file, fixed remote path, name given to `unsloth train`) for the config and each dataset.
    Nothing else is ever read or sent."""
    config = Path(config).expanduser()
    if config.suffix.lower() not in CONFIG_TYPES or not config.is_file():
        raise UnslothError(f"{config} is not a YAML or JSON config file.")
    name = "config" + config.suffix.lower()
    uploads = [(config, f"{WORK}/run/{name}", name)]
    for index, item in enumerate(data or []):
        file = Path(item).expanduser()
        if not file.is_file() or not DATA_TYPE.fullmatch(file.suffix):
            raise UnslothError(f"{file} is not a dataset file.")
        name = f"ukiyo-{index}{file.suffix.lower()}"
        uploads.append((file, f"{DATA_UPLOADS}/{name}", name))
    return uploads


def train(console, api, *, config, data, gpu, count, cap, results, hf_token_from_env=False, make_remote=ssh.Remote):
    """Rent, install, run `unsloth train` with the config, copy the result home, end the rental. Returns the exit code."""
    uploads = _plan_uploads(config, data)                   # checked before anything is rented
    token = ""
    if hf_token_from_env:
        token = os.environ.get("HF_TOKEN", "")
        if not HF_TOKEN.fullmatch(token):
            raise UnslothError("HF_TOKEN is not set to a Hugging Face token in this terminal.")
    rental, remote, _ = launch.bring_up(console, api, NAME, gpu=gpu, count=count, cap=cap, make_remote=make_remote)
    code = 1
    try:
        install(console, remote)
        for source, target, _ in uploads:
            remote.send_file(source, target)
        console.say("Training. The log follows; Ctrl-C ends the session.")
        code = remote.stream(_shell(_script("train.sh"), *[name for _, _, name in uploads]), stdin=token + "\n",
                             hide=(token,), on_line=lambda line: console.say("  " + line))
        if code == 0:
            try:
                copy_home(console, remote, (RUN_OUTPUTS,), results, ask=False)
            except (ssh.RemoteError, OSError) as error:
                console.say("The results were not copied: " + (getattr(error, "message", None) or str(error)))
                code = 1
        else:
            console.say(f"Training ended with an error (exit code {code}). Nothing was copied.")
    except KeyboardInterrupt:
        console.say("")
        console.say("Interrupted.")
        code = 130
    finally:
        launch.finish(console, rental)
    return code


def stop(console, api):
    """End the session this computer started, if there is one."""
    from .core.rental import Rental
    rental = Rental(api, NAME, sleep=console.sleep)
    if not rental.load():
        console.say("No GPU session was started from this computer.")
        return 0
    launch.finish(console, rental)
    return 0
