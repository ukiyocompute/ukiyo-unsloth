"""ukiyo-unsloth: fine-tune with Unsloth on a rented Ukiyo GPU."""
import argparse
import signal
import sys

from . import __version__, unsloth
from .core import account, launch, ssh
from .core.api import ApiError
from .core.console import Console
from .core.rental import RentalError

DOCS = "https://docs.u-kiyo.ai/guides/unsloth"


def parser():
    top = argparse.ArgumentParser(prog="ukiyo-unsloth", description=__doc__, epilog="Guide: " + DOCS)
    top.add_argument("--version", action="version", version="ukiyo-unsloth " + __version__)
    commands = top.add_subparsers(dest="command", required=True, metavar="command")

    setup = commands.add_parser("setup", help="create a Ukiyo account on this computer and add funds")
    setup.add_argument("--accept-terms", metavar="VERSION", help="accept this Terms version without being asked")
    setup.add_argument("--limit", metavar="USD", help="lifetime spending limit for this login, at least 5.00")
    setup.add_argument("--add", metavar="USD", help="amount to add by card, at least 5.00")
    setup.add_argument("--no-funds", action="store_true", help="do not offer to add funds")

    def session(command):
        command.add_argument("--gpu", default="RTX 4090", help='GPU to rent (default: "RTX 4090")')
        command.add_argument("--count", type=int, default=1, help="number of GPUs (default: 1)")
        command.add_argument("--cap", metavar="USD", help="the most this session may cost; asked when left out")
        command.add_argument("--results", default="unsloth-results", metavar="FOLDER",
                             help="local folder for copied results (default: ./unsloth-results)")

    studio = commands.add_parser("studio", help="open Unsloth Studio in your browser, running on a rented GPU")
    session(studio)

    train = commands.add_parser("train", help="run `unsloth train` with a config file on a rented GPU")
    train.add_argument("config", help="YAML or JSON config file for `unsloth train`")
    train.add_argument("--data", action="append", metavar="FILE", help="a local dataset file to upload (repeatable)")
    train.add_argument("--hf-token-from-env", action="store_true",
                       help="pass HF_TOKEN from this terminal to the GPU for gated models")
    session(train)

    commands.add_parser("stop", help="end the GPU session started from this computer")
    return top


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None, console=None, make_remote=ssh.Remote):
    args = parser().parse_args(argv)
    console = console or Console()
    # Closing the terminal or a kill ends the session the same way Ctrl-C does.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), _interrupt)
            except ValueError:
                pass                                        # not the main thread (tests)
    try:
        if args.command == "setup":
            account.setup(console, accept_terms=args.accept_terms, limit=args.limit, add=args.add,
                          skip_funds=args.no_funds)
            console.say('Next: ukiyo-unsloth studio --gpu "RTX 4090" --cap <dollars>')
            return 0
        if args.command == "stop":
            api = account.connect()
            if api is None:
                console.say("No Ukiyo account on this computer.")
                return 0
            return unsloth.stop(console, api)
        api = account.ensure(console)
        if args.command == "studio":
            return unsloth.studio(console, api, gpu=args.gpu, count=args.count, cap=args.cap, results=args.results,
                                  make_remote=make_remote)
        return unsloth.train(console, api, config=args.config, data=args.data, gpu=args.gpu, count=args.count,
                             cap=args.cap, results=args.results, hf_token_from_env=args.hf_token_from_env,
                             make_remote=make_remote)
    except KeyboardInterrupt:
        console.say("Stopped.")
        return 130
    except (launch.LaunchError, account.SetupError, unsloth.UnslothError, RentalError, ssh.RemoteError,
            ApiError, PermissionError, ValueError) as error:
        console.say("Error: " + (getattr(error, "message", None) or str(error)))
        return 1


if __name__ == "__main__":
    sys.exit(main())
