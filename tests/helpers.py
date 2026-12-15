"""Shared test pieces: the fake Ukiyo API on a background thread, a scripted console, a recording remote."""
import asyncio
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from fake_ukiyo import FAKE_PRIVATE_KEY, FakeUkiyo

from ukiyo_unsloth.core import creds


class FakeServer:
    def __init__(self):
        self.fake = FakeUkiyo()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.url = asyncio.run_coroutine_threadsafe(self.fake.start(), self.loop).result(10)

    def close(self):
        asyncio.run_coroutine_threadsafe(self.fake.stop(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        self.loop.close()


class ScriptedConsole:
    """Answers come from a list; sleeping moves the fake clock; `interrupt_after` sleeps raise Ctrl-C once."""
    def __init__(self, fake, answers=(), interactive=True, interrupt_after=None):
        self.fake, self.answers, self.interactive = fake, list(answers), interactive
        self.said, self.asked, self.opened, self.sleeps = [], [], [], 0
        self.interrupt_after = interrupt_after

    def say(self, text=""):
        self.said.append(text)

    def ask(self, prompt):
        self.asked.append(prompt)
        return self.answers.pop(0) if self.answers else ""

    def confirm(self, prompt, default=True):
        answer = self.ask(prompt).lower()
        return default if not answer else answer in ("y", "yes")

    def open(self, url):
        self.opened.append(url)
        return True

    def sleep(self, seconds):
        self.sleeps += 1
        self.fake.advance(seconds)
        if self.interrupt_after is not None and self.sleeps >= self.interrupt_after:
            self.interrupt_after = None
            raise KeyboardInterrupt

    @property
    def text(self):
        return "\n".join(self.said)


class FakeTunnel:
    def __init__(self, port=45678):
        self.port, self.url, self.closed, self.up = port, f"http://127.0.0.1:{port}", False, True

    def alive(self):
        return self.up and not self.closed

    def close(self):
        self.closed = True


class FakeRemote:
    """Stands in for ssh.Remote. Records every call in order; nothing leaves the test."""
    def __init__(self, access, log, *, codes=None, sizes=None, fail_fetch=False, lines=None, on_stream=None):
        self.access, self.log = access, log
        self.codes, self.sizes, self.fail_fetch = dict(codes or {}), dict(sizes or {}), fail_fetch
        self.lines, self.on_stream = dict(lines or {}), on_stream
        self.tunnels = []

    def _kind(self, argv):
        script = argv[2]
        return "install" if "install.sh" in script else "studio" if "unsloth\" studio" in script else "train" if " train " in script else "other"

    def stream(self, argv, *, stdin=None, on_line=print, hide=()):
        kind = self._kind(argv)
        self.log.append(("stream", kind, list(argv), stdin, tuple(hide)))
        if self.on_stream:
            self.on_stream(kind)
        for line in self.lines.get(kind, ["studio-ready"] if kind == "studio" else []):
            for secret in hide:
                if secret:
                    line = line.replace(secret, "[hidden]")
            on_line(line)
        return self.codes.get(kind, 0)

    def send_file(self, source, target):
        self.log.append(("send", str(source), target))

    def size_of(self, folder):
        self.log.append(("size", folder))
        return self.sizes.get(folder)

    def fetch_folder(self, folder, destination):
        self.log.append(("fetch", folder, str(destination)))
        if self.fail_fetch:
            from ukiyo_unsloth.core.ssh import RemoteError
            raise RemoteError("DOWNLOAD_FAILED", "Could not copy the results from the GPU: broken pipe")
        Path(destination).mkdir(parents=True)
        (Path(destination) / "adapter_model.safetensors").write_bytes(b"weights")
        return Path(destination)

    def tunnel(self, remote_port, *, local_port=None, wait_seconds=30):
        tunnel = FakeTunnel(local_port or 45678)
        self.tunnels.append(tunnel)
        self.log.append(("tunnel", remote_port))
        return tunnel


class Base(unittest.TestCase):
    """A temp home, the fake API, and an account with a login file."""
    balance = 500

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = FakeServer()
        self.addCleanup(self.server.close)
        self.fake = self.server.fake
        env = mock.patch.dict(os.environ, {"HOME": self.tmp.name, "UKIYO_API_URL": self.server.url})
        env.start()
        self.addCleanup(env.stop)
        self.work = Path(self.tmp.name) / "work"
        self.work.mkdir()
        self.log, self.remotes, self.remote_options = [], [], {}

    def login(self, balance=None):
        self.account = self.fake.add_account(balance_minor=self.balance if balance is None else balance)
        creds.save_new(creds.Credential(self.server.url, self.account["token"], self.account["keyId"]))
        return self.account

    def make_remote(self, access):
        remote = FakeRemote(access, self.log, **self.remote_options)
        self.remotes.append(remote)
        return remote

    def session_file(self):
        return Path(self.tmp.name) / ".ukiyo" / "unsloth-session.json"

    def statuses(self):
        return [self.fake._view(r)["status"] for r in self.fake.rentals.values()]

    def calls(self, kind):
        return [entry for entry in self.log if entry[0] == kind]


__all__ = ["Base", "FAKE_PRIVATE_KEY", "FakeRemote", "FakeServer", "ScriptedConsole"]
