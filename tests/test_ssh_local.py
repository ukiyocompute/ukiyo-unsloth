"""The SSH layer end to end, with a stand-in `ssh` that runs the remote command on this computer."""
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import FAKE_PRIVATE_KEY

from ukiyo_unsloth.core import ssh

SHIM = """#!/bin/sh
# Stand-in for ssh in tests: the last argument is the remote command.
for last; do :; done
export COPYFILE_DISABLE=1   # macOS tar only: no ._ companion files (the real GPU runs Linux)
exec /bin/sh -c "$last"
"""


class LocalSshTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name).resolve()
        self.home, self.bin, self.far = root / "home", root / "bin", root / "gpu"
        for folder in (self.home, self.bin, self.far):
            folder.mkdir()
        shim = self.bin / "ssh"
        shim.write_text(SHIM)
        shim.chmod(0o755)
        env = mock.patch.dict(os.environ, {"HOME": str(self.home), "PATH": f"{self.bin}:/usr/bin:/bin"})
        env.start()
        self.addCleanup(env.stop)
        self.remote = ssh.Remote({"host": "gpu.test", "port": 22, "username": "root",
                                  "privateKey": FAKE_PRIVATE_KEY, "deploymentId": "dep-1"})

    def test_run_passes_arguments_exactly(self):
        code, out, _ = self.remote.run(["sh", "-c", 'printf "%s|" "$@"', "sh", "a b", "it's", "$(id)", "x;y"])
        self.assertEqual((code, out), (0, "a b|it's|$(id)|x;y|"))

    def test_stream_feeds_stdin_hides_secrets_and_returns_the_exit_code(self):
        lines = []
        code = self.remote.stream(["bash", "-c", 'IFS= read -r s; echo "got $s"; echo two; exit 7', "bash"],
                                  stdin="topsecret\n", on_line=lines.append, hide=("topsecret",))
        self.assertEqual((code, lines), (7, ["got [hidden]", "two"]))

    def test_a_private_key_printed_line_by_line_is_removed_from_streamed_output(self):
        lines = []
        self.remote.stream(["sh", "-c", "echo before; cat; echo after"], stdin=FAKE_PRIVATE_KEY, on_line=lines.append)
        joined = "\n".join(lines)
        self.assertEqual((lines[0], lines[-1]), ("before", "after"))
        for piece in ("PRIVATE KEY", "FAKEKEYFAKEKEYFAKEKEY"):
            self.assertNotIn(piece, joined)
        code, out, _ = self.remote.run(["cat"], stdin=FAKE_PRIVATE_KEY.replace("\n", "\r\n"))
        self.assertNotIn("FAKEKEY", out)

    def test_send_file_writes_the_exact_bytes(self):
        source = self.home / "local name with spaces.bin"
        source.write_bytes(os.urandom(300_000))
        target = f"{self.far}/run/data/0.bin"
        self.remote.send_file(source, target)
        self.assertEqual(Path(target).read_bytes(), source.read_bytes())
        self.assertEqual([p.name for p in Path(target).parent.iterdir()], ["0.bin"])       # no .part left

    def test_size_and_fetch_folder_leave_links_behind(self):
        outputs = self.far / "outputs"
        (outputs / "adapter").mkdir(parents=True)
        (outputs / "adapter" / "weights.bin").write_bytes(b"w" * 5000)
        (outputs / "log.txt").write_text("done\n")
        os.symlink("/etc/passwd", outputs / "sneaky")
        self.assertIsNone(self.remote.size_of(f"{self.far}/missing"))
        if os.uname().sysname == "Linux":
            self.assertGreaterEqual(self.remote.size_of(str(outputs)), 5000)
        destination = self.home / "results" / "run1"
        (self.home / "results").mkdir()
        self.remote.fetch_folder(str(outputs), destination)
        found = sorted(str(p.relative_to(destination)) for p in destination.rglob("*"))
        self.assertEqual(found, ["adapter", "adapter/weights.bin", "log.txt"])
        self.assertEqual((destination / "adapter" / "weights.bin").read_bytes(), b"w" * 5000)

    def test_fetch_refuses_to_overwrite_an_existing_folder(self):
        (self.far / "outputs").mkdir()
        (self.home / "taken").mkdir()
        with self.assertRaises(FileExistsError):
            self.remote.fetch_folder(f"{self.far}/outputs", self.home / "taken")

    def test_fetch_of_a_missing_folder_is_an_error(self):
        with self.assertRaises(ssh.RemoteError):
            self.remote.fetch_folder(f"{self.far}/missing", self.home / "new")

    def test_no_key_file_is_left_behind(self):
        self.remote.run(["true"])
        self.remote.stream(["true"], on_line=lambda line: None)
        self.assertEqual(sorted(p.name for p in (self.home / ".ukiyo").iterdir()), ["known_hosts"])
        self.assertEqual(stat.S_IMODE((self.home / ".ukiyo").stat().st_mode), 0o700)


if __name__ == "__main__":
    unittest.main()
