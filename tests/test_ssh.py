import io
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import FAKE_PRIVATE_KEY

from ukiyo_unsloth.core import ssh

ACCESS = {"host": "203.0.113.7", "port": 2222, "username": "root", "privateKey": FAKE_PRIVATE_KEY, "deploymentId": "dep-1"}


class SshTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"HOME": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)

    def test_bad_access_is_refused_before_any_process(self):
        for change in ({"host": "-oProxyCommand=x"}, {"host": "a b"}, {"username": "root;id"}, {"port": 0},
                       {"port": "22"}, {"port": True}, {"privateKey": "nope"}, {"deploymentId": "a/b"}):
            with self.assertRaises(ssh.RemoteError), mock.patch("subprocess.run") as run:
                ssh.Remote({**ACCESS, **change})
            run.assert_not_called()

    def test_remote_paths_are_plain_and_absolute(self):
        self.assertEqual(ssh.remote_path("/root/ukiyo-unsloth/run/data/0.jsonl"), "/root/ukiyo-unsloth/run/data/0.jsonl")
        for bad in ("relative", "/root/../etc", "/root/a b", "/root/$(id)", "/root/a;b", "/root/a'b", ""):
            with self.assertRaises(ssh.RemoteError):
                ssh.remote_path(bad)

    def test_options_pin_the_host_per_deployment_and_use_only_our_key(self):
        options = ssh.ssh_options(ACCESS, "/k")
        joined = " ".join(options)
        for needed in ("BatchMode=yes", "IdentitiesOnly=yes", "StrictHostKeyChecking=accept-new",
                       "HostKeyAlias=ukiyo-dep-1", "-F /dev/null", "-p 2222"):
            self.assertIn(needed, joined)

    def test_run_quotes_arguments_sends_stdin_and_removes_the_key(self):
        seen = {}
        def fake_run(args, **kwargs):
            key = Path(args[args.index("-i") + 1])
            seen.update(args=args, key=key, key_text=key.read_text(), mode=oct(key.stat().st_mode & 0o777), input=kwargs["input"])
            return mock.Mock(returncode=0, stdout=("ok " + FAKE_PRIVATE_KEY).encode(), stderr=b"")
        with mock.patch("subprocess.run", fake_run):
            code, out, _ = ssh.Remote(ACCESS).run(["sh", "-c", "echo it's", "x y"], stdin="secret\n")
        self.assertEqual(code, 0)
        self.assertEqual(seen["args"][-1], "'sh' '-c' 'echo it'\\''s' 'x y'")
        self.assertEqual(seen["args"][-2], "root@203.0.113.7")
        self.assertEqual(seen["input"], b"secret\n")
        self.assertEqual((seen["key_text"], seen["mode"]), (FAKE_PRIVATE_KEY, "0o600"))
        self.assertFalse(seen["key"].exists())
        self.assertNotIn("PRIVATE KEY", out)
        self.assertEqual([p.name for p in (Path(self.tmp.name) / ".ukiyo").iterdir()], ["known_hosts"])

    def test_repr_hides_the_key(self):
        self.assertNotIn("PRIVATE KEY", repr(ssh.Remote(ACCESS)))

    def test_download_keeps_only_plain_files_inside_the_folder(self):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            def add(name, kind=tarfile.REGTYPE, link=""):
                info = tarfile.TarInfo(name)
                info.type, info.linkname, info.size = kind, link, (4 if kind == tarfile.REGTYPE else 0)
                archive.addfile(info, io.BytesIO(b"data") if kind == tarfile.REGTYPE else None)
            add("./adapter/model.bin"); add("../escape.txt"); add("/abs.txt")
            add("./link", tarfile.SYMTYPE, "/etc/passwd"); add("./hard", tarfile.LNKTYPE, "adapter/model.bin")
        buffer.seek(0)
        with tarfile.open(fileobj=buffer, mode="r|") as archive:
            names = [member.name for member in ssh.safe_members(archive)]
        self.assertEqual(names, ["./adapter/model.bin"])


if __name__ == "__main__":
    unittest.main()
