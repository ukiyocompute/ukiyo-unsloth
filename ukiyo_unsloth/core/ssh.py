"""SSH to the rented machine: run a script, copy files in and out, forward one port.

Ported from the Ukiyo ComfyUI extension (itself a port of the Ukiyo CLI): same
validation and options, and the key lives in a private temp file only while ssh
needs it. Text from the customer never goes on a remote command line; scripts
and data go on standard input.
"""
import contextlib
import os
import re
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path

from . import creds

HOST_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9.:-]*$")
USER_PATTERN = re.compile(r"^[a-zA-Z0-9_][a-zA-Z0-9_-]*$")
ID_PATTERN = re.compile(r"^[a-zA-Z0-9-]+$")
REMOTE_PATH_PATTERN = re.compile(r"^/[A-Za-z0-9_./-]+$")
# Python's own member check as a second guard, where this Python has it.
_EXTRACT = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}


class RemoteError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


def validate_access(access):
    """Refuse a bad host, port, user, key or id before any process starts."""
    port = access.get("port")
    if (not isinstance(access.get("host"), str) or not HOST_PATTERN.fullmatch(access["host"])
            or not isinstance(access.get("username"), str) or not USER_PATTERN.fullmatch(access["username"])
            or not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535
            or not isinstance(access.get("privateKey"), str) or "PRIVATE KEY" not in access["privateKey"]
            or not isinstance(access.get("deploymentId"), str) or not ID_PATTERN.fullmatch(access["deploymentId"])):
        raise RemoteError("INVALID_SSH", "Invalid SSH connection.")


def remote_path(value):
    """Remote paths are fixed by this tool; anything else is refused."""
    if not isinstance(value, str) or not REMOTE_PATH_PATTERN.fullmatch(value) or ".." in value.split("/"):
        raise RemoteError("INVALID_PATH", "Invalid path on the GPU.")
    return value


def _known_hosts():
    creds.ensure_directory()
    file = creds.directory() / "known_hosts"
    try:
        os.close(creds.open_private(file, os.O_RDWR, create=True))
    except FileExistsError:
        os.close(creds.open_private(file, os.O_RDWR))
    return file


def ssh_options(access, key_file):
    known_hosts = str(_known_hosts()).replace("\\", "\\\\").replace('"', '\\"')
    return ["-F", "/dev/null", "-T", "-i", str(key_file), "-p", str(access["port"]),
            "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=15",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"HostKeyAlias=ukiyo-{access['deploymentId']}",
            "-o", f'UserKnownHostsFile="{known_hosts}"']


@contextlib.contextmanager
def _key_file(access):
    """A private temp key file in ~/.ukiyo that is always removed."""
    validate_access(access)
    creds.ensure_directory()
    folder = Path(tempfile.mkdtemp(prefix="ssh-", dir=creds.directory()))
    file = folder / "identity"
    try:
        fd = creds.open_private(file, os.O_WRONLY, create=True)
        try:
            creds.write_all(fd, access["privateKey"].encode())
        finally:
            os.close(fd)
        yield file
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(file)
        os.rmdir(folder)


def _quote(argument):
    return "'" + argument.replace("'", "'\\''") + "'"


def _environment():
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def safe_members(archive):
    """Only plain files and folders that stay inside the target folder are taken out of a download."""
    for member in archive:
        name = member.name
        if (member.isfile() or member.isdir()) and not name.startswith("/") and ".." not in Path(name).parts:
            member.mode = 0o755 if member.isdir() else 0o644
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            yield member


class Tunnel:
    def __init__(self, process, port):
        self.process, self.port = process, port
        self.url = f"http://127.0.0.1:{port}"

    def alive(self):
        return self.process.poll() is None

    def close(self):
        try:
            if self.alive():
                self.process.terminate()
                try:
                    self.process.wait(5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        except OSError:
            pass


class Remote:
    """The rented machine. `access` is the answer of the credentials route plus the deployment id."""

    def __init__(self, access):
        validate_access(access)
        self._access = access

    def __repr__(self):
        return f"Remote(host={self._access['host']!r}, port={self._access['port']}, key=<hidden>)"

    def _target(self):
        return f"{self._access['username']}@{self._access['host']}"

    def _clean(self, raw):
        """Output with the private key removed, whether it arrives whole or one line at a time."""
        text = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
        text = text.replace(self._access["privateKey"], "[redacted]")
        pieces = [piece.strip() for piece in self._access["privateKey"].splitlines()]
        for piece in pieces:
            if len(piece) >= 8:
                text = text.replace(piece, "[redacted]")
        return text

    @staticmethod
    def _command(argv):
        if not argv or any(not isinstance(a, str) or "\0" in a for a in argv):
            raise RemoteError("INVALID_SSH", "Invalid SSH command.")
        return " ".join(_quote(a) for a in argv)

    def run(self, argv, *, stdin=None, timeout=60):
        """Run a fixed command. Returns (exit_code, stdout, stderr)."""
        command = self._command(argv)
        with _key_file(self._access) as key:
            args = ["ssh", *ssh_options(self._access, key), self._target(), command]
            data = stdin.encode() if isinstance(stdin, str) else stdin
            try:
                done = subprocess.run(args, env=_environment(), input=data if data is not None else b"",
                                      capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                raise RemoteError("SSH_TIMEOUT", "The command on the GPU timed out.") from None
        return done.returncode, self._clean(done.stdout), self._clean(done.stderr)

    def stream(self, argv, *, stdin=None, on_line=print, hide=()):
        """Run a fixed command and hand each output line to on_line as it arrives. Returns the exit code.
        There is no time limit: an install or a training run takes as long as it takes."""
        command = self._command(argv)
        with _key_file(self._access) as key:
            args = ["ssh", *ssh_options(self._access, key), self._target(), command]
            process = subprocess.Popen(args, env=_environment(), stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                if stdin is not None:
                    process.stdin.write(stdin.encode() if isinstance(stdin, str) else stdin)
                process.stdin.close()
                for raw in process.stdout:
                    line = self._clean(raw).rstrip("\r\n")
                    for secret in hide:
                        if secret:
                            line = line.replace(secret, "[hidden]")
                    on_line(line)
                return process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                for pipe in (process.stdin, process.stdout):
                    if pipe and not pipe.closed:
                        pipe.close()

    def send_file(self, source, target):
        """Copy one local file to a fixed path on the GPU. Written under a temporary name, then renamed."""
        target = remote_path(target)
        script = 'set -eu\nmkdir -p "$(dirname "$1")"\ncat > "$1.part"\nmv "$1.part" "$1"\n'
        command = self._command(["sh", "-c", script, "sh", target])
        with _key_file(self._access) as key, open(source, "rb") as handle:
            args = ["ssh", *ssh_options(self._access, key), self._target(), command]
            done = subprocess.run(args, env=_environment(), stdin=handle, capture_output=True)
        if done.returncode != 0:
            raise RemoteError("UPLOAD_FAILED", "Could not copy a file to the GPU: " + self._clean(done.stderr).strip()[-300:])

    def size_of(self, folder):
        """Bytes under a folder on the GPU, or None when it does not exist."""
        code, out, _ = self.run(["sh", "-c", '[ -d "$1" ] && du -sb "$1" | cut -f1', "sh", remote_path(folder)])
        text = out.strip()
        return int(text) if code == 0 and text.isdigit() else None

    def fetch_folder(self, folder, destination):
        """Copy a folder from the GPU into a new local folder. Links and paths that point outside are left out."""
        folder = remote_path(folder)
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        command = self._command(["tar", "-C", folder, "-cf", "-", "."])
        with _key_file(self._access) as key:
            args = ["ssh", *ssh_options(self._access, key), self._target(), command]
            process = subprocess.Popen(args, env=_environment(), stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            errors = []
            reader = threading.Thread(target=lambda: errors.append(process.stderr.read()), daemon=True)
            reader.start()
            try:
                with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                    for member in safe_members(archive):
                        archive.extract(member, destination, set_attrs=False, **_EXTRACT)
            except tarfile.TarError:
                process.kill()
            code = process.wait()
            reader.join(5)
            process.stdout.close()
            process.stderr.close()
        if code != 0:
            raise RemoteError("DOWNLOAD_FAILED", "Could not copy the results from the GPU: "
                              + self._clean(b"".join(errors)).strip()[-300:])
        return destination

    def tunnel(self, remote_port, *, local_port=None, wait_seconds=30):
        """Forward a local loopback port to a loopback port on the GPU. The key file is removed once connected."""
        if not isinstance(remote_port, int) or not 1 <= remote_port <= 65535:
            raise RemoteError("INVALID_SSH", "Invalid port.")
        port = local_port or _free_port()
        with _key_file(self._access) as key:
            args = ["ssh", "-N", "-L", f"127.0.0.1:{port}:127.0.0.1:{remote_port}", "-o", "ExitOnForwardFailure=yes",
                    "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                    *ssh_options(self._access, key), self._target()]
            process = subprocess.Popen(args, env=_environment(), stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            tunnel = Tunnel(process, port)
            for _ in range(wait_seconds * 4):
                if not tunnel.alive():
                    raise RemoteError("TUNNEL_FAILED", "Could not open the connection to the GPU.")
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    return tunnel
                except OSError:
                    time.sleep(0.25)
            tunnel.close()
            raise RemoteError("TUNNEL_FAILED", "The connection to the GPU did not come up.")
