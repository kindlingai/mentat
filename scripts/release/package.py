#!/usr/bin/env python3
"""Release package checks, run on the archives that ship.

  package.py dist DIR VERSION
      DIR holds exactly the four archives, the shim wheel and a SHA256SUMS
      that covers them. Every archive holds the declared files and nothing
      else.
  package.py smoke ARCHIVE VERSION TARGET
      Unpacks ARCHIVE on a machine of TARGET's kind, checks that the
      binaries link to nothing the platform lacks, then runs the daemon and
      the router from the unpacked folder and waits until the router sees
      the daemon.

TARGET is linux_amd64, linux_arm64, darwin_arm64 or windows_amd64.
"""

import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

UNIX_FILES = {
    "mentatd",
    "mentatd-serve",
    "mentat-claim",
    "mentatd-probe-machine",
    "README.md",
}
WINDOWS_FILES = {"mentatd.exe", "mentatd-serve.exe", "README.md"}
TARGETS = {
    "linux_amd64": UNIX_FILES,
    "linux_arm64": UNIX_FILES,
    "darwin_arm64": UNIX_FILES,
    "windows_amd64": WINDOWS_FILES,
}
# The static C runtime is linked in, so none of these may be imported.
FORBIDDEN_DLL = re.compile(
    rb"(vcruntime|msvcp|concrt|vcomp|ucrtbase|api-ms-win-crt-)[A-Za-z0-9_.-]*\.dll", re.I
)
DLL_NAME = re.compile(rb"[A-Za-z0-9_.-]+\.dll", re.I)


def archive_name(version, target):
    return f"mentat_{version}_{target}.tar.gz"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_archive(path, version, target):
    """Raise unless the archive holds the target's files under one folder."""
    top = archive_name(version, target)[: -len(".tar.gz")]
    want = {f"{top}/{f}" for f in TARGETS[target]}
    exe_needed = {f"{top}/{f}" for f in TARGETS[target] if f != "README.md"}
    seen = set()
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            if m.isdir() and m.name.rstrip("/") == top:
                continue
            if not m.isfile() or m.name not in want:
                raise SystemExit(f"{path}: unexpected member {m.name!r}")
            if m.name in seen:
                raise SystemExit(f"{path}: {m.name} appears twice")
            if m.size == 0:
                raise SystemExit(f"{path}: {m.name} is empty")
            if m.name in exe_needed and target != "windows_amd64" and not m.mode & 0o111:
                raise SystemExit(f"{path}: {m.name} is not executable")
            seen.add(m.name)
    if seen != want:
        raise SystemExit(f"{path}: missing {sorted(want - seen)}")


def check_dist(dist, version):
    names = sorted(os.listdir(dist))
    archives = [archive_name(version, t) for t in sorted(TARGETS)]
    wheels = [n for n in names if re.fullmatch(r"mentatd-.*-py3-none-any\.whl", n)]
    if len(wheels) != 1:
        raise SystemExit(f"want one shim wheel, found {wheels}")
    if not wheels[0].startswith(f"mentatd-{version}-"):
        raise SystemExit(f"{wheels[0]} is not version {version}")
    want = sorted(archives + wheels + ["SHA256SUMS"])
    if names != want:
        raise SystemExit(f"dist holds {names}, want {want}")
    sums = {}
    with open(os.path.join(dist, "SHA256SUMS")) as f:
        for line in f:
            digest, _, name = line.rstrip("\n").partition("  ")
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or name in sums:
                raise SystemExit(f"bad SHA256SUMS line: {line!r}")
            sums[name] = digest
    if sorted(sums) != sorted(archives + wheels):
        raise SystemExit(f"SHA256SUMS covers {sorted(sums)}")
    for name, digest in sums.items():
        if sha256(os.path.join(dist, name)) != digest:
            raise SystemExit(f"{name} does not match SHA256SUMS")
    for t in TARGETS:
        check_archive(os.path.join(dist, archive_name(version, t)), version, t)


def elf_has_interpreter(data):
    """True when an ELF64 little-endian file asks for a dynamic loader."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise SystemExit("not a 64-bit little-endian ELF file")
    phoff, = struct.unpack_from("<Q", data, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    return any(
        struct.unpack_from("<I", data, phoff + i * phentsize)[0] == 3  # PT_INTERP
        for i in range(phnum)
    )


def forbidden_dlls(data):
    return sorted({m.group(0).decode() for m in FORBIDDEN_DLL.finditer(data)})


def check_linkage(path, target):
    if target.startswith("linux"):
        with open(path, "rb") as f:
            if elf_has_interpreter(f.read()):
                raise SystemExit(f"{path} is not static")
    elif target.startswith("darwin"):
        out = subprocess.run(
            ["otool", "-L", path], check=True, capture_output=True, text=True
        ).stdout.splitlines()[1:]
        bad = [l.strip() for l in out if not l.strip().startswith(("/usr/lib/", "/System/"))]
        if bad:
            raise SystemExit(f"{path} links outside the system: {bad}")
    else:
        with open(path, "rb") as f:
            data = f.read()
        if data[:2] != b"MZ":
            raise SystemExit(f"{path} is not a Windows executable")
        bad = forbidden_dlls(data)
        if bad:
            raise SystemExit(f"{path} imports {bad}")
        print(f"{os.path.basename(path)} names", sorted({m.group(0).decode().lower() for m in DLL_NAME.finditer(data)}))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read().decode()


def wait_for(what, check, procs, seconds=60):
    deadline = time.time() + seconds
    while time.time() < deadline:
        for p in procs:
            if p.poll() is not None:
                raise SystemExit(f"{what}: a process exited with {p.returncode}")
        try:
            if check():
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.25)
    raise SystemExit(f"{what}: not ready after {seconds}s")


def run_version(cmd, want):
    got = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30).stdout.strip()
    print(" ".join(cmd), "->", got)
    if got != want:
        raise SystemExit(f"{' '.join(cmd)} printed {got!r}, want {want!r}")


def smoke(archive, version, target):
    check_archive(archive, version, target)
    win = target.startswith("windows")
    exe = ".exe" if win else ""
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive) as tar:
            # check_archive already refused links and paths outside the folder.
            tar.extractall(tmp, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        root = os.path.join(tmp, archive_name(version, target)[: -len(".tar.gz")])
        d, s = (os.path.join(root, n + exe) for n in ("mentatd", "mentatd-serve"))
        for name in sorted(TARGETS[target] - {"README.md", "mentatd-probe-machine"}):
            check_linkage(os.path.join(root, name), target)
        run_version([d, "--version"], f"mentatd {version}")
        run_version([s, "--version"], f"mentatd-serve {version}")
        if not win:
            run_version([os.path.join(root, "mentat-claim"), "--version"], f"mentat-claim {version}")
            # Dispatches to the sibling mentatd-serve.
            run_version([d, "serve", "--version"], f"mentatd-serve {version}")
            probe = subprocess.run(
                [os.path.join(root, "mentatd-probe-machine")],
                check=True, capture_output=True, text=True, timeout=30,
                env={**os.environ, "MENTAT_GPUS": "1"},
            ).stdout
            json.loads(probe)

        port, http, serve = free_port(), free_port(), free_port()
        env = {**os.environ, "MENTAT_ANNOUNCE_PORT": "0", "SERVE_PORT": str(serve),
               "MENTAT_DAEMONS": f"127.0.0.1:{http}"}
        procs = []
        try:
            with open(os.path.join(tmp, "daemon.log"), "w+") as dlog, \
                    open(os.path.join(tmp, "serve.log"), "w+") as slog:
                procs.append(subprocess.Popen(
                    [d, "daemon", "--node-ip", "127.0.0.1", "--port", str(port),
                     "--http-port", str(http)], env=env, stdout=dlog, stderr=dlog))
                wait_for("daemon /healthz", lambda: get(f"http://127.0.0.1:{http}/healthz") == "ok\n", procs)
                json.loads(get(f"http://127.0.0.1:{http}/status"))
                subprocess.run([d, "status", "--address", f"127.0.0.1:{port}", "--json"],
                               check=True, capture_output=True, timeout=30)
                procs.append(subprocess.Popen([s], env=env, stdout=slog, stderr=slog))
                wait_for("router /healthz", lambda: get(f"http://127.0.0.1:{serve}/healthz") != "", procs)
                wait_for(
                    "router sees the daemon",
                    lambda: json.loads(get(f"http://127.0.0.1:{serve}/status.json"))
                    ["daemons"][f"127.0.0.1:{http}"]["connected"],
                    procs,
                )
        except BaseException:
            for name in ("daemon.log", "serve.log"):
                print(f"--- {name}")
                print(open(os.path.join(tmp, name)).read())
            raise
        finally:
            for p in procs:
                p.kill()
                p.wait()
    print(f"{target} smoke passed")


def main(argv):
    if len(argv) == 4 and argv[1] == "dist":
        check_dist(argv[2], argv[3])
    elif len(argv) == 5 and argv[1] == "smoke" and argv[4] in TARGETS:
        smoke(argv[2], argv[3], argv[4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
