#!/usr/bin/env python3
"""The release scripts, with no network. Run with:

    python3 tests/test_release.py

package.py gets real tarballs of stub files. images.sh and upload.sh get fake
docker and gh programs that keep their state in a folder.
"""

import io
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts", "release")
sys.path.insert(0, SCRIPTS)

import package  # noqa: E402

V = "1.2.3"


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def read(path):
    with open(path) as f:
        return f.read()


def make_archive(path, target, files=None, mode=0o755, top=None):
    top = top or package.archive_name(V, target)[: -len(".tar.gz")]
    files = package.TARGETS[target] if files is None else files
    with tarfile.open(path, "w:gz") as tar:
        for f in sorted(files):
            data = b"x" * 10
            info = tarfile.TarInfo(f"{top}/{f}")
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))


def make_dist(d, sums=True):
    for t in package.TARGETS:
        make_archive(os.path.join(d, package.archive_name(V, t)), t)
    with open(os.path.join(d, f"mentatd-{V}-py3-none-any.whl"), "wb") as f:
        f.write(b"wheel")
    if sums:
        names = sorted(n for n in os.listdir(d))
        with open(os.path.join(d, "SHA256SUMS"), "w") as f:
            for n in names:
                f.write(f"{package.sha256(os.path.join(d, n))}  {n}\n")


class Package(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_complete_dist_passes(self):
        make_dist(self.d)
        package.check_dist(self.d, V)

    def test_dist_without_checksum_entry_fails(self):
        make_dist(self.d)
        p = os.path.join(self.d, "SHA256SUMS")
        lines = read(p).splitlines(True)
        write(p, "".join(l for l in lines if "windows" not in l))
        with self.assertRaises(SystemExit):
            package.check_dist(self.d, V)

    def test_dist_with_changed_bytes_fails(self):
        make_dist(self.d)
        with open(os.path.join(self.d, f"mentatd-{V}-py3-none-any.whl"), "wb") as f:
            f.write(b"other")
        with self.assertRaises(SystemExit):
            package.check_dist(self.d, V)

    def test_missing_target_archive_fails(self):
        make_dist(self.d)
        os.remove(os.path.join(self.d, package.archive_name(V, "darwin_arm64")))
        with self.assertRaises(SystemExit):
            package.check_dist(self.d, V)

    def test_windows_archive_with_a_dll_fails(self):
        p = os.path.join(self.d, "w.tar.gz")
        make_archive(p, "windows_amd64", package.WINDOWS_FILES | {"vcruntime140.dll"})
        with self.assertRaises(SystemExit):
            package.check_archive(p, V, "windows_amd64")

    def test_windows_archive_without_serve_fails(self):
        p = os.path.join(self.d, "w.tar.gz")
        make_archive(p, "windows_amd64", {"mentatd.exe", "README.md"})
        with self.assertRaises(SystemExit):
            package.check_archive(p, V, "windows_amd64")

    def test_unix_binary_must_be_executable(self):
        p = os.path.join(self.d, "l.tar.gz")
        make_archive(p, "linux_amd64", mode=0o644)
        with self.assertRaises(SystemExit):
            package.check_archive(p, V, "linux_amd64")

    def test_archive_folder_must_match_version(self):
        p = os.path.join(self.d, "l.tar.gz")
        make_archive(p, "linux_arm64", top="mentat_9.9.9_linux_arm64")
        with self.assertRaises(SystemExit):
            package.check_archive(p, V, "linux_arm64")

    def test_crt_dlls_are_found_and_system_dlls_are_not(self):
        ok = b"\0KERNEL32.dll\0api-ms-win-core-synch-l1-2-0.dll\0bcrypt.dll\0"
        self.assertEqual(package.forbidden_dlls(ok), [])
        bad = ok + b"VCRUNTIME140.dll\0api-ms-win-crt-runtime-l1-1-0.dll\0"
        self.assertEqual(
            package.forbidden_dlls(bad),
            ["VCRUNTIME140.dll", "api-ms-win-crt-runtime-l1-1-0.dll"],
        )

    def test_elf_interpreter_detection(self):
        def elf(ptype):
            h = bytearray(0x40 + 56)
            h[:6] = b"\x7fELF\x02\x01"
            struct.pack_into("<Q", h, 0x20, 0x40)
            struct.pack_into("<HH", h, 0x36, 56, 1)
            struct.pack_into("<I", h, 0x40, ptype)
            return bytes(h)

        self.assertTrue(package.elf_has_interpreter(elf(3)))
        self.assertFalse(package.elf_has_interpreter(elf(1)))


FAKE_DOCKER = r"""#!/bin/bash
# docker buildx imagetools inspect [--raw] REF | create -t DST SRC...
state=$FAKE_STATE
key() { echo "$state/$(echo "$1" | tr '/:@' '___')"; }
echo "docker $*" >> "$state/calls"
[ "$1 $2" = "buildx imagetools" ] || exit 2
shift 2
if [ "$1" = inspect ]; then
  shift
  raw=false; [ "$1" = --raw ] && { raw=true; shift; }
  [ -f "$(key "$1")" ] || exit 1
  if $raw; then cat "$(key "$1")"; else
    printf 'Name: %s\n  Platform:    linux/amd64\n  Platform:    linux/arm64\n' "$1"
  fi
elif [ "$1" = create ]; then
  dst=$3; shift 3
  for s in "$@"; do if [ -f "$(key "$s")" ]; then cat "$(key "$s")"; else echo "${s#*@}"; fi; done > "$(key "$dst")"
fi
"""

FAKE_GH = r"""#!/bin/bash
# gh release view TAG --json assets --jq ... | download TAG --pattern N --dir D | upload TAG FILE
state=$FAKE_STATE
echo "gh $*" >> "$state/calls"
case "$2" in
  view) ls "$state/assets" ;;
  download) cp "$state/assets/$5" "$7/$5" ;;
  upload) cp "$4" "$state/assets/" ;;
esac
"""


class Scripts(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.t = self._tmp.name
        self.bin = os.path.join(self.t, "bin")
        self.state = os.path.join(self.t, "state")
        os.makedirs(self.bin)
        os.makedirs(os.path.join(self.state, "assets"))
        for name, body in (("docker", FAKE_DOCKER), ("gh", FAKE_GH)):
            p = os.path.join(self.bin, name)
            write(p, body)
            os.chmod(p, 0o755)
        self.env = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "FAKE_STATE": self.state}

    def tearDown(self):
        self._tmp.cleanup()

    def run_script(self, name, *args):
        return subprocess.run(
            [os.path.join(SCRIPTS, name), *args], env=self.env, capture_output=True, text=True
        )

    def calls(self):
        p = os.path.join(self.state, "calls")
        return read(p) if os.path.exists(p) else ""

    def image(self, ref, raw):
        write(os.path.join(self.state, ref.replace("/", "_").replace(":", "_").replace("@", "_")), raw + "\n")

    def test_join_creates_a_missing_tag(self):
        r = self.run_script("images.sh", "join", "r/i:1", "r/i@sha256:aa", "r/i@sha256:bb")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("create -t r/i:1", self.calls())

    def test_join_leaves_a_matching_tag_alone(self):
        self.image("r/i:1", "sha256:aa\nsha256:bb")
        r = self.run_script("images.sh", "join", "r/i:1", "r/i@sha256:aa", "r/i@sha256:bb")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("create", self.calls())

    def test_join_refuses_a_tag_built_from_other_images(self):
        self.image("r/i:1", "sha256:aa\nsha256:cc")
        r = self.run_script("images.sh", "join", "r/i:1", "r/i@sha256:aa", "r/i@sha256:bb")
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("create", self.calls())

    def test_copy_refuses_a_different_existing_tag(self):
        self.image("r/i:1", "sha256:aa")
        self.image("h/i:1", "sha256:zz")
        r = self.run_script("images.sh", "copy", "h/i:1", "r/i:1")
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("create", self.calls())

    def test_copy_accepts_an_identical_tag_and_creates_a_missing_one(self):
        self.image("r/i:1", "sha256:aa")
        self.image("h/i:1", "sha256:aa")
        self.assertEqual(self.run_script("images.sh", "copy", "h/i:1", "r/i:1").returncode, 0)
        self.assertNotIn("create", self.calls())
        self.assertEqual(self.run_script("images.sh", "copy", "h/j:1", "r/i:1").returncode, 0)
        self.assertIn("create -t h/j:1", self.calls())

    def test_upload_attaches_new_files_and_skips_identical_ones(self):
        d = os.path.join(self.t, "dist")
        os.makedirs(d)
        for n, b in (("a", "1"), ("b", "2")):
            write(os.path.join(d, n), b)
        write(os.path.join(self.state, "assets", "a"), "1")
        r = self.run_script("upload.sh", "v1", d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("upload v1 " + os.path.join(d, "b"), self.calls())
        self.assertNotIn("upload v1 " + os.path.join(d, "a"), self.calls())

    def test_upload_refuses_to_replace_different_bytes(self):
        d = os.path.join(self.t, "dist")
        os.makedirs(d)
        write(os.path.join(d, "a"), "new")
        write(os.path.join(self.state, "assets", "a"), "old")
        r = self.run_script("upload.sh", "v1", d)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(read(os.path.join(self.state, "assets", "a")), "old")


if __name__ == "__main__":
    unittest.main()
