# SPDX-License-Identifier: Apache-2.0
"""The driver's file operations in an output directory that programs can write.

The driver is not confined: a symbolic link a program planted where the driver writes would carry the write out of the
sandbox (seen with ``Path.touch()`` of the drained marker: it created a file and
changed a time stamp outside it), a FIFO where it reads would block it, and a link at a program's GLB would hand the
reader another file -- a reference mesh, say.  So every file the driver opens below an output directory is opened
with O_NOFOLLOW and O_NONBLOCK and must be a regular file; directories are checked component by component (a symbolic
link in the middle of a path is refused as well); a result file must be a regular file with one link.

    open_regular(path, flags, mode)    an fd on a regular file (O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC added), else UnsafePath
    read_text(path, limit)             the text of a regular file (its last `limit` bytes when given)
    read_from(path, pos, limit)        bytes from offset `pos` (the status files are read incrementally)
    append_line(path, line)            one line appended (the file is created when missing)
    write_text(path, text)             replaced atomically (a temporary file beside it, then rename)
    touch(path)                        created when missing; its time stamps are never set
    regular_file(path, root)           None when `path` is a regular file with one link below `root`, else why not
    real_dirs(root, path)              every directory from `root` down to `path` exists and is a real directory
                                       (missing ones are made); UnsafePath for a link or a file in the way
    fresh_dir(path)                    whatever is at `path` removed (a link itself, never what it points to), then an
                                       empty directory made

Standard library only.
"""
from __future__ import annotations

import errno
import os
import shutil
import stat

_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


class UnsafePath(OSError):
    """A path in an output directory is not what the driver made there (a link, a FIFO, a directory ...)."""


def open_regular(path, flags=os.O_RDONLY, mode=0o644) -> int:
    """os.open with O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC; the result must be a regular file (UnsafePath otherwise)"""
    try:
        fd = os.open(path, flags | _FLAGS, mode)
    except OSError as e:
        if e.errno == errno.ELOOP:                 # the last component is a symbolic link
            raise UnsafePath(e.errno, f"a symbolic link where a file was expected: {path}") from None
        raise
    try:
        st = os.fstat(fd)
    except OSError:
        os.close(fd)
        raise
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise UnsafePath(errno.EISDIR, f"not a regular file: {path}")
    return fd


def read_text(path, limit=None) -> str:
    """the text of a regular file (utf-8, errors replaced); with `limit` its last `limit` bytes"""
    fd = open_regular(path)
    try:
        if limit is not None:
            size = os.fstat(fd).st_size
            if size > limit:
                os.lseek(fd, size - limit, os.SEEK_SET)
        chunks = []
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            chunks.append(b)
            if limit is not None and sum(map(len, chunks)) >= limit:
                break
        return b"".join(chunks).decode("utf-8", "replace")
    finally:
        os.close(fd)


def read_from(path, pos, limit=64 << 20) -> bytes:
    """at most `limit` bytes of a regular file from offset `pos` (b'' when there is nothing new)"""
    fd = open_regular(path)
    try:
        os.lseek(fd, pos, os.SEEK_SET)
        out = []
        n = 0
        while n < limit:
            b = os.read(fd, min(1 << 20, limit - n))
            if not b:
                break
            out.append(b)
            n += len(b)
        return b"".join(out)
    finally:
        os.close(fd)


def append_line(path, line) -> None:
    """`line` + newline appended to a regular file (created when missing), in one write"""
    fd = open_regular(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    try:
        os.write(fd, (line.rstrip("\n") + "\n").encode("utf-8"))
    finally:
        os.close(fd)


def write_text(path, text) -> None:
    """`text` replaces the file at `path` (atomically: a new temporary file beside it, then rename -- a link at `path`
    is replaced, never followed)"""
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    fd = open_regular(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        data = text.encode("utf-8")
        while data:
            n = os.write(fd, data)
            data = data[n:]
    finally:
        os.close(fd)
    os.replace(tmp, path)


def touch(path) -> None:
    """create `path` as an empty regular file when it is missing (no time stamp is set: Path.touch() follows links)"""
    os.close(open_regular(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT))


def regular_file(path, root=None):
    """None when `path` is a regular file with exactly one link (and, with `root`, its real path is below root's),
    else the reason"""
    try:
        st = os.lstat(path)
    except OSError as e:
        return f"{type(e).__name__}: {e.strerror}"
    if stat.S_ISLNK(st.st_mode):
        return "a symbolic link"
    if not stat.S_ISREG(st.st_mode):
        return "not a regular file"
    if st.st_nlink != 1:
        return f"{st.st_nlink} links"
    if root is not None:
        real, base = os.path.realpath(path), os.path.realpath(root)
        if not real.startswith(base + os.sep):
            return f"outside {root}"
    return None


def real_dirs(root, path) -> str:
    """make sure every directory from `root` (exclusive; the caller's own) down to `path` (inclusive) is a real
    directory, creating the missing ones; UnsafePath when a component is a link or not a directory.  -> path"""
    root = os.path.abspath(root)
    path = os.path.abspath(path)
    if path != root and not path.startswith(root + os.sep):
        raise UnsafePath(errno.EINVAL, f"{path} is not below {root}")
    cur = root
    for part in os.path.relpath(path, root).split(os.sep) if path != root else []:
        cur = os.path.join(cur, part)
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            os.mkdir(cur)
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise UnsafePath(errno.ENOTDIR, f"not a real directory: {cur}")
    return path


def fresh_dir(path) -> str:
    """an empty directory at `path`: a link or file there is removed itself (never what it points to), a directory
    with everything below it; -> path"""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        st = None
    if st is not None:
        if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
            shutil.rmtree(path)                       # rmtree never follows links below its top
        else:
            os.unlink(path)
    os.mkdir(path)
    return path


def remove_tree(path) -> None:
    """remove `path` (a link or file itself, a directory with everything below it); missing is fine"""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            os.unlink(path)
        except OSError:
            pass
