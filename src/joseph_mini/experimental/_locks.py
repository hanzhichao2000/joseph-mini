"""Advisory cross-process locks that work on POSIX and Windows.

POSIX uses ``fcntl.flock``. Windows has no ``fcntl`` module, so locks use
``msvcrt.locking`` on the first byte of the file. On Windows the region must be
a regular file and a contended nonblocking lock raises ``BlockingIOError`` just
like ``flock`` does on POSIX.
"""

from __future__ import annotations

import errno
import os
import stat
import sys
import time
from typing import IO, Any

if sys.platform == "win32":
    import msvcrt

    LOCK_EX = 1
    LOCK_NB = 2
    LOCK_UN = 4
    _CONTENDED = (errno.EACCES, errno.EDEADLK)

    def _windows_flock(fd: int, operation: int) -> None:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.ENOTSUP, "only regular files can be locked on Windows")
        os.lseek(fd, 0, os.SEEK_SET)
        if operation & LOCK_UN:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            return
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if exc.errno not in _CONTENDED:
                    raise
                if operation & LOCK_NB:
                    raise BlockingIOError(errno.EAGAIN, "file is locked") from exc
                time.sleep(0.02)

    _platform_flock = _windows_flock
else:
    import fcntl

    LOCK_EX = fcntl.LOCK_EX
    LOCK_NB = fcntl.LOCK_NB
    LOCK_UN = fcntl.LOCK_UN

    def _posix_flock(fd: int, operation: int) -> None:
        fcntl.flock(fd, operation)

    _platform_flock = _posix_flock


def flock(stream: int | IO[Any], operation: int) -> None:
    """Lock, unlock or probe ``stream`` (an fd or file object) like ``fcntl.flock``."""
    _platform_flock(stream if isinstance(stream, int) else stream.fileno(), operation)
