"""Tests for HEADROOM_ALLOWED_BASE_URLS_FILE, the allowlist the guard re-reads at runtime.

A supervisor that lists its own loopback endpoint cannot restart a proxy that sessions are still using when that endpoint's port changes, so the guard has to pick up a rewritten file on the next request. Every case uses IP literals, so no external network is needed.
"""

from __future__ import annotations

import errno
import logging
import os
import socket
import stat
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner, Result
from fastapi.testclient import TestClient

from headroom.cli.main import main
from headroom.proxy import upstream_guard
from headroom.proxy.server import ProxyConfig, create_app
from headroom.proxy.upstream_guard import is_safe_upstream_url
from headroom.proxy.upstream_pinning import proxied_upstream_listed

FILE_ENV = "HEADROOM_ALLOWED_BASE_URLS_FILE"
LIST_ENV = "HEADROOM_ALLOWED_BASE_URLS"


def _replace(path: Path, text: str) -> None:
    """Rewrite ``path`` the way a supervisor should: a sibling, then a rename."""
    staging = path.with_name(path.name + ".tmp")
    staging.write_text(text, encoding="utf-8", newline="\n")
    os.replace(staging, path)


def _count_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every path the guard actually opens and reads from here on."""
    reads: list[str] = []
    real_read = upstream_guard._read_allowlist_file

    def counting_read(path: str, st: os.stat_result):  # noqa: ANN202
        reads.append(path)
        return real_read(path, st)

    monkeypatch.setattr(upstream_guard, "_read_allowlist_file", counting_read)
    return reads


@pytest.fixture
def real_ancestors() -> None:
    """Requested by a test that judges the real directories above ``tmp_path``."""


def _on_its_path(directory: Path | str, description: str) -> str:
    """The warning's wording for ``directory`` on the file's path failing the check."""
    return f"the directory {upstream_guard._logged_path(os.path.realpath(directory))} on its path is {description}"


def _strictly_above(directory: str, below: str) -> bool:
    return below != directory and below.startswith(directory.rstrip(os.sep) + os.sep)


@pytest.fixture(autouse=True)
def _trust_the_directories_above_tmp_path(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Treat the directories above ``tmp_path`` as trusted, which a test cannot arrange for real.

    Every directory on the allowlist file's path must be owned by the user or root and not writable by others, and ``tmp_path`` lives under the system's temporary directory: ``/tmp`` (sticky, world-writable) on Linux. So the check skips exactly the directories strictly above ``tmp_path``; ``tmp_path`` and everything a test makes inside it are judged for real. ``test_the_real_directories_above_tmp_path_are_judged`` opts out to check them as they are, and the ancestor rule itself is tested on fabricated ``lstat`` results.
    """
    if "real_ancestors" in request.fixturenames:
        return
    below = os.path.realpath(tmp_path)
    real_problem = upstream_guard._directory_problem

    def trusting_above(directories: list[str]) -> str | None:
        return real_problem([d for d in directories if not _strictly_above(d, below)])

    monkeypatch.setattr(upstream_guard, "_directory_problem", trusting_above)


@pytest.fixture
def allow_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "allowed-base-urls"
    monkeypatch.setenv(FILE_ENV, str(path))
    return path


def test_a_listed_origin_is_admitted_and_others_are_refused(allow_file: Path) -> None:
    _replace(allow_file, "http://127.0.0.1:4100\n")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    # Exact origin only, and allowlist mode refuses public hosts too.
    assert is_safe_upstream_url("http://127.0.0.1:4101/v1") is False
    assert is_safe_upstream_url("https://8.8.8.8/v1") is False


def test_a_replaced_file_is_picked_up_without_a_restart(allow_file: Path) -> None:
    _replace(allow_file, "http://127.0.0.1:4100")
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is False

    _replace(allow_file, "http://127.0.0.1:4200")

    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False


def test_an_unchanged_file_is_not_read_again(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _replace(allow_file, "http://127.0.0.1:4100")
    reads = _count_reads(monkeypatch)

    for _ in range(5):
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert len(reads) == 1

    _replace(allow_file, "http://127.0.0.1:4100,http://127.0.0.1:4300")
    assert is_safe_upstream_url("http://127.0.0.1:4300/v1") is True
    assert len(reads) == 2


def test_commas_and_newlines_both_separate_entries(allow_file: Path) -> None:
    _replace(allow_file, "gateway.internal, http://127.0.0.1:4100\r\nhttps://llm.corp:8443\n\n")

    assert is_safe_upstream_url("https://gateway.internal/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("https://llm.corp:8443/v1") is True


def test_file_entries_are_merged_with_the_variable(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LIST_ENV, "gateway.internal")
    _replace(allow_file, "http://127.0.0.1:4100")

    assert is_safe_upstream_url("https://gateway.internal/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("https://8.8.8.8/v1") is False


def test_an_empty_file_is_an_empty_allowlist_not_the_default_policy(
    allow_file: Path,
) -> None:
    """Truncating the file must refuse everything, never admit every public host."""
    _replace(allow_file, "")

    assert is_safe_upstream_url("https://8.8.8.8/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False


def test_a_missing_file_fails_closed_and_is_logged_once(
    allow_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")

    for _ in range(3):
        assert is_safe_upstream_url("https://8.8.8.8/v1") is False
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert FILE_ENV in warnings[0].getMessage()
    assert upstream_guard._logged_path(str(allow_file)) in warnings[0].getMessage()

    # Once it can be read again it is honoured, and a later failure is a new one worth reporting.
    _replace(allow_file, "http://127.0.0.1:4100")
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    allow_file.unlink()
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2


def test_an_unreadable_file_keeps_only_the_variable(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LIST_ENV, "gateway.internal")
    allow_file.mkdir()  # exists, but cannot be read as a file

    assert is_safe_upstream_url("https://gateway.internal/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert is_safe_upstream_url("https://8.8.8.8/v1") is False


def test_a_file_that_is_not_utf8_fails_closed(allow_file: Path) -> None:
    allow_file.write_bytes(b"http://127.0.0.1:4100\xff\n")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert is_safe_upstream_url("https://8.8.8.8/v1") is False


def test_entries_from_an_earlier_version_are_dropped_when_the_file_breaks(
    allow_file: Path,
) -> None:
    _replace(allow_file, "http://127.0.0.1:4100")
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True

    allow_file.write_bytes(b"\xff")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False


def test_a_same_size_rewrite_with_its_mtime_restored_is_noticed(allow_file: Path) -> None:
    """``cp -p``, ``touch -r`` and coarse timestamps all leave mtime and size unchanged."""
    allow_file.write_text("http://127.0.0.1:4100", encoding="utf-8")
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    before = allow_file.stat()

    with allow_file.open("r+", encoding="utf-8") as handle:
        handle.write("http://127.0.0.1:4200")
    os.utime(allow_file, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = allow_file.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )

    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs POSIX permissions that bind the current user (root reads mode 000 files)",
)
def test_revoking_read_permission_on_a_cached_file_takes_effect(
    allow_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "http://127.0.0.1:4100")
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True

    allow_file.chmod(0)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        allow_file.chmod(0o600)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Permission denied" in warnings[0].getMessage()


_MALFORMED = pytest.mark.parametrize(
    "bad",
    [
        "[oops",  # unbalanced IPv6 bracket, bare
        "http://[::1",  # unbalanced IPv6 bracket in a URL
        "http://a℀b.example",  # NFKC turns U+2100 into "a/c", URL syntax in the netloc
        "a℀b.example",  # the same, bare
    ],
)


@_MALFORMED
def test_a_malformed_file_entry_is_skipped_not_fatal(
    allow_file: Path, bad: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, f"{bad}\nhttp://127.0.0.1:4100\n")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("https://8.8.8.8/v1") is False
    loads = [r.getMessage() for r in caplog.records if "loaded" in r.getMessage()]
    assert len(loads) == 1
    assert "1 invalid entry skipped" in loads[0]


@_MALFORMED
def test_a_malformed_variable_entry_is_skipped_not_fatal(
    monkeypatch: pytest.MonkeyPatch, bad: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    monkeypatch.setenv(LIST_ENV, f"{bad},gateway.internal")

    for _ in range(3):
        assert is_safe_upstream_url("https://gateway.internal/v1") is True
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [f"{LIST_ENV}: skipped 1 invalid entry"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_a_fifo_at_the_path_is_refused_without_blocking(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Opening a FIFO for reading blocks until a writer appears; the check must not."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    monkeypatch.setenv(LIST_ENV, "gateway.internal")
    os.mkfifo(allow_file)
    results: list[bool] = []

    def check() -> None:
        results.append(is_safe_upstream_url("http://127.0.0.1:4100/v1"))
        results.append(is_safe_upstream_url("https://gateway.internal/v1"))

    worker = threading.Thread(target=check, daemon=True)
    worker.start()
    worker.join(timeout=5)

    if worker.is_alive():
        # Release the blocked open so the daemon thread does not outlive the test.
        with open(allow_file, "w", encoding="utf-8"):
            pass
        pytest.fail("the check blocked opening a FIFO")
    assert results == [False, True]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "not a regular file" in warnings[0]


def test_an_oversized_file_is_refused_whole_not_truncated(
    allow_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Its first bytes alone would be a valid list; the file as a whole is not one."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    head = "http://127.0.0.1:4100\n"
    padding = "\n" * (upstream_guard._MAX_ALLOWLIST_FILE_BYTES + 1 - len(head))
    _replace(allow_file, head + padding)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f"larger than {upstream_guard._MAX_ALLOWLIST_FILE_BYTES} bytes" in warnings[0]


def test_a_file_exactly_at_the_size_cap_is_read(allow_file: Path) -> None:
    head = "http://127.0.0.1:4100\n"
    _replace(allow_file, head + "\n" * (upstream_guard._MAX_ALLOWLIST_FILE_BYTES - len(head)))

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


@pytest.mark.parametrize("bare", ["127.0.0.1:4100", "[::1]:4100", "gateway.internal:8443"])
def test_a_bare_host_with_a_port_is_invalid_in_the_file(
    allow_file: Path, bare: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Read as a bare host it would admit every port on that host."""
    caplog.set_level(logging.INFO, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, bare)
    host = bare.rsplit(":", 1)[0]

    assert is_safe_upstream_url(f"http://{host}:4100/v1") is False
    assert is_safe_upstream_url(f"http://{host}:9999/v1") is False
    assert any("1 invalid entry skipped" in r.getMessage() for r in caplog.records)


def test_a_bare_host_with_a_port_is_invalid_in_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(LIST_ENV, "127.0.0.1:4100,gateway.internal")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:9999/v1") is False
    assert is_safe_upstream_url("https://gateway.internal:8443/v1") is True


def test_a_byte_order_mark_is_ignored(allow_file: Path) -> None:
    allow_file.write_bytes("\ufeffhttp://127.0.0.1:4100\n".encode())

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


def test_carriage_returns_and_tabs_separate_entries(allow_file: Path) -> None:
    allow_file.write_bytes(b"http://127.0.0.1:4100\rhttp://127.0.0.1:4200\thttp://127.0.0.1:4300")

    for port in (4100, 4200, 4300):
        assert is_safe_upstream_url(f"http://127.0.0.1:{port}/v1") is True


def test_whole_line_comments_are_ignored_in_the_file(
    allow_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="headroom.proxy.upstream_guard")
    _replace(
        allow_file,
        "# written by the supervisor\n  # gateway.internal, http://127.0.0.1:4200\nhttp://127.0.0.1:4100\n",
    )

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("https://gateway.internal/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is False
    assert any("0 invalid entries skipped" in r.getMessage() for r in caplog.records)


def test_a_hash_entry_in_the_variable_is_not_a_comment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(LIST_ENV, "#gateway.internal\nhttp://127.0.0.1:4100")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("https://gateway.internal/v1") is False


def test_the_identity_cached_is_the_one_read_not_the_one_first_stat_ed(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rename between the guard's ``stat`` and its ``open`` is retried and then served from the cache.

    The open then reaches a file other than the one the walk agreed on, so that attempt is retried; the version the retry reads is the one cached, so the next check is a cache hit with no read.
    """
    _replace(allow_file, "http://127.0.0.1:4100")
    real_read = upstream_guard._read_allowlist_file
    replaced = [False]

    def replaced_after_stat(path: str, st: os.stat_result):  # noqa: ANN202
        if not replaced[0]:
            replaced[0] = True
            _replace(allow_file, "http://127.0.0.1:4200")
        return real_read(path, st)

    monkeypatch.setattr(upstream_guard, "_read_allowlist_file", replaced_after_stat)
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is True

    reads = _count_reads(monkeypatch)
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is True
    assert reads == []


def _break_oversized(path: Path) -> None:
    path.write_text("\n" * (upstream_guard._MAX_ALLOWLIST_FILE_BYTES + 1), encoding="utf-8")


def _break_not_utf8(path: Path) -> None:
    path.write_bytes(b"http://127.0.0.1:4100\xff")


def _break_unreadable(path: Path) -> None:
    _replace(path, "http://127.0.0.1:4100")
    path.chmod(0)


def _break_fifo(path: Path) -> None:
    os.mkfifo(path)


def _break_directory(path: Path) -> None:
    path.mkdir()


def _remove(path: Path) -> None:
    if path.is_dir():
        path.rmdir()
    else:
        path.chmod(0o600)
        path.unlink()


@pytest.mark.parametrize(
    ("break_file", "opens_expected"),
    [
        pytest.param(_break_oversized, 1, id="oversized"),
        pytest.param(_break_not_utf8, 1, id="not-utf8"),
        pytest.param(
            _break_unreadable,
            1,
            id="unreadable",
            marks=pytest.mark.skipif(
                not hasattr(os, "geteuid") or os.geteuid() == 0,
                reason="needs POSIX permissions that bind the current user",
            ),
        ),
        pytest.param(
            _break_fifo,
            0,
            id="fifo",
            marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs"),
        ),
        pytest.param(_break_directory, 0, id="directory"),
    ],
)
def test_an_unusable_file_is_tried_once_per_version_and_a_repair_is_picked_up(
    allow_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    break_file: object,
    opens_expected: int,
) -> None:
    """A broken file costs a ``stat`` per check, not an open and a read on every request."""
    assert callable(break_file)
    break_file(allow_file)
    reads = _count_reads(monkeypatch)
    opens: list[str] = []
    real_open = os.open

    def counting_open(path: str, *args: object, **kwargs: object) -> int:
        if os.fspath(path) == str(allow_file):
            opens.append(os.fspath(path))
        return real_open(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", counting_open)

    for _ in range(5):
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert len(reads) == 1
    assert len(opens) == opens_expected

    _remove(allow_file)
    _replace(allow_file, "http://127.0.0.1:4100")
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert len(reads) == 2


def test_an_oversized_file_is_refused_from_its_size_before_any_read(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _break_oversized(allow_file)
    read_sizes: list[int] = []
    real_fdopen = os.fdopen

    class _RecordingHandle:
        def __init__(self, handle: object) -> None:
            self._handle = handle

        def __enter__(self) -> _RecordingHandle:
            return self

        def __exit__(self, *exc: object) -> None:
            self._handle.close()  # type: ignore[attr-defined]

        def fileno(self) -> int:
            return int(self._handle.fileno())  # type: ignore[attr-defined]

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return bytes(self._handle.read(size))  # type: ignore[attr-defined]

    monkeypatch.setattr(
        os, "fdopen", lambda fd, *a, **k: _RecordingHandle(real_fdopen(fd, *a, **k))
    )

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert read_sizes == []


@pytest.mark.parametrize("error", [errno.EMFILE, errno.ENFILE, errno.EIO, errno.ENOMEM])
def test_a_transient_open_failure_is_retried_on_the_next_check(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: int
) -> None:
    """Running out of descriptors says nothing about the file, so it must not stick to it."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "http://127.0.0.1:4100")
    real_open = os.open
    failures = [error, error]

    def failing_open(path: str, *args: object, **kwargs: object) -> int:
        if os.fspath(path) == str(allow_file) and failures:
            raise OSError(failures.pop(), os.strerror(error), os.fspath(path))
        return real_open(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", failing_open)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert os.strerror(error) in warnings[0]


def test_the_failure_warning_says_an_unlisted_override_is_rejected(
    allow_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Every route answers 400 to an override the allowlist does not cover, so the warning says so once."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False

    (warning,) = [r.getMessage() for r in caplog.records]
    assert "rejected with 400 on every route that reads it" in warning
    assert "configured upstream" not in warning


def test_the_openai_chat_handler_rejects_a_refused_override(allow_file: Path) -> None:
    """The behaviour the warning describes, read from the handler rather than assumed."""
    from fastapi import HTTPException

    from headroom.proxy.handlers.openai import _resolve_openai_upstream_base

    _replace(allow_file, "")

    with pytest.raises(HTTPException) as refused:
        _resolve_openai_upstream_base({"x-headroom-base-url": "http://127.0.0.1:4100"})
    assert refused.value.status_code == 400


def test_the_guard_expands_a_home_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    _replace(tmp_path / "allowed", "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, "~/allowed")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


def test_a_relative_path_keeps_the_directory_of_its_first_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    first, elsewhere = tmp_path / "first", tmp_path / "elsewhere"
    first.mkdir()
    elsewhere.mkdir()
    _replace(first / "allowed", "http://127.0.0.1:4100")
    _replace(elsewhere / "allowed", "http://127.0.0.1:4200")
    monkeypatch.setenv(FILE_ENV, "allowed")
    monkeypatch.chdir(first)
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True

    monkeypatch.chdir(elsewhere)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is False


_POSIX_USER = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs POSIX ownership and modes that bind the current user",
)


@_POSIX_USER
def test_a_group_writable_file_is_refused(
    allow_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "http://127.0.0.1:4100")
    allow_file.chmod(0o620)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    assert (
        "the file is writable by group or others (mode 0620). Run chmod go-w on the file" in warning
    )

    allow_file.chmod(0o600)
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


@_POSIX_USER
def test_a_file_in_a_group_writable_directory_is_refused_until_it_is_fixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    shared = tmp_path / "shared"
    shared.mkdir()
    allow_file = shared / "allowed"
    _replace(allow_file, "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, str(allow_file))
    shared.chmod(0o770)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        # Fixing the directory changes nothing about the file, so this proves the failure was not cached against it.
        shared.chmod(0o700)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert _on_its_path(shared, "writable by group or others (mode 0770)") in warnings[0]
    assert (
        "Move the allowlist file under a directory only you or root can write, "
        f"or run chmod go-w on {upstream_guard._logged_path(os.path.realpath(shared))}"
    ) in warnings[0]


@_POSIX_USER
def test_a_file_owned_by_another_user_is_refused(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Ownership cannot be given away without root, so the running user is changed instead."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "http://127.0.0.1:4100")
    real_uid = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: real_uid + 1)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    # The directory is checked first and is owned by the same "other" user; the file's own owner check is covered case by case in tests/test_private_paths.py.
    assert f"is owned by uid {real_uid}, not by the user running the proxy" in warning


def test_the_failure_warning_shows_only_the_end_of_a_long_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    long_path = str(tmp_path / ("d" * 250) / ("e" * 250) / "allowed")
    monkeypatch.setenv(FILE_ENV, long_path)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False

    (warning,) = [r.getMessage() for r in caplog.records]
    assert long_path not in warning
    assert repr("..." + long_path[-upstream_guard._LOGGED_PATH_CHARS :]) in warning
    assert "No such file or directory (ENOENT)" in warning
    assert "d" * 10 not in warning


@_POSIX_USER
def test_a_symlink_planted_in_a_sticky_shared_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The /tmp attack: another user plants a link at the path to a file whose text admits loopback.

    The link's owner cannot be made another user without root, and it does not need to be: any group- or other-writable directory is refused, sticky or not, so who planted the entry is never relied on.
    """
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    shared, theirs = tmp_path / "shared", tmp_path / "theirs"
    shared.mkdir()
    theirs.mkdir(mode=0o700)
    hosts_like = theirs / "hosts"
    hosts_like.write_text("127.0.0.1\tlocalhost\n", encoding="utf-8", newline="\n")
    (shared / "headroom-allow").symlink_to(hosts_like)
    monkeypatch.setenv(FILE_ENV, str(shared / "headroom-allow"))
    shared.chmod(0o1777)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
        assert is_safe_upstream_url("http://127.0.0.1:22/") is False
    finally:
        shared.chmod(0o700)
    (warning,) = [r.getMessage() for r in caplog.records]
    assert _on_its_path(shared, "writable by group or others (mode 1777)") in warning


@_POSIX_USER
def test_an_own_file_in_a_sticky_shared_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    allow_file = shared / "allowed"
    _replace(allow_file, "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, str(allow_file))
    shared.chmod(0o1777)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        shared.chmod(0o700)


@_POSIX_USER
def test_a_hard_link_to_a_root_owned_file_in_another_user_s_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """On macOS anyone may hard-link a root-owned file into their own directory; the directory rule refuses it."""
    from headroom.proxy import private_paths

    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    original, theirs = tmp_path / "original", tmp_path / "theirs"
    original.mkdir(mode=0o700)
    theirs.mkdir(mode=0o755)
    _replace(original / "allowed", "http://127.0.0.1:4100")
    os.link(original / "allowed", theirs / "allowed")
    assert (theirs / "allowed").stat().st_nlink == 2
    monkeypatch.setenv(FILE_ENV, str(theirs / "allowed"))
    real_check = private_paths.foreign_write_access

    def file_owned_by_root(info: os.stat_result, **kwargs: bool):  # noqa: ANN202
        if stat.S_ISREG(info.st_mode):
            info = os.stat_result(
                (info.st_mode, info.st_ino, info.st_dev, info.st_nlink, 0, 0, info.st_size, 0, 0, 0)
            )
        return real_check(info, **kwargs)

    real_uid = os.geteuid()
    monkeypatch.setattr(upstream_guard, "foreign_write_access", file_owned_by_root)
    # The directory keeps its real owner, which is now "another user".
    monkeypatch.setattr(os, "geteuid", lambda: real_uid + 1)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    assert (
        _on_its_path(tmp_path, f"owned by uid {real_uid}, not by the user running the proxy")
        in warning
    )


@_POSIX_USER
def test_a_root_owned_file_in_a_root_owned_directory_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ConfigMap or bind mount read by a non-root proxy. Ownership cannot be given to root without being root, so the check sees root as the owner of everything here and the proxy as another user."""
    from headroom.proxy import private_paths

    mount = tmp_path / "mount"
    mount.mkdir()
    allow_file = mount / "allowed"
    _replace(allow_file, "http://127.0.0.1:4100")
    mount.chmod(0o755)
    monkeypatch.setenv(FILE_ENV, str(allow_file))
    real_check = private_paths.foreign_write_access

    def as_root_owned(info: os.stat_result, **kwargs: bool):  # noqa: ANN202
        owned_by_root = os.stat_result(
            (info.st_mode, info.st_ino, info.st_dev, info.st_nlink, 0, 0, info.st_size, 0, 0, 0)
        )
        return real_check(owned_by_root, **kwargs)

    real_uid = os.geteuid()
    monkeypatch.setattr(upstream_guard, "foreign_write_access", as_root_owned)
    monkeypatch.setattr(os, "geteuid", lambda: real_uid + 1)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


@_POSIX_USER
def test_a_symlink_into_a_shared_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The link sits in a private directory, but whoever can write the target's directory can replace the file."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    private, shared = tmp_path / "private", tmp_path / "shared"
    private.mkdir(mode=0o700)
    shared.mkdir()
    _replace(shared / "allowed", "http://127.0.0.1:4100")
    (private / "allowed").symlink_to(shared / "allowed")
    monkeypatch.setenv(FILE_ENV, str(private / "allowed"))
    shared.chmod(0o777)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        shared.chmod(0o700)
    (warning,) = [r.getMessage() for r in caplog.records]
    assert _on_its_path(shared, "writable by group or others (mode 0777)") in warning

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


@_POSIX_USER
def test_a_symlink_in_a_shared_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    private, shared = tmp_path / "private", tmp_path / "shared"
    private.mkdir(mode=0o700)
    shared.mkdir()
    _replace(private / "allowed", "http://127.0.0.1:4100")
    (shared / "allowed").symlink_to(private / "allowed")
    monkeypatch.setenv(FILE_ENV, str(shared / "allowed"))
    shared.chmod(0o777)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        shared.chmod(0o700)
    (warning,) = [r.getMessage() for r in caplog.records]
    assert _on_its_path(shared, "writable by group or others (mode 0777)") in warning


@_POSIX_USER
def test_a_cached_version_is_withheld_while_its_directory_is_unsafe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A directory made shared after the file was read is caught on the next check, not the next change."""
    caplog.set_level(logging.INFO, logger="headroom.proxy.upstream_guard")
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o700)
    allow_file = shared / "allowed"
    _replace(allow_file, "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, str(allow_file))
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    reads = _count_reads(monkeypatch)

    shared.chmod(0o770)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        shared.chmod(0o700)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert reads == []
    messages = [r.getMessage() for r in caplog.records]
    assert (
        len([m for m in messages if _on_its_path(shared, "writable by group or others") in m]) == 1
    )
    assert any(m.endswith("is usable again") for m in messages)


def test_the_file_is_opened_in_binary_mode_where_the_platform_has_one(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows a text-mode descriptor stops at a 0x1A byte; the flag is what prevents it."""
    fake_o_binary = 1 << 30
    monkeypatch.setattr(upstream_guard, "_O_BINARY", fake_o_binary)
    _replace(allow_file, "http://127.0.0.1:4100")
    real_open = os.open
    flags_seen: list[int] = []

    def recording_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
        if os.fspath(path) == str(allow_file):
            flags_seen.append(flags)
            flags &= ~fake_o_binary
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", recording_open)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert len(flags_seen) == 1
    assert flags_seen[0] & fake_o_binary


def test_without_geteuid_ownership_is_not_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no os.geteuid and no POSIX modes; the file is still read and used."""
    shared = tmp_path / "shared"
    shared.mkdir()
    allow_file = shared / "allowed"
    _replace(allow_file, "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, str(allow_file))
    monkeypatch.delattr(os, "geteuid", raising=False)
    allow_file.chmod(0o666)
    shared.chmod(0o777)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    finally:
        shared.chmod(0o700)


def test_a_relative_path_keeps_its_meaning_however_many_others_are_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    first, elsewhere = tmp_path / "first", tmp_path / "elsewhere"
    first.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(first)
    resolved = upstream_guard.resolve_allowlist_file_path("allowed")

    for n in range(64):
        upstream_guard.resolve_allowlist_file_path(f"other-{n}")
    monkeypatch.chdir(elsewhere)

    assert (
        upstream_guard.resolve_allowlist_file_path("allowed") == resolved == str(first / "allowed")
    )


def test_an_unknown_user_s_home_is_left_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    monkeypatch.chdir(tmp_path)

    resolved = upstream_guard.resolve_allowlist_file_path("~no-such-user-headroom/allowed")

    assert resolved == str(tmp_path / "~no-such-user-headroom" / "allowed")


@_POSIX_USER
def test_a_symlink_chain_through_a_shared_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """priv/allow -> shared/mid -> safe/real: both ends are private, but whoever writes shared/ can repoint mid."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    priv, shared, safe = tmp_path / "priv", tmp_path / "shared", tmp_path / "safe"
    for directory in (priv, shared, safe):
        directory.mkdir(mode=0o700)
    _replace(safe / "real", "http://127.0.0.1:4100")
    (shared / "mid").symlink_to(safe / "real")
    (priv / "allow").symlink_to(shared / "mid")
    monkeypatch.setenv(FILE_ENV, str(priv / "allow"))
    shared.chmod(0o777)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        shared.chmod(0o700)
    (warning,) = [r.getMessage() for r in caplog.records]
    assert _on_its_path(shared, "writable by group or others (mode 0777)") in warning

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


def test_a_relative_symlink_hop_resolves_against_the_link_s_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    priv, safe = tmp_path / "priv", tmp_path / "safe"
    priv.mkdir(mode=0o700)
    safe.mkdir(mode=0o700)
    _replace(safe / "real", "http://127.0.0.1:4100")
    (priv / "allow").symlink_to(Path("..") / "safe" / "real")
    monkeypatch.setenv(FILE_ENV, str(priv / "allow"))

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    directories, final = upstream_guard._path_directories(str(priv / "allow"))
    assert final == os.path.join(os.path.realpath(safe), "real")
    assert directories[-2:] == [os.path.realpath(priv), os.path.realpath(safe)]
    assert directories[0] == os.sep


def test_a_symlink_chain_past_the_walk_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    monkeypatch.setattr(upstream_guard, "_MAX_SYMLINK_HOPS", 1)
    _replace(tmp_path / "real", "http://127.0.0.1:4100")
    (tmp_path / "mid").symlink_to(tmp_path / "real")
    (tmp_path / "allow").symlink_to(tmp_path / "mid")
    monkeypatch.setenv(FILE_ENV, str(tmp_path / "allow"))

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    assert "its symlinks go more than 1 deep" in warning


@_POSIX_USER
def test_a_cached_version_is_withheld_when_its_directory_cannot_be_stat_ed(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "http://127.0.0.1:4100")
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    directory = os.path.realpath(allow_file.parent)
    real_lstat = os.lstat

    def directory_unreachable(path: object, *args: object, **kwargs: object) -> os.stat_result:
        if os.fspath(path) == directory:  # type: ignore[arg-type]
            raise OSError(errno.EIO, os.strerror(errno.EIO), directory)
        return real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "lstat", directory_unreachable)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    assert (
        f"the directory {upstream_guard._logged_path(directory)} on its path: Input/output error (EIO)"
        in warning
    )

    monkeypatch.setattr(os, "lstat", real_lstat)
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


@_POSIX_USER
def test_a_private_directory_under_a_world_writable_one_is_refused_before_and_after_a_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Review case A2: shared/ (0777) holds a private headroom/ (0700); anyone can rename it and link /etc in its place."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    shared, etc_like = tmp_path / "shared", tmp_path / "etc-like"
    shared.mkdir()
    etc_like.mkdir(mode=0o700)
    (etc_like / "allow").write_text("127.0.0.1\tlocalhost\n", encoding="utf-8", newline="\n")
    (shared / "headroom").mkdir(mode=0o700)
    _replace(shared / "headroom" / "allow", "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, str(shared / "headroom" / "allow"))
    shared.chmod(0o777)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
        (shared / "headroom").rename(shared / "moved")
        (shared / "headroom").symlink_to(etc_like)
        assert is_safe_upstream_url("http://127.0.0.1:22/") is False
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        shared.chmod(0o700)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings
    assert all(
        _on_its_path(shared, "writable by group or others (mode 0777)") in w for w in warnings
    )


@_POSIX_USER
@pytest.mark.parametrize("shared_mode", [0o777, 0o755])
def test_a_directory_symlink_in_the_middle_of_the_path_is_judged_where_it_lives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared_mode: int
) -> None:
    """Review case B: shared/cfg -> safe1, path shared/cfg/allow.txt. Whoever writes shared/ can repoint cfg."""
    shared, safe1, safe2 = tmp_path / "shared", tmp_path / "safe1", tmp_path / "safe2"
    for directory in (shared, safe1, safe2):
        directory.mkdir(mode=0o700)
    _replace(safe1 / "allow.txt", "http://127.0.0.1:4100")
    _replace(safe2 / "allow.txt", "http://127.0.0.1:4200")
    (shared / "cfg").symlink_to(safe1)
    monkeypatch.setenv(FILE_ENV, str(shared / "cfg" / "allow.txt"))
    shared.chmod(shared_mode)
    try:
        first = is_safe_upstream_url("http://127.0.0.1:4100/v1")
        (shared / "cfg").unlink()
        (shared / "cfg").symlink_to(safe2)
        second = is_safe_upstream_url("http://127.0.0.1:4200/v1")
    finally:
        shared.chmod(0o700)

    # Only the user can have repointed the link when shared/ is theirs alone.
    expected = shared_mode == 0o755
    assert (first, second) == (expected, expected)


@_POSIX_USER
@pytest.mark.parametrize(("links", "admitted"), [(3, True), (4, False)])
def test_the_symlink_limit_counts_every_link_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: int, admitted: bool
) -> None:
    monkeypatch.setattr(upstream_guard, "_MAX_SYMLINK_HOPS", 3)
    _replace(tmp_path / "real", "http://127.0.0.1:4100")
    target = tmp_path / "real"
    for n in range(links):
        link = tmp_path / f"link-{n}"
        link.symlink_to(target)
        target = link
    monkeypatch.setenv(FILE_ENV, str(target))

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is admitted


_ME, _ROOT, _OTHER = 1000, 0, 2000


def _fabricated(uid: int, mode: int) -> os.stat_result:
    return os.stat_result((stat.S_IFDIR | mode, 0, 0, 1, uid, 0, 0, 0, 0, 0))


@pytest.mark.parametrize(
    ("tree", "refused_at", "remedy"),
    [
        (
            {
                "/": (_ROOT, 0o755),
                "/home": (_ROOT, 0o755),
                "/home/me": (_ME, 0o755),
                "/home/me/cfg": (_ME, 0o700),
            },
            None,
            None,
        ),
        (
            {"/": (_ROOT, 0o755), "/etc": (_ROOT, 0o755), "/etc/headroom": (_ROOT, 0o755)},
            None,
            None,
        ),
        (
            {"/": (_ROOT, 0o755), "/tmp": (_ROOT, 0o1777), "/tmp/mine": (_ME, 0o700)},
            ("/tmp", "writable by group or others (mode 1777)"),
            # Never "chmod go-w /tmp": it is shared on purpose.
            "Move the allowlist file under a directory only you or root can write",
        ),
        (
            {"/": (_ROOT, 0o755), "/srv": (_ROOT, 0o775), "/srv/headroom": (_ME, 0o700)},
            ("/srv", "writable by group or others (mode 0775)"),
            # Root's directory: tightening it needs root, so only moving is suggested.
            "Move the allowlist file under a directory only you or root can write",
        ),
        (
            {
                "/": (_ROOT, 0o755),
                "/home": (_ROOT, 0o755),
                "/home/them": (_OTHER, 0o755),
                "/home/them/cfg": (_ME, 0o700),
            },
            (
                "/home/them",
                "owned by uid 2000, not by the user running the proxy (uid 1000) or root",
            ),
            # Another user's home is not the proxy's to chown.
            "Move the allowlist file under a directory only you or root can write",
        ),
        (
            {"/": (_ROOT, 0o755), "/home": (_ROOT, 0o755), "/home/me": (_ME, 0o770)},
            ("/home/me", "writable by group or others (mode 0770)"),
            "Move the allowlist file under a directory only you or root can write"
            + ", or run chmod go-w on '/home/me'",
        ),
    ],
    ids=[
        "home",
        "root-controlled",
        "under-tmp",
        "group-writable-ancestor",
        "other-user-ancestor",
        "own-group-writable",
    ],
)
def test_every_directory_on_the_path_must_be_trusted(
    real_ancestors: None,
    monkeypatch: pytest.MonkeyPatch,
    tree: dict[str, tuple[int, int]],
    refused_at: tuple[str, str] | None,
    remedy: str | None,
) -> None:
    """The ancestor rule, and the remedy it suggests, on fabricated ``lstat`` results, so it does not depend on this machine's /tmp."""
    monkeypatch.setattr(os, "geteuid", lambda: _ME)
    monkeypatch.setattr(os, "lstat", lambda path: _fabricated(*tree[os.fspath(path)]))

    problem = upstream_guard._directory_problem(list(tree))

    if refused_at is None:
        assert problem is None
    else:
        directory, description = refused_at
        logged = upstream_guard._logged_path(directory)
        assert problem == f"the directory {logged} on its path is {description}. {remedy}"


@_POSIX_USER
def test_the_real_directories_above_tmp_path_are_judged(
    real_ancestors: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No scaffolding: whether the file is used depends on this machine's real directories above tmp_path."""
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    _replace(private / "allow", "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, str(private / "allow"))
    euid = os.geteuid()
    above = []
    directory = os.path.realpath(tmp_path)
    while True:
        above.append(directory)
        parent = os.path.dirname(directory)
        if parent == directory:
            break
        directory = parent
    trusted = all(
        os.lstat(d).st_uid in (euid, 0) and not os.lstat(d).st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        for d in above
    )

    # On Linux tmp_path is under /tmp (sticky, world-writable), so this expects a refusal there.
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is trusted


@_POSIX_USER
def test_a_link_the_kernel_follows_elsewhere_than_its_text_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A /proc/<pid>/root magic link reads as one path and leads to another; simulated by a readlink that disagrees with the kernel."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    priv = tmp_path / "priv"
    priv.mkdir(mode=0o700)
    _replace(priv / "opened", "http://127.0.0.1:4100")
    _replace(priv / "inspected", "http://127.0.0.1:4200")
    (priv / "allow").symlink_to(priv / "opened")
    monkeypatch.setenv(FILE_ENV, str(priv / "allow"))
    real_readlink = os.readlink

    def readlink_text_disagrees(path: object, *args: object, **kwargs: object) -> str:
        if os.fspath(path) == os.path.join(os.path.realpath(priv), "allow"):  # type: ignore[arg-type]
            return str(priv / "inspected")
        return real_readlink(path, *args, **kwargs)  # type: ignore[arg-type,no-any-return]

    monkeypatch.setattr(os, "readlink", readlink_text_disagrees)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    assert "the path does not resolve to the file the permission check inspected" in warning


def test_dot_dot_after_a_symlink_is_taken_where_the_kernel_takes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``a/link/../allow`` with ``link -> b/sub`` is ``b/allow`` to the kernel, not the lexical ``a/allow``."""
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(mode=0o700)
    (b / "sub").mkdir(parents=True, mode=0o700)
    b.chmod(0o700)
    _replace(a / "allow", "http://127.0.0.1:4100")
    _replace(b / "allow", "http://127.0.0.1:4200")
    (a / "link").symlink_to(b / "sub")
    monkeypatch.setenv(FILE_ENV, f"{a}/link/../allow")

    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False


def test_a_trailing_slash_on_a_regular_file_is_refused(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    _replace(allow_file, "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, f"{allow_file}/")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    assert "Not a directory (ENOTDIR)" in warning


@_POSIX_USER
def test_an_unsafe_directory_at_any_depth_above_tmp_path_is_refused(
    real_ancestors: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the scaffolding off, each real directory above tmp_path in turn reports mode 0777; every one must refuse.

    The others report as root-owned 0755 so the outcome depends only on the one made unsafe, on any machine (on Linux /tmp would otherwise refuse them all). A walk that skipped any depth, the second level or everything between / and depth 4, fails here.
    """
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    _replace(private / "allow", "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, str(private / "allow"))
    below = os.path.realpath(tmp_path)
    above = [d for d in _ancestors_of(below) if d != below]
    assert above[0] == os.sep and len(above) >= 2
    real_lstat = os.lstat
    unsafe: list[str] = []

    def ancestors_as_configured(path: object, *args: object, **kwargs: object) -> os.stat_result:
        real = real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]
        name = os.fspath(path)  # type: ignore[arg-type]
        if name in above:
            mode = 0o777 if unsafe and name == unsafe[0] else 0o755
            return os.stat_result(
                (stat.S_IFDIR | mode, real.st_ino, real.st_dev, 1, 0, 0, 0, 0, 0, 0)
            )
        return real

    monkeypatch.setattr(os, "lstat", ancestors_as_configured)
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True

    for directory in above:
        unsafe[:] = [directory]
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False, directory

    unsafe.clear()
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


def _ancestors_of(directory: str) -> list[str]:
    """``directory`` and every directory above it, from ``/`` down."""
    chain = []
    while True:
        chain.append(directory)
        parent = os.path.dirname(directory)
        if parent == directory:
            return list(reversed(chain))
        directory = parent


@_POSIX_USER
def test_an_absolute_path_loads_with_the_working_directory_gone(
    allow_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    _replace(allow_file, "http://127.0.0.1:4100")
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


@_POSIX_USER
def test_a_relative_path_with_the_working_directory_gone_is_refused_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    monkeypatch.setenv(FILE_ENV, "allowed")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    assert "cannot resolve the relative path against the working directory" in warning
    assert "allowed" not in upstream_guard._RESOLVED_ALLOWLIST_PATHS


@_POSIX_USER
def test_a_sticky_directory_on_the_path_is_never_advised_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "mine").mkdir(mode=0o700)
    _replace(shared / "mine" / "allow", "http://127.0.0.1:4100")
    monkeypatch.setenv(FILE_ENV, str(shared / "mine" / "allow"))
    shared.chmod(0o1777)
    try:
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    finally:
        shared.chmod(0o700)
    (warning,) = [r.getMessage() for r in caplog.records]
    assert "Move the allowlist file under a directory only you or root can write)" in warning
    assert "chmod" not in warning


def _with_other_inode(real: os.stat_result) -> os.stat_result:
    """``real`` as the stat of a different file: same everything but the inode."""
    fields = list(real[:10])
    fields[1] = real.st_ino + 1
    extras = {
        name: getattr(real, name)
        for name in (
            "st_atime_ns",
            "st_mtime_ns",
            "st_ctime_ns",
            "st_blksize",
            "st_blocks",
            "st_rdev",
        )
        if hasattr(real, name)
    }
    return os.stat_result(fields, extras)


@pytest.mark.parametrize(("mismatches", "admitted"), [(1, True), (99, False)])
def test_the_file_opened_must_be_the_file_the_walk_agreed_on(
    allow_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mismatches: int,
    admitted: bool,
) -> None:
    """The open resolves the path again by name; a descriptor for another file is a race once and a refusal if it persists."""
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "http://127.0.0.1:4100")
    inode = allow_file.stat().st_ino
    real_fstat = os.fstat
    remaining = [mismatches]

    def opened_something_else(fd: int) -> os.stat_result:
        real = real_fstat(fd)
        if real.st_ino == inode and remaining[0] > 0:
            remaining[0] -= 1
            return _with_other_inode(real)
        return real

    monkeypatch.setattr(os, "fstat", opened_something_else)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is admitted
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    if admitted:
        assert warnings == []
    else:
        (warning,) = warnings
        assert "the path does not resolve to the file the permission check inspected" in warning


@pytest.mark.parametrize("suffix", ["sub/..", "sub/.", "."])
def test_a_path_ending_in_a_directory_is_refused_as_not_a_regular_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, suffix: str
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
    (tmp_path / "sub").mkdir(mode=0o700)
    monkeypatch.setenv(FILE_ENV, f"{tmp_path}/{suffix}")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    (warning,) = [r.getMessage() for r in caplog.records]
    assert "(not a regular file)" in warning


def test_a_lasting_disagreement_is_not_walked_again_until_the_file_changes(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _replace(allow_file, "http://127.0.0.1:4100")
    real_fstat = os.fstat
    real_walk = upstream_guard._path_directories
    walks: list[str] = []

    def always_something_else(fd: int) -> os.stat_result:
        return _with_other_inode(real_fstat(fd))

    def counting_walk(path: str):  # noqa: ANN202
        walks.append(path)
        return real_walk(path)

    monkeypatch.setattr(os, "fstat", always_something_else)
    monkeypatch.setattr(upstream_guard, "_path_directories", counting_walk)

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert len(walks) == upstream_guard._RESOLVE_ATTEMPTS
    for _ in range(3):
        assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is False
    assert len(walks) == upstream_guard._RESOLVE_ATTEMPTS

    monkeypatch.setattr(os, "fstat", real_fstat)
    _replace(allow_file, "http://127.0.0.1:4100")
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert len(walks) == upstream_guard._RESOLVE_ATTEMPTS + 1


def test_concurrent_checks_after_a_change_read_and_log_it_once(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "http://127.0.0.1:4100")
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    _replace(allow_file, "http://127.0.0.1:4200")
    caplog.clear()

    threads_count = 8
    arrived = threading.Barrier(threads_count)
    reads: list[str] = []
    real_read = upstream_guard._read_allowlist_file

    def slow_read(path: str, st: os.stat_result):  # noqa: ANN202
        reads.append(path)
        # Hold the reload long enough for every other check to stat the changed file and queue.
        threading.Event().wait(0.2)
        return real_read(path, st)

    monkeypatch.setattr(upstream_guard, "_read_allowlist_file", slow_read)
    results: list[bool] = []

    def check() -> None:
        arrived.wait(timeout=5)
        results.append(is_safe_upstream_url("http://127.0.0.1:4200/v1"))

    workers = [threading.Thread(target=check) for _ in range(threads_count)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)

    assert results == [True] * threads_count
    assert len(reads) == 1
    assert len([r for r in caplog.records if "loaded" in r.getMessage()]) == 1


@pytest.mark.parametrize(
    "entry",
    [
        "http://gw.example:8080 # prod",
        "http://gw.example:8080/ # prod",
        "http://gw.example:8080\t#prod",
    ],
)
def test_an_inline_comment_in_the_file_ends_the_entry(allow_file: Path, entry: str) -> None:
    _replace(allow_file, entry + "\n")

    assert is_safe_upstream_url("http://gw.example:8080/v1") is True


def test_a_comment_runs_to_the_end_of_its_line_only(allow_file: Path) -> None:
    allow_file.write_bytes(b"# first, http://127.0.0.1:4200\rhttp://127.0.0.1:4100 # a, b\n")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is False


def test_a_hash_after_a_comma_is_an_entry_not_a_comment(
    allow_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "http://127.0.0.1:4100,#http://127.0.0.1:4200\n")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is False
    assert any("1 invalid entry skipped" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "entry", ["gw.example # prod", "a.example b.example", "http://gw.example:8080 # prod"]
)
def test_whitespace_inside_a_variable_entry_makes_it_invalid(
    monkeypatch: pytest.MonkeyPatch, entry: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="headroom.proxy.upstream_guard")
    monkeypatch.setenv(LIST_ENV, f"{entry},gateway.internal")

    assert is_safe_upstream_url("https://gateway.internal/v1") is True
    assert is_safe_upstream_url("https://gw.example/v1") is False
    assert is_safe_upstream_url("http://gw.example:8080/v1") is False
    assert [r.getMessage() for r in caplog.records] == [f"{LIST_ENV}: skipped 1 invalid entry"]


def test_whitespace_inside_a_file_entry_makes_it_invalid(
    allow_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, "a.example b.example\nhttp://127.0.0.1:4100\n")

    assert is_safe_upstream_url("https://a.example/v1") is False
    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert any("1 invalid entry skipped" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "blank",
    ["\u00a0", "\x0c", "\u2028", "\u2029", "\x85", "\u3000"],
    ids=["nbsp", "form-feed", "line-separator", "paragraph-separator", "nel", "ideographic-space"],
)
def test_any_whitespace_before_a_hash_starts_a_comment(allow_file: Path, blank: str) -> None:
    """Text spaced off before a ``#`` is a comment, never a hidden entry after its comma."""
    _replace(allow_file, f"http://a.example{blank}# was, http://c.example\n")

    assert is_safe_upstream_url("http://a.example/v1") is True
    assert is_safe_upstream_url("http://c.example/v1") is False


@pytest.mark.parametrize(
    "brk", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
)
def test_every_line_break_ends_a_comment_and_separates_entries(allow_file: Path, brk: str) -> None:
    _replace(allow_file, f"# note{brk}http://127.0.0.1:4100{brk}http://127.0.0.1:4200\n")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("http://127.0.0.1:4200/v1") is True


def test_the_line_breaks_are_exactly_those_splitlines_recognises() -> None:
    boundaries = {chr(code) for code in range(0x110000) if len(f"a{chr(code)}b".splitlines()) == 2}
    assert set(upstream_guard._LINE_BREAKS) == boundaries


def test_the_comment_look_behind_uses_the_same_whitespace_as_entries() -> None:
    """``\\s`` must be ``str.isspace``, or the comment and the invalid-entry rules disagree."""
    import re

    pattern = re.compile(r"\s")
    disagree = [
        hex(code)
        for code in range(0x110000)
        if bool(pattern.match(chr(code))) != chr(code).isspace()
    ]
    assert disagree == []


@pytest.mark.parametrize(
    "bare",
    [
        "127.0.0.1:",
        "[::1]:",
        "gw.internal/v1",
        "gw.internal/",
        "user@gw.internal",
        "user:pw@gw.internal",
        "gw.internal?x=1",
        "gw.internal#frag",
    ],
)
def test_a_bare_entry_with_anything_but_a_hostname_is_invalid(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch, bare: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="headroom.proxy.upstream_guard")
    _replace(allow_file, bare + "\n")
    monkeypatch.setenv(LIST_ENV, bare)

    for host in ("127.0.0.1", "[::1]", "gw.internal"):
        assert is_safe_upstream_url(f"http://{host}:4100/v1") is False
    assert any("1 invalid entry skipped" in r.getMessage() for r in caplog.records)
    assert any(r.getMessage() == f"{LIST_ENV}: skipped 1 invalid entry" for r in caplog.records)


@pytest.mark.parametrize("bare", ["gw.internal", "GW.Internal", "127.0.0.1", "[::1]"])
def test_a_bare_hostname_still_admits_every_port(allow_file: Path, bare: str) -> None:
    _replace(allow_file, bare + "\n")
    host = bare.lower()

    assert is_safe_upstream_url(f"http://{host}:4100/v1") is True
    assert is_safe_upstream_url(f"https://{host}/v1") is True


def test_a_hash_after_an_origin_in_a_url_is_its_fragment(allow_file: Path) -> None:
    """What the docs promise: the fragment is ignored and the origin is listed."""
    _replace(allow_file, "http://127.0.0.1:4100#x\n")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True


def test_a_hash_in_the_variable_hides_nothing_after_a_comma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(LIST_ENV, "gw.example #note, http://127.0.0.1:4100")

    assert is_safe_upstream_url("http://127.0.0.1:4100/v1") is True
    assert is_safe_upstream_url("https://gw.example/v1") is False


def test_a_blank_file_variable_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FILE_ENV, "  ")

    assert is_safe_upstream_url("https://8.8.8.8/v1") is True


def test_the_proxied_list_does_not_read_the_file(
    allow_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    _replace(allow_file, "http://127.0.0.1:4100")

    assert proxied_upstream_listed(httpx.URL("http://127.0.0.1:4100/v1")) is False


def test_concurrent_checks_during_replacement_see_a_consistent_list(allow_file: Path) -> None:
    """Every answer is a whole version of the file, never a torn or empty one."""
    ports = (4100, 4101)
    expected = {(frozenset(), frozenset({("http", "127.0.0.1", port)})) for port in ports}
    _replace(allow_file, f"http://127.0.0.1:{ports[0]}")
    seen: list[object] = []
    stop = threading.Event()

    def check() -> None:
        while not stop.is_set():
            allow = upstream_guard.allowlisted_destinations()
            if allow not in expected:
                seen.append(allow)

    threads = [threading.Thread(target=check) for _ in range(4)]
    for thread in threads:
        thread.start()
    for n in range(200):
        _replace(allow_file, f"http://127.0.0.1:{ports[n % 2]}")
    stop.set()
    for thread in threads:
        thread.join()

    assert seen == []


class _Upstream:
    """A loopback upstream that records which paths reached it."""

    def __init__(self) -> None:
        self.hits: list[str] = []
        hits = self.hits

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                hits.append(self.path)
                body = b'{"id":"msg_test","type":"message","role":"assistant","content":[]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                return

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _Upstream:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_a_running_proxy_admits_an_upstream_once_the_file_lists_it(allow_file: Path) -> None:
    """The scenario the file exists for: one app instance, no restart between requests."""
    _replace(allow_file, "http://127.0.0.1:1")
    app = create_app(
        ProxyConfig(
            host="127.0.0.1",
            port=_free_port(),
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
        )
    )
    request = {
        "model": "claude-test",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "hi"}],
    }

    with _Upstream() as upstream, TestClient(app) as client:
        headers = {"x-headroom-base-url": upstream.url, "x-api-key": "test"}
        refused = client.post("/v1/messages", headers=headers, json=request)
        assert refused.status_code == 400
        assert upstream.hits == []

        _replace(allow_file, upstream.url)
        admitted = client.post("/v1/messages", headers=headers, json=request)

    assert admitted.status_code == 200, admitted.text
    assert upstream.hits == ["/v1/messages"]


class TestCliOption:
    """``headroom proxy --allowed-base-urls-file`` hands the path to the guard."""

    def _invoke(self, args: list[str], env: dict[str, str | None]) -> tuple[Result, str | None]:
        seen: dict[str, str | None] = {}

        def fake_run_server(config: object, **kwargs: object) -> None:
            seen["file"] = os.environ.get(FILE_ENV)

        with patch("headroom.proxy.server.run_server", fake_run_server):
            result = CliRunner().invoke(
                main,
                ["proxy", "--port", str(_free_port()), *args],
                env={"HEADROOM_HOST": None, "HEADROOM_PORT": None, **env},
            )
        return result, seen.get("file")

    def test_the_option_reaches_the_guard_before_the_server_starts(self, tmp_path: Path) -> None:
        path = tmp_path / "allowed-base-urls"

        result, seen = self._invoke(["--allowed-base-urls-file", str(path)], {FILE_ENV: None})

        assert result.exit_code == 0, result.output
        assert seen == str(path)

    def test_a_relative_path_is_made_absolute(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()

        result, seen = self._invoke(["--allowed-base-urls-file", "allowed"], {FILE_ENV: None})

        assert result.exit_code == 0, result.output
        assert seen == os.path.join(os.getcwd(), "allowed")

    def test_the_environment_variable_is_the_option_s_default(self, tmp_path: Path) -> None:
        path = tmp_path / "from-env"

        result, seen = self._invoke([], {FILE_ENV: str(path)})

        assert result.exit_code == 0, result.output
        assert seen == str(path)

    def test_a_directory_is_refused(self, tmp_path: Path) -> None:
        result, seen = self._invoke(["--allowed-base-urls-file", str(tmp_path)], {FILE_ENV: None})

        assert result.exit_code == 2
        assert "is a directory" in result.output
        assert seen is None

    @pytest.mark.parametrize(
        ("args", "env"),
        [
            (["--allowed-base-urls-file", ""], {FILE_ENV: None}),
            (["--allowed-base-urls-file", "   "], {FILE_ENV: None}),
            ([], {FILE_ENV: "   "}),
            (["--allowed-base-urls-file", ""], {FILE_ENV: "/somewhere/else"}),
        ],
        ids=["blank-option", "spaces-option", "spaces-env", "blank-option-overrides-env"],
    )
    def test_a_blank_value_means_no_file(self, args: list[str], env: dict[str, str | None]) -> None:
        result, seen = self._invoke(args, env)

        assert result.exit_code == 0, result.output
        assert seen == ""

    @pytest.mark.parametrize("factory", ["create_app", "create_app_from_env"])
    def test_a_blank_option_overrides_a_stored_setting_through_the_app_factory(
        self, tmp_path: Path, factory: str
    ) -> None:
        """create_app re-applies stored settings with setdefault; the blank must survive that."""
        from headroom import settings_store
        from headroom.proxy import server

        settings_store.save({"allowed_base_urls_file": str(tmp_path / "stored")})
        seen: dict[str, str | None] = {}

        def run_server_through_the_factory(config: ProxyConfig, **kwargs: object) -> None:
            if factory == "create_app":
                server.create_app(config)
            else:
                server.create_app_from_env()
            seen["file"] = os.environ.get(FILE_ENV)
            seen["allows_public"] = str(is_safe_upstream_url("https://8.8.8.8/v1"))

        with patch("headroom.proxy.server.run_server", run_server_through_the_factory):
            result = CliRunner().invoke(
                main,
                ["proxy", "--port", str(_free_port()), "--allowed-base-urls-file", ""],
                env={"HEADROOM_HOST": None, "HEADROOM_PORT": None, FILE_ENV: None},
            )

        assert result.exit_code == 0, result.output
        assert seen["file"] == ""
        assert seen["allows_public"] == "True"

    def test_a_home_relative_path_is_expanded(self, tmp_path: Path) -> None:
        upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
        result, seen = self._invoke(
            ["--allowed-base-urls-file", "~/allowed"], {FILE_ENV: None, "HOME": str(tmp_path)}
        )

        assert result.exit_code == 0, result.output
        assert seen == str(tmp_path / "allowed")

    @_POSIX_USER
    def test_a_relative_option_with_the_working_directory_gone_is_a_clean_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        upstream_guard._RESOLVED_ALLOWLIST_PATHS.clear()
        gone = tmp_path / "gone"
        gone.mkdir()
        monkeypatch.chdir(gone)
        gone.rmdir()

        result, seen = self._invoke(["--allowed-base-urls-file", "allowed"], {FILE_ENV: None})

        assert result.exit_code == 1, result.output
        assert (
            "cannot resolve --allowed-base-urls-file 'allowed' against the working directory"
            in result.output
        )
        assert seen is None

    def test_the_option_is_in_the_help(self) -> None:
        result = CliRunner().invoke(main, ["proxy", "--help"])

        assert "--allowed-base-urls-file" in result.output
        assert "HEADROOM_ALLOWED_BASE_URLS_FILE" in result.output
        assert "missing or unreadable. A blank value means no file" in " ".join(
            result.output.split()
        )
