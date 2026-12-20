"""POSIX descriptor ownership and transfer boundaries."""

from std.ffi import c_int, c_ssize_t, external_call
from std.pathlib import Path
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from temp_support import TestDirectory

from safetensors import SafeTensorErrorKind
from safetensors.io._atomic_file import _AtomicFile, _open_exclusive
from safetensors.io._descriptor import (
    _OwnedFile,
    _io_chunk_size,
    _open_path,
    _read_exact_at,
)
from safetensors.io._file import _file_length


def test_positional_read_preserves_cursor_and_reports_short_read() raises:
    with TestDirectory() as parent:
        var path = parent + "/input"
        Path(path).write_bytes([UInt8(10), 20, 30])
        var file = _open_path(path)
        var output = [UInt8(0), 0]
        var kind = SafeTensorErrorKind.INVALID_HEADER_LENGTH
        _read_exact_at(file, 1, output, kind, "short header")
        assert_equal(output, [UInt8(20), 30])
        # A non-positional read must still see byte zero.
        var first = UInt8(0)
        var count = external_call["read", c_ssize_t](
            file.number, Pointer(to=first), Int(1)
        )
        assert_equal(count, 1)
        assert_equal(first, UInt8(10))

        var raised = False
        try:
            _read_exact_at(file, 2, output, kind, "short header")
        except error:
            raised = True
            assert_equal(error.kind, kind)
            assert_equal(error.message, "short header")
        assert_true(raised)
        assert_equal(output[0], UInt8(30))


def test_large_transfers_respect_the_system_call_limit() raises:
    var limit = Int(c_int.max)
    assert_equal(_io_chunk_size(0), 0)
    assert_equal(_io_chunk_size(limit - 1), limit - 1)
    assert_equal(_io_chunk_size(limit), limit)
    assert_equal(_io_chunk_size(limit + 1), limit)
    assert_equal(_io_chunk_size(Int.max), limit)


def _abandon_file(path: String) raises -> c_int:
    var fd = _open_exclusive(path)
    assert_true(fd >= 0)
    var file = _OwnedFile(unsafe_fd=fd)
    var moved = file^
    assert_equal(_file_length(moved), UInt64(0))
    return fd


def test_moved_owner_releases_descriptor_at_scope_exit() raises:
    with TestDirectory() as parent:
        var fd = _abandon_file(parent + "/owned")
        var flags = external_call["fcntl", c_int, num_fixed_args=2](
            fd, c_int(1)
        )
        assert_equal(flags, -1)


def _fail_write(destination: String, temporary: String) raises:
    Path(temporary).write_bytes([UInt8(0)])
    var file = _open_path(temporary)
    var transaction = _AtomicFile(destination, temporary, file^)
    var raised = False
    try:
        transaction.write_all_at(0, [UInt8(9)])
    except error:
        raised = True
        assert_equal(error.kind, SafeTensorErrorKind.IO_ERROR)
    assert_true(raised)


def _fail_close(destination: String, temporary: String) raises:
    var fd = _open_exclusive(temporary)
    assert_true(fd >= 0)
    var file = _OwnedFile(unsafe_fd=fd)
    var transaction = _AtomicFile(destination, temporary, file^)
    # Inject EBADF at commit without opening another file in between.
    var result = external_call["close", c_int](fd)
    var raised = False
    try:
        transaction.commit()
    except error:
        raised = True
        assert_equal(error.kind, SafeTensorErrorKind.IO_ERROR)
        assert_false(transaction._file)
    assert_equal(result, 0)
    assert_true(raised)


def test_io_failures_clean_temporary_and_preserve_destination() raises:
    with TestDirectory() as parent:
        var destination = parent + "/existing"
        var temporary = parent + "/sibling"
        Path(destination).write_bytes([UInt8(1), 2])
        _fail_write(destination, temporary)
        assert_false(Path(temporary).exists())
        assert_equal(Path(destination).read_bytes(), [UInt8(1), 2])
        _fail_close(destination, temporary)
        assert_false(Path(temporary).exists())
        assert_equal(Path(destination).read_bytes(), [UInt8(1), 2])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
