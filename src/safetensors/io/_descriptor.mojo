"""Ownership and POSIX operations for local archive descriptors."""

from std.ffi import c_int, c_ssize_t, external_call
from std.io import FileDescriptor, RawFileDescriptor
from std.sys._libc_errno import ErrNo, get_errno

from safetensors.errors import SafeTensorError, SafeTensorErrorKind, make_error
from safetensors.format.checked import checked_add_u64, checked_u64_to_int
from safetensors.io._platform import _O_CLOEXEC, _O_NONBLOCK, _O_RDONLY


def _io_error(message: String) -> SafeTensorError:
    return make_error(SafeTensorErrorKind.IO_ERROR, message)


struct _OwnedFile(Movable):
    """Owns the exact descriptor returned by open or openat."""

    var _fd: FileDescriptor
    # Keep the original C argument alongside the sole owner. Passing a Mojo
    # BorrowedFileDescriptor struct directly to C lowers to i64 on Darwin arm64,
    # where POSIX expects i32. Helpers borrow the owner for the entire call.
    var number: c_int

    def __init__(out self, *, unsafe_fd: c_int):
        # SAFETY: Callers transfer a fresh, nonnegative descriptor exactly once.
        self._fd = FileDescriptor(unsafe_raw_fd=RawFileDescriptor(unsafe_fd))
        self.number = unsafe_fd

    def __deinit__(deinit self):
        try:
            self._fd^.close()
        except:
            pass

    def close(deinit self) raises SafeTensorError:
        """Consume the owner and report close errors before publication."""
        try:
            self._fd^.close()
        except:
            raise _io_error("file close failed")


def _open_path(
    path: String, flags: Int = _O_RDONLY | _O_NONBLOCK | _O_CLOEXEC
) raises SafeTensorError -> _OwnedFile:
    """Follow trusted paths without blocking on FIFOs.

    Readers check the regular file type when querying the initial length or
    shard identity. Directory anchors instead request O_DIRECTORY.
    """
    if "\x00" in path:
        raise _io_error("trusted path contains an embedded NUL byte")
    var owned_path = path
    var fd = external_call["open", c_int, num_fixed_args=2](
        owned_path.as_c_string_span(), c_int(flags), c_int(0)
    )
    if fd < 0:
        raise _io_error("file open failed")
    return _OwnedFile(unsafe_fd=fd)


def _io_chunk_size(remaining: Int) -> Int:
    # Darwin rejects requests above INT_MAX. Linux may return shorter counts.
    return min(remaining, Int(c_int.max))


def _read_exact_at(
    file: _OwnedFile,
    offset: UInt64,
    destination: MutSpan[UInt8, _],
    short_read_kind: SafeTensorErrorKind,
    short_read_message: String,
) raises SafeTensorError:
    """Fill a bounded buffer without changing the open file's cursor."""
    var filled = 0
    while filled < len(destination):
        var position = checked_u64_to_int(
            checked_add_u64(offset, UInt64(filled))
        )
        var size = _io_chunk_size(len(destination) - filled)
        # SAFETY: The span has at least size writable bytes starting at filled.
        var count = external_call["pread", c_ssize_t](
            file.number,
            destination[filled:].unsafe_ptr(),
            size,
            Int64(position),
        )
        if count < 0:
            if get_errno() == ErrNo.EINTR:
                continue
            raise _io_error("file read failed")
        if count == 0:
            raise make_error(short_read_kind, short_read_message)
        if Int(count) > size:
            raise _io_error("file read returned an invalid byte count")
        filled += Int(count)


def _write_all_at(
    file: _OwnedFile, offset: UInt64, data: ImmSpan[UInt8, _]
) raises SafeTensorError:
    """Write one planned range, retrying interruptions and short writes."""
    var written = 0
    while written < len(data):
        var position = checked_u64_to_int(
            checked_add_u64(offset, UInt64(written))
        )
        var size = _io_chunk_size(len(data) - written)
        # SAFETY: The span has at least size readable bytes starting at written.
        var count = external_call["pwrite", c_ssize_t](
            file.number, data[written:].unsafe_ptr(), size, Int64(position)
        )
        if count < 0:
            if get_errno() == ErrNo.EINTR:
                continue
            raise _io_error("temporary file write failed")
        if count == 0 or Int(count) > size:
            raise _io_error(
                "temporary file write returned an invalid byte count"
            )
        written += Int(count)
