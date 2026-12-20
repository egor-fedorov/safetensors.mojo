"""Descriptor opens shared by single-file and sharded readers."""

from std.ffi import c_int, external_call
from std.sys._libc_errno import ErrNo, get_errno

from safetensors.errors import SafeTensorError, SafeTensorErrorKind, make_error
from safetensors.io._file_status import _descriptor_state, _index_symlink_error
from safetensors.io._platform import (
    _AT_FDCWD,
    _O_CLOEXEC,
    _O_NONBLOCK,
    _O_RDONLY,
)


def _contains_nul(value: String) -> Bool:
    for byte in value.as_bytes():
        if byte == 0:
            return True
    return False


def _open_at(
    directory_fd: Int,
    name: String,
    flags: Int,
    nofollow_is_path_traversal: Bool = False,
) raises SafeTensorError -> FileHandle:
    if _contains_nul(name):
        raise make_error(
            SafeTensorErrorKind.IO_ERROR,
            "trusted path contains an embedded NUL byte",
        )
    var owned_name = name
    var descriptor = external_call["openat", c_int, num_fixed_args=3](
        c_int(directory_fd),
        owned_name.as_c_string_span(),
        c_int(flags),
    )
    if descriptor < 0:
        var error_number = get_errno()
        if nofollow_is_path_traversal and error_number == ErrNo.ELOOP:
            raise _index_symlink_error()
        raise make_error(SafeTensorErrorKind.IO_ERROR, "file open failed")

    var file = FileHandle()
    file.handle = Int(descriptor)
    return file^


def _open_trusted_regular(path: String) raises SafeTensorError -> FileHandle:
    """Opens a caller-trusted path, following symlinks but never blocking."""
    var file = _open_at(
        _AT_FDCWD,
        path,
        _O_RDONLY | _O_NONBLOCK | _O_CLOEXEC,
    )
    _ = _descriptor_state(file, SafeTensorErrorKind.IO_ERROR)
    return file^
