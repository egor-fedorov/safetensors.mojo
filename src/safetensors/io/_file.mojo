"""Shared validated-file ownership and local I/O helpers."""

from safetensors.errors import SafeTensorError, SafeTensorErrorKind, make_error
from safetensors.format.checked import (
    checked_add_u64,
    checked_sub_u64,
    checked_u64_to_int,
)
from safetensors.format.model import SafeTensorMetadata
from safetensors.format.parser import (
    DEFAULT_MAX_HEADER_BYTES,
    decode_header_length,
    parse_metadata_from_header,
)
from safetensors.io._descriptor import (
    _OwnedFile,
    _io_error,
    _open_path,
    _read_exact_at,
)
from safetensors.io._file_status import _descriptor_state


def _file_length(file: _OwnedFile) raises SafeTensorError -> UInt64:
    return _descriptor_state(file, SafeTensorErrorKind.IO_ERROR).length


def _require_file_length(
    file: _OwnedFile, expected: UInt64
) raises SafeTensorError:
    if _file_length(file) != expected:
        raise _io_error("file length changed after metadata validation")


def _read_owned_exact(
    file: _OwnedFile,
    offset: UInt64,
    size: Int,
    short_read_kind: SafeTensorErrorKind,
    short_read_message: String,
) raises SafeTensorError -> List[UInt8]:
    var contents = List[UInt8](length=size, fill=0)
    _read_exact_at(file, offset, contents, short_read_kind, short_read_message)
    return contents^


struct _ValidatedFile(Movable):
    """An owned file handle paired with metadata validated from that handle."""

    var file: _OwnedFile
    var metadata: SafeTensorMetadata
    var file_length: UInt64

    def __init__(
        out self,
        var file: _OwnedFile,
        var metadata: SafeTensorMetadata,
        file_length: UInt64,
    ):
        self.file = file^
        self.metadata = metadata^
        self.file_length = file_length


def _validate_open_file(
    var file: _OwnedFile,
    max_header_bytes: UInt64 = DEFAULT_MAX_HEADER_BYTES,
    strict: Bool = False,
) raises SafeTensorError -> _ValidatedFile:
    """Validates metadata from one already-open owned file descriptor."""
    var file_length = _file_length(file)
    if file_length < 8:
        raise make_error(
            SafeTensorErrorKind.HEADER_TOO_SMALL,
            "at least 8 bytes are required for the header length prefix",
        )

    var prefix = _read_owned_exact(
        file,
        0,
        8,
        SafeTensorErrorKind.HEADER_TOO_SMALL,
        "the header length prefix was truncated while opening the file",
    )
    var header_length = decode_header_length(prefix)
    if header_length > max_header_bytes:
        raise make_error(
            SafeTensorErrorKind.HEADER_TOO_LARGE,
            "declared header length exceeds the configured limit",
        )

    var data_start: UInt64
    try:
        data_start = checked_add_u64(8, header_length)
    except:
        raise make_error(
            SafeTensorErrorKind.INVALID_HEADER_LENGTH,
            "header length overflows the file offset",
        )
    if data_start > file_length:
        raise make_error(
            SafeTensorErrorKind.INVALID_HEADER_LENGTH,
            "declared header extends beyond the opened file",
        )

    var header_size: Int
    try:
        header_size = checked_u64_to_int(header_length)
    except:
        raise make_error(
            SafeTensorErrorKind.INVALID_HEADER_LENGTH,
            "header length does not fit the native index type",
        )

    var header = _read_owned_exact(
        file,
        8,
        header_size,
        SafeTensorErrorKind.INVALID_HEADER_LENGTH,
        "the declared header was truncated while opening the file",
    )
    var data_length = checked_sub_u64(file_length, data_start)
    var metadata = parse_metadata_from_header(
        header, data_length, data_start, strict
    )

    _require_file_length(file, file_length)

    return _ValidatedFile(file^, metadata^, file_length)


def _open_validated_file(
    path: String,
    max_header_bytes: UInt64 = DEFAULT_MAX_HEADER_BYTES,
    strict: Bool = False,
) raises SafeTensorError -> _ValidatedFile:
    """Opens one descriptor and validates metadata read from that descriptor."""
    var file = _open_path(path)
    return _validate_open_file(file^, max_header_bytes, strict)
