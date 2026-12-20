"""POSIX read-only mappings with origin-bound Safetensors byte views."""

from std.ffi import c_int, c_long, c_size_t, external_call
from std.sys import Endian

from safetensors.errors import SafeTensorError, SafeTensorErrorKind, make_error
from safetensors.format.checked import (
    checked_add_u64,
    checked_sub_u64,
    checked_u64_to_int,
)
from safetensors.format.model import SafeTensorMetadata
from safetensors.format.parser import DEFAULT_MAX_HEADER_BYTES
from safetensors.io._descriptor import _OwnedFile, _io_error
from safetensors.io._file import (
    _ValidatedFile,
    _open_validated_file,
    _require_file_length,
)
from safetensors.io._typed_view import (
    _require_exact_typed_dtype,
    _validate_typed_layout,
)


comptime _PROT_READ = 1
comptime _MAP_PRIVATE = 2


def _unmap(
    pointer: Optional[ImmPointer[UInt8, ImmUntrackedOrigin]], length: Int
):
    _ = external_call["munmap", c_int](pointer, c_size_t(length))


struct _ReadOnlyMapping(Movable):
    """An owned whole-file mapping released exactly once during destruction."""

    var _pointer: Pointer[UInt8, ImmUntrackedOrigin]
    var _length: Int

    def __init__(
        out self, file: _OwnedFile, length: Int
    ) raises SafeTensorError:
        # SAFETY: Keep the nullable result separate until both null and
        # MAP_FAILED have been checked. The mapping owns the complete range.
        var pointer = external_call[
            "mmap", Optional[ImmPointer[UInt8, ImmUntrackedOrigin]]
        ](
            Optional[Pointer[UInt8, MutUntrackedOrigin]](None),
            c_size_t(length),
            c_int(_PROT_READ),
            c_int(_MAP_PRIVATE),
            file.number,
            c_long(0),
        )
        if not pointer:
            # A mapping at address zero cannot back a Mojo pointer.
            _unmap(pointer, length)
            raise _io_error("file mapping returned address zero")
        if Int(pointer.value()) == -1:
            raise _io_error("file mapping failed")
        self._pointer = pointer.value()
        self._length = length

    def __deinit__(deinit self):
        _unmap(self._pointer, self._length)


struct MappedSafeTensorFile(Movable):
    """An owned read-only mapping with validated Safetensors metadata.

    The backing file must remain unchanged from the call that created this
    value until this value and every borrowed view are dead. External
    truncation can cause an operating-system fault when mapped memory is
    accessed.
    """

    var _opened: _ValidatedFile
    var _mapping: _ReadOnlyMapping

    def __init__(
        out self,
        var opened: _ValidatedFile,
        var mapping: _ReadOnlyMapping,
    ):
        """Internal hook for state created by map_safetensors."""
        self._opened = opened^
        self._mapping = mapping^

    def metadata(self) -> SafeTensorMetadata:
        """Returns a validated metadata copy for the mapped file."""
        return self._opened.metadata.copy()

    def file_length(self) -> UInt64:
        """Returns the complete file length observed during mapping."""
        return self._opened.file_length

    def tensor_bytes[
        origin: ImmOrigin
    ](
        ref[origin] self,
        name: String,
    ) raises SafeTensorError -> Span[
        UInt8, origin
    ]:
        """Returns an immutable zero-copy view of one tensor's wire bytes.

        The returned span cannot remain usable after this mapping owner is
        consumed. The backing file must not be modified while the span is used.
        """
        var info = self._opened.metadata.info(name)
        var absolute_begin = checked_add_u64(
            self._opened.metadata.data_start(), info.begin
        )
        var absolute_end = checked_add_u64(
            self._opened.metadata.data_start(), info.end
        )
        if absolute_end < absolute_begin:
            raise make_error(
                SafeTensorErrorKind.INVALID_OFFSETS,
                "mapped tensor range ends before it begins",
            )
        var absolute_length = checked_sub_u64(absolute_end, absolute_begin)
        if absolute_length != info.byte_length:
            raise make_error(
                SafeTensorErrorKind.INVALID_OFFSETS,
                "mapped tensor range disagrees with validated byte length",
            )
        if absolute_end > self._opened.file_length:
            raise make_error(
                SafeTensorErrorKind.INVALID_OFFSETS,
                "mapped tensor range extends beyond the opened file",
            )
        if absolute_end > UInt64(self._mapping._length):
            raise make_error(
                SafeTensorErrorKind.INVALID_OFFSETS,
                "mapped tensor range extends beyond the mapped region",
            )

        var begin_index = checked_u64_to_int(absolute_begin)
        var byte_length = checked_u64_to_int(info.byte_length)
        _require_file_length(self._opened.file, self._opened.file_length)

        var pointer_offset = begin_index
        if byte_length == 0:
            pointer_offset = 0
        var pointer = self._mapping._pointer.unsafe_offset(
            pointer_offset
        ).unsafe_origin_cast[origin]()
        return Span[UInt8, origin](unsafe_ptr=pointer, length=byte_length)

    def tensor_view[
        origin: ImmOrigin,
        //,
        dtype: DType,
    ](
        ref[origin] self,
        name: String,
    ) raises SafeTensorError -> Span[
        Scalar[dtype], origin
    ]:
        """Returns an exact immutable zero-copy native scalar view.

        The requested dtype must match a supported wire dtype. Non-empty views
        additionally require compatible native byte order and actual alignment.
        """
        var info = self._opened.metadata.info(name)
        _require_exact_typed_dtype[dtype](info.dtype)
        var raw = self.tensor_bytes(name)
        var element_count = _validate_typed_layout[dtype](
            info.element_count,
            info.byte_length,
            len(raw),
            Int(raw.unsafe_ptr()),
            Endian.native() == .little,
        )
        var pointer = raw.unsafe_ptr().unsafe_bitcast[Scalar[dtype]]()
        return Span[Scalar[dtype], origin](
            unsafe_ptr=pointer,
            length=element_count,
        )


def map_safetensors(
    path: String,
    max_header_bytes: UInt64 = DEFAULT_MAX_HEADER_BYTES,
    strict: Bool = False,
) raises SafeTensorError -> MappedSafeTensorFile:
    """Fully validates and maps a file under the selected header policy.

    Strict mode additionally requires canonical boundary whitespace and a
    closed tensor descriptor schema.

    The caller must keep the backing file unchanged from before this call
    begins until the returned owner and every view borrowed from it are dead.
    """
    var opened = _open_validated_file(path, max_header_bytes, strict)
    var mapping_length = checked_u64_to_int(opened.file_length)
    var mapping = _ReadOnlyMapping(opened.file, mapping_length)
    _require_file_length(opened.file, opened.file_length)
    return MappedSafeTensorFile(opened^, mapping^)
