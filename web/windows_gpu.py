"""Adapter inventory keyed by the LUID used by Windows GPU counters."""
import ctypes as c
from ctypes import wintypes as w
from uuid import UUID


def adapters():
    class Luid(c.Structure):
        _fields_ = [('low', w.DWORD), ('high', w.LONG)]

    class Description(c.Structure):
        _fields_ = [('name', w.WCHAR * 128), ('vendor', w.UINT), ('device', w.UINT),
                    ('subsystem', w.UINT), ('revision', w.UINT), ('dedicated', c.c_size_t),
                    ('system', c.c_size_t), ('shared', c.c_size_t), ('luid', Luid)]

    def method(instance, slot, result, *arguments):
        table = c.cast(instance, c.POINTER(c.POINTER(c.c_void_p))).contents
        return c.WINFUNCTYPE(result, c.c_void_p, *arguments)(table[slot])

    factory = c.c_void_p()
    iid = c.create_string_buffer(UUID('7b7166ec-21c7-44ae-b21a-c9ae321ae369').bytes_le)
    if c.WinDLL('dxgi').CreateDXGIFactory(iid, c.byref(factory)):
        return []
    result = []
    try:
        enumerate_adapter = method(factory, 7, c.c_long, w.UINT, c.POINTER(c.c_void_p))
        for index in range(32):
            adapter = c.c_void_p()
            if enumerate_adapter(factory, index, c.byref(adapter)):
                break
            try:
                desc = Description()
                if not method(adapter, 8, c.c_long, c.POINTER(Description))(adapter, c.byref(desc)):
                    if desc.vendor != 0x1414:  # Microsoft software adapter
                        result.append((desc.vendor, (desc.luid.high & 0xffffffff, desc.luid.low),
                                       desc.name, desc.dedicated))
            finally:
                method(adapter, 2, w.ULONG)(adapter)
    finally:
        method(factory, 2, w.ULONG)(factory)
    return result
