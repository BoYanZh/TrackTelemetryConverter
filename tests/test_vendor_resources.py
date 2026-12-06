"""The vendored LD reader must release header files on every exit path."""

from types import SimpleNamespace

import pytest

from track_telemetry_converter._vendor import ldparser


@pytest.mark.parametrize("invalid", [False, True])
def test_ld_header_handle_is_closed_after_parsing(tmp_path, monkeypatch, invalid):
    source = tmp_path / "header.ld"
    source.write_bytes(b"header")
    handles = []

    def parse_header(handle):
        handles.append(handle)
        assert handle.read() == b"header"
        if invalid:
            raise ValueError("bad header")
        return SimpleNamespace(meta_ptr=0)

    monkeypatch.setattr(ldparser.ldHead, "fromfile", parse_header)
    try:
        if invalid:
            with pytest.raises(ValueError, match="bad header"):
                ldparser.read_ldfile(str(source))
        else:
            _, channels = ldparser.read_ldfile(str(source))
            assert channels == []
        assert len(handles) == 1
        assert handles[0].closed
    finally:
        for handle in handles:
            handle.close()
