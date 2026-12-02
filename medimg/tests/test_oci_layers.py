"""Layer merging of the HF Jobs vLLM-environment pull, on synthetic gzip layers (no network, no Halo image):
``python -m pytest medimg/tests/test_oci_layers.py -q`` from the repository root."""

import io
import tarfile

from medimg.rl.oci_layers import extract_layers


def _layer(path, entries):
    """``entries``: (name, bytes) for a file, (name, None) for a directory, (name, "->target") for a hard link."""
    with tarfile.open(path, "w:gz") as tar:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            elif isinstance(data, str):
                info.type = tarfile.LNKTYPE
                info.linkname = data.removeprefix("->")
                tar.addfile(info)
            else:
                info.size = len(data)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(data))
    return path


def test_upper_layer_wins_and_whiteouts_delete(tmp_path):
    lower = _layer(
        tmp_path / "0.tar.gz",
        [
            ("usr/lib/pkg", None),
            ("usr/lib/pkg/a.py", b"old a"),
            ("usr/lib/pkg/b.py", b"b"),
            ("usr/lib/pkg/gone", None),
            ("usr/lib/pkg/gone/c.py", b"c"),
            ("usr/lib/other.py", b"outside the prefix"),
        ],
    )
    upper = _layer(
        tmp_path / "1.tar.gz",
        [("usr/lib/pkg/a.py", b"new a"), ("usr/lib/pkg/.wh.b.py", b""), ("usr/lib/pkg/.wh.gone", b"")],
    )
    dest = tmp_path / "out"
    extract_layers([lower, upper], dest, ("usr/lib/pkg",))
    assert (dest / "usr/lib/pkg/a.py").read_bytes() == b"new a"
    assert not (dest / "usr/lib/pkg/b.py").exists()
    assert not (dest / "usr/lib/pkg/gone").exists()
    assert not (dest / "usr/lib/other.py").exists()


def test_opaque_directory_hides_only_lower_layers(tmp_path):
    lower = _layer(tmp_path / "0.tar.gz", [("opt/x", None), ("opt/x/stale.py", b"stale")])
    upper = _layer(tmp_path / "1.tar.gz", [("opt/x", None), ("opt/x/.wh..wh..opq", b""), ("opt/x/fresh.py", b"f")])
    dest = tmp_path / "out"
    extract_layers([lower, upper], dest, ("opt/x",))
    assert sorted(p.name for p in (dest / "opt/x").iterdir()) == ["fresh.py"]


def test_hard_link_to_a_target_outside_the_prefix_is_copied(tmp_path):
    layer = _layer(tmp_path / "0.tar.gz", [("bin/real", b"payload"), ("opt/tool", "->bin/real")])
    dest = tmp_path / "out"
    extract_layers([layer], dest, ("opt",))
    assert (dest / "opt/tool").read_bytes() == b"payload"
    assert not (dest / "bin").exists()
