"""``benchmarks.fetch``: what is fetched, and what is refused."""
import hashlib
import zipfile

import pytest

from benchmarks import fetch


@pytest.fixture
def source(tmp_path, monkeypatch):
    """A folder that plays the outside world, and a function that lists files with the contents they should have."""
    outside = tmp_path / "outside"
    outside.mkdir()

    def lists(**contents: bytes) -> None:
        monkeypatch.setattr(fetch, "FILES", {name: fetch.File((outside / name).as_uri(), "2020-01-01", len(content), hashlib.sha256(content).hexdigest()) for name, content in contents.items()})

    return outside, tmp_path / "in", lists


def test_a_file_is_fetched_once(source):
    outside, folder, lists = source
    (outside / "a").write_bytes(b"first")
    lists(a=b"first")
    assert fetch.fetch(folder, ["a"]) == {"a": folder / "a"} and (folder / "a").read_bytes() == b"first"
    (outside / "a").unlink()
    assert fetch.fetch(folder, ["a"]) == {"a": folder / "a"} and [path.name for path in folder.iterdir()] == ["a"]


def test_a_file_that_is_gone_or_another_is_named_and_the_rest_is_still_fetched(source):
    outside, folder, lists = source
    (outside / "changed").write_bytes(b"new")
    (outside / "good").write_bytes(b"good")
    lists(gone=b"any", changed=b"old", good=b"good")
    with pytest.raises(SystemExit) as stopped:
        fetch.fetch(folder, fetch.FILES)
    gone, changed = str(stopped.value).splitlines()
    assert gone.startswith("gone: ") and "can't be fetched" in gone and changed.startswith("changed: ") and "no longer the file of 2020-01-01" in changed
    assert sorted(path.name for path in folder.iterdir()) == ["changed.partial", "good"]


def test_a_damaged_copy_is_refused_and_left_alone(source):
    outside, folder, lists = source
    (outside / "a").write_bytes(b"first")
    folder.mkdir()
    (folder / "a").write_bytes(b"fir")
    lists(a=b"first")
    with pytest.raises(SystemExit, match="Move it away"):
        fetch.fetch(folder, ["a"])
    assert (folder / "a").read_bytes() == b"fir"


def test_one_file_is_unpacked_from_a_zip(source, monkeypatch):
    outside, folder, lists = source
    with zipfile.ZipFile(outside / "maps", "w") as archive:
        archive.writestr("maps_of/one", "22 . 0 1")
        archive.writestr("maps_of/two", "21 . 0 1")
    lists(maps=(outside / "maps").read_bytes())
    monkeypatch.setitem(fetch.FILES, "maps", fetch.FILES["maps"]._replace(member="maps_of/one"))
    for _ in range(2):
        assert fetch.fetch(folder, ["maps"])["maps"].read_text() == "22 . 0 1"
    assert not (folder / "maps_of" / "two").exists()
