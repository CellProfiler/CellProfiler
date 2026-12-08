from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from cellprofiler_core.utilities.image import image_resource


def test_image_resource_is_absolute_file_uri_independent_of_cwd(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("CELLPROFILER_BUILDING_DOCS", raising=False)
    monkeypatch.chdir(tmp_path)

    uri = image_resource("gear.png")

    parsed = urlparse(uri)
    assert parsed.scheme == "file"
    path = Path(url2pathname(unquote(parsed.path)))
    assert path.is_absolute()
    assert path.is_file()


def test_image_resource_documentation_path(monkeypatch):
    monkeypatch.setenv("CELLPROFILER_BUILDING_DOCS", "1")

    assert image_resource("gear.png") == "/images/gear.png"
    assert image_resource("a b.png") == "/images/a%20b.png"
