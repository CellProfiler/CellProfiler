from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from cellprofiler.gui.help import content


def test_image_resource_is_absolute_file_uri_independent_of_cwd(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("CELLPROFILER_BUILDING_DOCS", raising=False)
    monkeypatch.chdir(tmp_path)

    uri = content.image_resource("UnmixColors.png")

    parsed = urlparse(uri)
    assert parsed.scheme == "file"
    path = Path(url2pathname(unquote(parsed.path)))
    assert path.is_absolute()
    assert path.is_file()
    assert path == content.image_resource_path("UnmixColors.png")


def test_image_resource_documentation_path(monkeypatch):
    monkeypatch.setenv("CELLPROFILER_BUILDING_DOCS", "1")

    assert content.image_resource("UnmixColors.png") == "/images/UnmixColors.png"
    assert content.image_resource("a b.png") == "/images/a%20b.png"


def test_image_resource_dataUrl(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    data_url = content.image_resource_dataUrl("UnmixColors.png")

    assert data_url.startswith("data:image/png;base64,")
