import pytest
from cellprofiler_core.setting import Joiner, ValidationError


class TestJoiner:
    def test_parse(self):
        value = "[{'CSV Metadata': 'Well', 'Image Metadata': 'Well'}]"
        assert Joiner("Match metadata", value=value).parse() == [
            {"CSV Metadata": "Well", "Image Metadata": "Well"}
        ]

    def test_parse_legacy_unicode_and_none(self):
        value = "[{u'DNA': u'WellRow', u'DNACorr': None}]"
        assert Joiner("Match metadata", value=value).parse() == [
            {"DNA": "WellRow", "DNACorr": None}
        ]

    def test_parse_rejects_code(self, tmp_path):
        target = tmp_path / "pwned"
        code = f"open({str(target)!r}, 'w').write('pwned')"
        gadget = (
            "[c for c in ().__class__.__base__.__subclasses__() "
            "if c.__name__=='catch_warnings'][0]()._module.__builtins__"
        )
        payload = f"(lambda B: B['exec']({code!r}, {{'__builtins__': B}}))({gadget})"
        joiner = Joiner("Match metadata", value=payload)
        with pytest.raises(ValueError):
            joiner.parse()
        with pytest.raises(ValueError):
            joiner.test_valid(None)
        assert not target.exists()

    def test_default(self):
        joiner = Joiner("Match metadata")
        joiner.entities = {"A": ["Well", "Site"], "B": ["Well"]}
        assert joiner.default() == [{"A": "Well", "B": "Well"}]

    def test_build(self):
        joiner = Joiner("Match metadata")
        join = [{"A": "Well", "B": None}]
        joiner.build(join)
        assert joiner.parse() == join

    def test_build_string(self):
        join = [{"A": "Well", "B": "Well"}]
        assert Joiner.build_string(join) == str(join)

    def test_test_valid(self):
        joiner = Joiner("Match metadata")
        joiner.entities = {"A": ["Well"], "B": ["Well"]}
        with pytest.raises(ValidationError):
            joiner.test_valid(None)
        joiner.build([{"A": "Well", "B": "Well"}])
        joiner.test_valid(None)
        joiner.build([{"A": "Plate", "B": "Well"}])
        with pytest.raises(ValidationError):
            joiner.test_valid(None)
