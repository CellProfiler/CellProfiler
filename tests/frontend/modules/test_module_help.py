import importlib
import io

import cellprofiler.modules
import docutils.core
import docutils.utils
import pytest
from cellprofiler_core.constants.modules import builtin_modules as core_builtin_modules

BUILTIN_MODULES = sorted(
    [
        (f"cellprofiler_core.modules.{module}", class_name)
        for module, class_name in core_builtin_modules.items()
    ]
    + [
        (f"cellprofiler.modules.{module}", class_name)
        for module, class_name in cellprofiler.modules.builtin_modules.items()
    ],
    key=lambda item: item[1],
)


def rst_problems(source):
    warnings = io.StringIO()
    docutils.core.publish_doctree(
        source,
        settings_overrides={
            "warning_stream": warnings,
            "report_level": docutils.utils.Reporter.WARNING_LEVEL,
            "halt_level": docutils.utils.Reporter.SEVERE_LEVEL + 1,
        },
    )
    return warnings.getvalue()


@pytest.mark.parametrize(
    ("module_path", "class_name"),
    BUILTIN_MODULES,
    ids=[class_name for _, class_name in BUILTIN_MODULES],
)
def test_module_help_is_valid_rst(module_path, class_name):
    module = getattr(importlib.import_module(module_path), class_name)()

    sources = [("module doc", module.__doc__)]
    for setting in module.help_settings():
        sources.append((f"setting {setting.text!r} text", setting.text))
        sources.append((f"setting {setting.text!r} doc", setting.doc))

    problems = {
        label: rst_problems(source)
        for label, source in sources
        if isinstance(source, str)
    }
    failures = [f"{label}:\n{output}" for label, output in problems.items() if output]
    assert not failures, "\n".join(failures)
