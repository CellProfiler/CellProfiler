from unittest.mock import Mock

import pytest
from cellprofiler.gui.cpframe import PipelineController  # avoids a circular import
from cellprofiler_core.module import Module
from cellprofiler_core.pipeline import Pipeline


def make_module(name, enabled=True):
    module = Module()
    module.module_name = name
    module.create_settings = lambda: None
    module.settings = list
    module.enabled = enabled
    return module


def make_controller(modules):
    pipeline = Pipeline()
    pipeline.init_modules()
    for module in modules:
        module.set_module_num(len(pipeline.modules(False)) + 1)
        pipeline.add_module(module)
    controller = PipelineController.__new__(PipelineController)  # skips the gui setup
    controller._PipelineController__pipeline = pipeline
    controller._PipelineController__analysis = None
    controller._PipelineController__setting_errors = {}
    controller._PipelineController__frame = Mock()
    controller.exit_test_mode = Mock()
    return controller, pipeline


def module_names(pipeline):
    return [m.module_name for m in pipeline.modules(False) if not m.is_input_module()]


def is_menu_item_enabled(controller):
    event = Mock()
    controller.on_update_remove_disabled_modules(event)
    return event.Enable.call_args.args[0]


def test_removes_only_disabled_modules():
    controller, pipeline = make_controller(
        [
            make_module("A"),
            make_module("B", enabled=False),
            make_module("C", enabled=False),  # two in a row
            make_module("D"),
            make_module("E", enabled=False),
        ]
    )
    controller.on_remove_disabled_modules(None)
    assert module_names(pipeline) == ["A", "D"]
    numbers = [m.module_num for m in pipeline.modules(False)]
    assert numbers == list(range(1, len(numbers) + 1))
    controller.exit_test_mode.assert_called_once()


def test_one_undo_restores_every_module():
    controller, pipeline = make_controller(
        [make_module("A", enabled=False), make_module("B"), make_module("C", False)]
    )
    controller.on_remove_disabled_modules(None)
    assert pipeline.undo_action() == "Remove disabled modules"
    pipeline.undo()
    assert module_names(pipeline) == ["A", "B", "C"]
    assert [m.enabled for m in pipeline.modules(False)[-3:]] == [False, True, False]


def test_keeps_disabled_input_modules():
    controller, pipeline = make_controller([make_module("A", enabled=False)])
    images = pipeline.modules(False)[0]
    images.enabled = False
    controller.on_remove_disabled_modules(None)
    assert images in pipeline.modules(False)
    assert module_names(pipeline) == []


@pytest.mark.parametrize("enabled", [True, False])
def test_menu_item_needs_a_disabled_module(enabled):
    controller, _ = make_controller([make_module("A", enabled=enabled)])
    assert is_menu_item_enabled(controller) is not enabled


def test_nothing_is_removed_during_analysis(monkeypatch):
    controller, pipeline = make_controller([make_module("A", enabled=False)])
    controller._PipelineController__analysis = object()
    monkeypatch.setattr("wx.MessageBox", Mock())
    assert not is_menu_item_enabled(controller)
    controller.on_remove_disabled_modules(None)
    assert module_names(pipeline) == ["A"]
