from collections import OrderedDict

import pytest
import torch.nn as nn

from diffusion_policy.common.pytorch_util import replace_submodules


def make_model(layout, first, second):
    if layout == "sequential":
        return nn.Sequential(first, second), ("0", "1")
    if layout == "named_sequential":
        return nn.Sequential(OrderedDict([("left", first), ("right", second)])), (
            "left",
            "right",
        )
    if layout == "module_dict":
        return nn.ModuleDict({"left": first, "right": second}), ("left", "right")

    model = nn.Module()
    if layout == "module_list":
        model.parts = nn.ModuleList([first, second])
        paths = ("parts.0", "parts.1")
    elif layout == "nested":
        model.left = nn.Sequential(first)
        model.right = nn.ModuleDict({"branch": second})
        paths = ("left.0", "right.branch")
    elif layout == "shared_container":
        assert first is second
        model.left = nn.Sequential(first)
        model.right = model.left
        paths = ("left.0", "right.0")
    else:
        assert layout == "attributes"
        model.left = first
        model.right = second
        paths = ("left", "right")
    return model, paths


class GroupNormFactory:
    def __init__(self):
        self.calls = []

    def __call__(self, module):
        assert isinstance(module, nn.BatchNorm2d)
        self.calls.append(module)
        return nn.GroupNorm(num_groups=1, num_channels=module.num_features)


@pytest.mark.parametrize(
    "layout",
    [
        "attributes",
        "sequential",
        "named_sequential",
        "module_list",
        "module_dict",
        "nested",
        "shared_container",
    ],
)
def test_shared_modules_keep_one_replacement(layout):
    original = nn.BatchNorm2d(2)
    model, paths = make_model(layout, original, original)
    factory = GroupNormFactory()

    result = replace_submodules(model, lambda m: isinstance(m, nn.BatchNorm2d), factory)

    first = result.get_submodule(paths[0])
    second = result.get_submodule(paths[1])
    assert result is model
    assert isinstance(first, nn.GroupNorm)
    assert first is second
    assert first.weight is second.weight
    assert factory.calls == [original]
    assert not any(isinstance(module, nn.BatchNorm2d) for module in result.modules())
    if layout == "shared_container":
        assert result.left is result.right


@pytest.mark.parametrize(
    "layout",
    [
        "attributes",
        "sequential",
        "named_sequential",
        "module_list",
        "module_dict",
        "nested",
    ],
)
def test_distinct_modules_keep_distinct_replacements(layout):
    first_original = nn.BatchNorm2d(2)
    second_original = nn.BatchNorm2d(2)
    model, paths = make_model(layout, first_original, second_original)
    factory = GroupNormFactory()

    result = replace_submodules(model, lambda m: isinstance(m, nn.BatchNorm2d), factory)

    first = result.get_submodule(paths[0])
    second = result.get_submodule(paths[1])
    assert result is model
    assert isinstance(first, nn.GroupNorm)
    assert isinstance(second, nn.GroupNorm)
    assert first is not second
    assert factory.calls == [first_original, second_original]


class MatchedModule(nn.Module):
    pass


class ReplacementContainer(nn.Module):
    def __init__(self, child):
        super().__init__()
        self.child = child


@pytest.mark.parametrize("alias", [False, True])
def test_matching_children_retained_by_parent_replacement_are_replaced(alias):
    model = nn.Module()
    parent = MatchedModule()
    child = MatchedModule()
    parent.child = child
    model.parent = parent
    if alias:
        model.other = parent
    calls = []

    def factory(module):
        calls.append(module)
        if module is parent:
            return ReplacementContainer(child)
        assert module is child
        return nn.Identity()

    result = replace_submodules(model, lambda m: isinstance(m, MatchedModule), factory)

    assert isinstance(result.parent, ReplacementContainer)
    assert isinstance(result.parent.child, nn.Identity)
    assert calls == [parent, child]
    if alias:
        assert result.parent is result.other


def test_new_matching_child_at_retained_path_is_replaced():
    model = nn.Module()
    parent = MatchedModule()
    parent.child = MatchedModule()
    model.parent = parent
    new_child = MatchedModule()
    calls = []

    def factory(module):
        calls.append(module)
        if module is parent:
            return ReplacementContainer(new_child)
        assert module is new_child
        return nn.Identity()

    result = replace_submodules(model, lambda m: isinstance(m, MatchedModule), factory)

    assert isinstance(result.parent.child, nn.Identity)
    assert calls == [parent, new_child]


def test_nonmatching_child_created_by_parent_is_not_replaced():
    model = nn.Module()
    parent = MatchedModule()
    parent.child = MatchedModule()
    model.parent = parent
    new_child = nn.ReLU()
    calls = []

    def factory(module):
        calls.append(module)
        assert module is parent
        return ReplacementContainer(new_child)

    result = replace_submodules(model, lambda m: isinstance(m, MatchedModule), factory)

    assert result.parent.child is new_child
    assert calls == [parent]


@pytest.mark.parametrize("alias", [False, True])
def test_matching_parent_replacement_does_not_visit_removed_children(alias):
    model = nn.Module()
    parent = MatchedModule()
    parent.child = MatchedModule()
    model.parent = parent
    if alias:
        model.other = parent
    calls = []

    def factory(module):
        calls.append(module)
        return nn.Identity()

    result = replace_submodules(model, lambda m: isinstance(m, MatchedModule), factory)

    assert isinstance(result.parent, nn.Identity)
    assert calls == [parent]
    if alias:
        assert result.parent is result.other


def test_matching_parent_does_not_hide_independent_sibling_prefix():
    model = nn.Module()
    model.a = MatchedModule()
    model.a.child = MatchedModule()
    model.ab = MatchedModule()
    originals = [model.a, model.ab]
    calls = []

    def factory(module):
        calls.append(module)
        return nn.Identity()

    result = replace_submodules(model, lambda m: isinstance(m, MatchedModule), factory)

    assert isinstance(result.a, nn.Identity)
    assert isinstance(result.ab, nn.Identity)
    assert result.a is not result.ab
    assert calls == originals


def test_child_alias_outside_replaced_parent_is_still_replaced():
    model = nn.Module()
    model.parent = MatchedModule()
    model.parent.child = MatchedModule()
    model.external = model.parent.child
    originals = [model.parent, model.external]
    calls = []

    def factory(module):
        calls.append(module)
        return nn.Identity()

    result = replace_submodules(model, lambda m: isinstance(m, MatchedModule), factory)

    assert isinstance(result.parent, nn.Identity)
    assert isinstance(result.external, nn.Identity)
    assert result.parent is not result.external
    assert calls == originals


@pytest.mark.parametrize("with_child", [False, True])
def test_matching_root_is_replaced_once(with_child):
    model = MatchedModule()
    if with_child:
        model.child = MatchedModule()
    calls = []

    def factory(module):
        calls.append(module)
        return nn.Identity()

    result = replace_submodules(model, lambda m: isinstance(m, MatchedModule), factory)

    assert isinstance(result, nn.Identity)
    assert calls == [model]


def test_no_matching_modules_does_not_call_factory():
    model = nn.Sequential(nn.Identity(), nn.ReLU())

    def factory(module):
        raise AssertionError("A nonmatching module must not be replaced")

    result = replace_submodules(model, lambda m: isinstance(m, nn.BatchNorm2d), factory)

    assert result is model


@pytest.mark.parametrize("layout", ["root", "shared_container", "two_nodes"])
def test_registered_cycles_preserve_aliases_and_terminate(layout):
    model = nn.Module()
    original = nn.BatchNorm1d(2)
    if layout == "root":
        model.norm = original
        model.loop = model
        paths = ("norm", "loop.norm")
    elif layout == "shared_container":
        model.block = nn.Module()
        model.block.norm = original
        model.block.loop = model.block
        model.alias = model.block
        paths = ("block.norm", "alias.loop.norm")
    else:
        model.left = nn.Module()
        model.right = nn.Module()
        model.left.norm = original
        model.left.next = model.right
        model.right.next = model.left
        paths = ("left.norm", "right.next.norm")
    calls = []

    def factory(module):
        assert module is original
        calls.append(module)
        return nn.Identity()

    result = replace_submodules(model, lambda m: isinstance(m, nn.BatchNorm1d), factory)

    first = result.get_submodule(paths[0])
    second = result.get_submodule(paths[1])
    assert result is model
    assert isinstance(first, nn.Identity)
    assert first is second
    assert calls == [original]
    assert not any(isinstance(module, nn.BatchNorm1d) for module in result.modules())
    if layout == "root":
        assert result.loop is result
    elif layout == "shared_container":
        assert result.block is result.alias
        assert result.block.loop is result.block
    else:
        assert result.left.next is result.right
        assert result.right.next is result.left


def test_matching_cycle_binding_points_to_the_single_replacement():
    model = nn.Module()
    original = MatchedModule()
    original.loop = original
    model.node = original
    calls = []

    def factory(module):
        assert module is original
        calls.append(module)
        replacement = nn.Module()
        replacement.loop = original
        return replacement

    result = replace_submodules(model, lambda m: isinstance(m, MatchedModule), factory)

    assert result.node is not original
    assert result.node.loop is result.node
    assert calls == [original]
    assert not any(isinstance(module, MatchedModule) for module in result.modules())
