from typing import Dict, Callable, List
import collections
import torch
import torch.nn as nn

def dict_apply(
        x: Dict[str, torch.Tensor], 
        func: Callable[[torch.Tensor], torch.Tensor]
        ) -> Dict[str, torch.Tensor]:
    result = dict()
    for key, value in x.items():
        if isinstance(value, dict):
            result[key] = dict_apply(value, func)
        else:
            result[key] = func(value)
    return result

def pad_remaining_dims(x, target):
    assert x.shape == target.shape[:len(x.shape)]
    return x.reshape(x.shape + (1,)*(len(target.shape) - len(x.shape)))

def dict_apply_split(
        x: Dict[str, torch.Tensor], 
        split_func: Callable[[torch.Tensor], Dict[str, torch.Tensor]]
        ) -> Dict[str, torch.Tensor]:
    results = collections.defaultdict(dict)
    for key, value in x.items():
        result = split_func(value)
        for k, v in result.items():
            results[k][key] = v
    return results

def dict_apply_reduce(
        x: List[Dict[str, torch.Tensor]],
        reduce_func: Callable[[List[torch.Tensor]], torch.Tensor]
        ) -> Dict[str, torch.Tensor]:
    result = dict()
    for key in x[0].keys():
        result[key] = reduce_func([x_[key] for x_ in x])
    return result


def replace_submodules(
        root_module: nn.Module, 
        predicate: Callable[[nn.Module], bool], 
        func: Callable[[nn.Module], nn.Module]) -> nn.Module:
    """
    predicate: Return true if the module is to be replaced.
    func: Return new module to use.

    A matching root is replaced directly. Otherwise, aliases of a matching
    submodule share one replacement. Matching children at original paths are
    still processed when an ancestor replacement retains them.
    Registered cycles retain their alias bindings without revisiting an ancestor.
    """
    if predicate(root_module):
        return func(root_module)

    matches = []

    def collect_matches(module, path, ancestors):
        if path and predicate(module):
            matches.append((path, module))
        module_id = id(module)
        if module_id in ancestors:
            return
        ancestors = ancestors | {module_id}
        for name, child in module._modules.items():
            if child is not None:
                collect_matches(child, path + [name], ancestors)

    collect_matches(root_module, [], set())
    replacements = dict()
    replaced_paths = set()
    for path, original_module in matches:
        *parent, k = path
        try:
            parent_module = root_module
            if len(parent) > 0:
                parent_module = root_module.get_submodule('.'.join(parent))
            src_module = parent_module.get_submodule(k)
        except AttributeError:
            # An ancestor replacement may have removed this original path.
            if any('.'.join(path[:i]) in replaced_paths
                   for i in range(1, len(path))):
                continue
            raise

        cached = replacements.get(id(original_module))
        if cached is not None and src_module is cached[1]:
            # A shared parent may already have updated this alias.
            replaced_paths.add('.'.join(path))
            continue
        if src_module is not original_module and not predicate(src_module):
            continue

        source_id = id(src_module)
        if source_id not in replacements:
            # Keep the source alive while using its identity as the cache key.
            replacements[source_id] = (src_module, func(src_module))
        tgt_module = replacements[source_id][1]
        setattr(parent_module, k, tgt_module)
        replaced_paths.add('.'.join(path))
    # verify that all BN are replaced
    bn_list = [k.split('.') for k, m 
        in root_module.named_modules(remove_duplicate=True) 
        if predicate(m)]
    assert len(bn_list) == 0
    return root_module

def optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device=device)
    return optimizer
