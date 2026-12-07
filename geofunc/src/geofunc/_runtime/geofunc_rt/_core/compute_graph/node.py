# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `compute_graph/node.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
import inspect
import logging
from typing import Any, Callable, TypeVar


from ..util.pytree import PyTree

logger = logging.getLogger(__name__)


class Node:
    def __init__(self, args: tuple, kwargs: dict, metadata: dict[str, Any] = None):
        assert isinstance(args, tuple), args
        assert isinstance(kwargs, dict), kwargs
        self.args = args
        self.kwargs = kwargs
        if metadata is None:
            metadata = {}
        self.metadata = metadata

    def inputs_pytree(self) -> PyTree:
        return PyTree((self.args, self.kwargs))


class SubgraphCallNode(Node):
    def __init__(
        self,
        subgraph: "ComputeGraph",
        args: tuple,
        kwargs: dict,
        metadata: dict[str, Any] = None,
    ):
        super().__init__(args, kwargs, metadata)
        self.subgraph = subgraph

    def __repr__(self):
        return f"{self.__class__.__name__}({self.subgraph.name}, ...)"


class FunctionCallNode(Node):
    def __init__(
        self,
        func: Callable[..., Any],
        args: tuple,
        kwargs: dict,
        metadata: dict[str, Any] = None,
    ):
        super().__init__(args=args, kwargs=kwargs, metadata=metadata)
        self.func = func

    def __repr__(self):
        return f"{self.__class__.__name__}({self.func.__name__}, ...)"




class GetAttributeNode(Node):
    def __init__(
        self, source: Node, attribute_name: str, metadata: dict[str, Any] = None
    ):
        # store source as args since it is a Node and may need to be recursively constructed
        super().__init__(args=(source,), kwargs={}, metadata=metadata)
        self.attribute_name = attribute_name

    def __repr__(self):
        return f"{self.__class__.__name__}({self.attribute_name})"


class ProceduralNode(Node):
    def __init__(
        self,
        node_type: str,
        attrs: dict[str, Any],
        kwargs: dict,
        metadata: dict[str, Any] = None,
    ):
        super().__init__(args=(), kwargs=kwargs, metadata=metadata)
        self.node_type = node_type

        for k, v in attrs.items():
            if isinstance(v, Node):
                raise ValueError(
                    f"{self.__class__.__name__}({node_type=}) recieved attrs with non-constant value {k}={v}. "
                    "(Node values are not allowed as attrs)"
                )
        self.attrs = attrs

    def __repr__(self):
        return f"{self.__class__.__name__}({self.node_type}, ...)"




class ConstantNode(Node):
    def __init__(self, value: Any, metadata: dict[str, Any] = None):
        super().__init__(args=(), kwargs={}, metadata=metadata)
        self.value = value

    def __repr__(self):
        return f"{self.__class__.__name__}({self.value})"


class InputPlaceholderNode(Node):
    def __init__(self, name: str, default_value: Any, metadata: dict[str, Any] = None):
        super().__init__(args=(), kwargs={}, metadata=metadata)
        self.input_name = name
        self.default_value = default_value

    def __repr__(self):
        return f"{self.__class__.__name__}({self.default_value})"


T = TypeVar("T")


def normalize_args_to_kwargs(
    func: Callable,
    args: tuple,
    kwargs: dict,
) -> tuple[tuple, dict]:
    """
    Try to fully populate kwargs, by moving over positional args & filling in defaults

    Some args may not be able to be converted to kwargs, e.g. ``*args`` have no names that work

    Args:
        func: The function whose signature we should respect
        args: The original positional arguments to the function
        kwargs: The keyword arguments to the function

    Returns:
        A tuple of (args, kwargs) where args is a tuple of positional arguments and kwargs is a dictionary of keyword arguments.

    GUARANTEE: ``func(*returned_args, **returned_kwargs) == func(*args, **kwargs)`` and does not crash
    """

    sig = inspect.signature(func)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()  # optional: fills in default values

    # Extract any *args parameter back to args tuple
    remaining_args = ()
    updated_kwargs = {}

    for param_name, value in bound.arguments.items():
        param = sig.parameters[param_name]
        if param.kind == inspect.Parameter.VAR_POSITIONAL:  # *args
            remaining_args = value
        elif param.kind == inspect.Parameter.VAR_KEYWORD:  # **kwargs
            # Unpack **kwargs back to individual kwargs instead of wrapping in dict
            updated_kwargs.update(value)
        else:
            updated_kwargs[param_name] = value

    return remaining_args, updated_kwargs
