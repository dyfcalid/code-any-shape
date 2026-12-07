# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `compute_graph/util.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
import logging
from collections import deque
from typing import Any, Generator, Literal, TypeVar


from ..util import pytree

from .compute_graph import ComputeGraph
from .node import Node, SubgraphCallNode

logger = logging.getLogger(__name__)


T = TypeVar("T")






def _traverse_depth_first_node(
    node: Node,
    visited: set[int],
    parent: Node | None,
    name: str,
    order: Literal["preorder", "postorder"],
    yield_parent: bool,
    yield_name: bool,
    yield_consts: bool,
) -> Generator[Any, None, None]:
    def res(parent, name, child):
        res = (child,)
        if yield_parent:
            res = (parent,) + res
        if yield_name:
            res = (name,) + res
        return res[0] if len(res) == 1 else tuple(res)

    assert isinstance(node, Node), node
    if id(node) in visited:
        return
    visited.add(id(node))

    if order == "preorder":
        yield res(parent, name, node)

    children = list(pytree.PyTree(node.args).items()) + list(
        pytree.PyTree(node.kwargs).items()
    )

    for key, arg in children:
        if not isinstance(arg, Node):
            if yield_consts:
                yield res(node, key, arg)
            continue
        yield from _traverse_depth_first_node(
            node=arg,
            visited=visited,
            parent=node,
            name=key,
            order=order,
            yield_parent=yield_parent,
            yield_name=yield_name,
            yield_consts=yield_consts,
        )

    if order == "postorder":
        yield res(parent, name, node)




def traverse_depth_first(
    graph: ComputeGraph,
    yield_parent: bool = False,
    yield_name: bool = False,
    yield_consts: bool = False,
    order: Literal["preorder", "postorder"] = "postorder",
) -> Generator[Any, None, None]:
    visited = set()
    for name, node in graph.outputs.items():
        # an absent output leaf (None, e.g. a Material with no displacement) is
        # not part of the node graph
        if not isinstance(node, Node):
            continue
        yield from _traverse_depth_first_node(
            node, visited, None, name, order, yield_parent, yield_name, yield_consts
        )


def traverse_nested_graphs(
    graph: ComputeGraph,
    yield_call_nodes: bool = False,
) -> Generator[tuple[Node | None, ComputeGraph], None, None]:
    visited = set()
    frontier = deque([(None, graph)])

    while len(frontier) > 0:
        node, graph = frontier.popleft()

        if id(graph) in visited:
            continue
        visited.add(id(graph))

        if yield_call_nodes:
            yield node, graph
        else:
            yield graph

        frontier.extend(
            (node, node.subgraph)
            for node in traverse_depth_first(graph)
            if isinstance(node, SubgraphCallNode)
        )














