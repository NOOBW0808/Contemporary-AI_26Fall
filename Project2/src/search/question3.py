"""题目三：博弈树的 Minimax 与 Alpha-Beta。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TreeNode:
    value: Optional[int] = None
    children: list["TreeNode"] = field(default_factory=list)


@dataclass
class GameStats:
    calls: int = 0
    leaves: int = 0
    pruned_children: int = 0
    ordering_ns: int = 0


def sample_tree() -> TreeNode:
    leaves = [TreeNode(value=value) for value in (3, 5, 6, 9, 1, 2)]
    max1 = TreeNode(children=leaves[0:2])
    max2 = TreeNode(children=leaves[2:4])
    max3 = TreeNode(children=leaves[4:6])
    min1 = TreeNode(children=[max1, max2])
    min2 = TreeNode(children=[max2, max3])
    return TreeNode(children=[min1, min2])


def ordering_demo_tree() -> TreeNode:
    """同一完整二叉树的正序和逆序保留相同极小极大值，剪枝量可不同。"""
    def pair(a: int, b: int) -> TreeNode:
        return TreeNode(children=[TreeNode(value=a), TreeNode(value=b)])

    return TreeNode(children=[
        TreeNode(children=[pair(8, 9), pair(9, 10)]),
        TreeNode(children=[pair(2, 3), pair(10, 11)]),
    ])


def tree_from_dict(data: dict[str, object], *, maximizing: bool = True) -> TreeNode:
    """读取题目给出的 JSON，并核对可选的 MAX/MIN 层标记。"""
    if "tree_structure" in data:
        nested = data["tree_structure"]
        if not isinstance(nested, dict):
            raise ValueError("tree_structure must be an object")
        return tree_from_dict(nested, maximizing=maximizing)
    if "is_maximizing_player" in data and data["is_maximizing_player"] is not maximizing:
        raise ValueError("MAX/MIN flags must alternate, starting from a MAX root")
    if "value" in data and data["value"] is not None:
        value = data["value"]
        if not isinstance(value, int) or data.get("children"):
            raise ValueError("leaf must have an integer value and no children")
        return TreeNode(value=value)
    children = data.get("children")
    if not isinstance(children, list) or not children or not all(isinstance(child, dict) for child in children):
        raise ValueError("internal node must contain a non-empty children list")
    return TreeNode(children=[tree_from_dict(child, maximizing=not maximizing) for child in children])


def solve_tree(root: TreeNode | dict[str, object]) -> int:
    """实验题三接口：默认从左到右计算，返回 MAX 的最佳得分。"""
    if isinstance(root, dict):
        root = tree_from_dict(root)
    return alpha_beta_tree(root)[0]


def ordered_children(node: TreeNode, order: str) -> list[TreeNode]:
    if order == "forward":
        return list(node.children)
    if order == "reverse":
        return list(reversed(node.children))
    raise ValueError(f"unsupported tree order: {order}")


def minimax_tree(root: TreeNode, order: str = "forward") -> tuple[int, GameStats]:
    stats = GameStats()

    def visit(node: TreeNode, maximizing: bool) -> int:
        stats.calls += 1
        if node.value is not None:
            stats.leaves += 1
            return node.value
        if not node.children:
            raise ValueError("non-leaf tree node must have children")
        children = ordered_children(node, order)
        values = [visit(child, not maximizing) for child in children]
        return max(values) if maximizing else min(values)

    return visit(root, True), stats


def alpha_beta_tree(
    root: TreeNode,
    order: str = "forward",
    trace: Optional[list[dict[str, object]]] = None,
) -> tuple[int, GameStats]:
    stats = GameStats()

    def visit(node: TreeNode, maximizing: bool, alpha: float, beta: float, node_id: str) -> int:
        stats.calls += 1
        if node.value is not None:
            stats.leaves += 1
            if trace is not None:
                trace.append({"node": node_id, "event": "leaf", "value": node.value, "alpha": alpha, "beta": beta, "skipped": ""})
            return node.value
        if not node.children:
            raise ValueError("non-leaf tree node must have children")
        children = list(enumerate(node.children))
        if order == "reverse":
            children.reverse()
        elif order != "forward":
            raise ValueError(f"unsupported tree order: {order}")
        best = -math.inf if maximizing else math.inf
        for index, (child_index, child) in enumerate(children):
            value = visit(child, not maximizing, alpha, beta, f"{node_id}.{child_index}")
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if trace is not None:
                trace.append({"node": node_id, "event": "update", "value": best, "alpha": alpha, "beta": beta, "skipped": ""})
            if alpha >= beta:
                stats.pruned_children += len(children) - index - 1
                if trace is not None and index + 1 < len(children):
                    trace.append({"node": node_id, "event": "cutoff", "value": best, "alpha": alpha, "beta": beta, "skipped": ";".join(f"{node_id}.{child_index}" for child_index, _ in children[index+1:])})
                break
        return int(best)

    return visit(root, True, -math.inf, math.inf, "root"), stats


if __name__ == "__main__":
    print(solve_tree(sample_tree()))
