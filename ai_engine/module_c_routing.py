"""
Module C: Classical & Heuristic Graph Search on the Casablanca Road Network.
Implements BFS, DFS (with path-history cycle checking), Greedy Best-First Search,
Admissible A*, and Weighted A* following the AIMA tree-search formalism.
"""

import heapq
import math
from typing import Dict, List, Optional
from .casablanca_helper import CasablancaRoadGraph, haversine_km


class SearchNode:
    """Tree node structure matching AIMA Fig 3.7."""

    def __init__(
        self,
        state: str,
        parent: Optional["SearchNode"] = None,
        action: Optional[str] = None,
        cost: float = 0.0,
        distance_km: float = 0.0,
        depth: int = 0,
    ):
        self.state = state
        self.parent = parent
        self.action = action
        self.cost = cost                  # g(n): cumulative travel time in minutes
        self.distance_km = distance_km    # cumulative distance in km
        self.depth = depth

    def __str__(self) -> str:
        return f"Node(state={self.state}, action={self.action}, g={self.cost:.2f}m, depth={self.depth})"

    def get_path_from_root(self) -> List["SearchNode"]:
        node = self
        path = [node]
        while node.parent is not None:
            node = node.parent
            path.append(node)
        path.reverse()
        return path


class PriorityQueue:
    """Min-heap priority queue with deterministic FIFO tie-breaker."""

    def __init__(self):
        self.elements = []
        self.counter = 0

    def empty(self) -> bool:
        return len(self.elements) == 0

    def __len__(self) -> int:
        return len(self.elements)

    def put(self, item: SearchNode, priority: float):
        heapq.heappush(self.elements, (priority, self.counter, item))
        self.counter += 1

    def get(self) -> SearchNode:
        return heapq.heappop(self.elements)[2]

    def frontier_states(self) -> set:
        return {entry[2].state for entry in self.elements}


def haversine_time_heuristic(graph: CasablancaRoadGraph, node_id: str, goal_id: str) -> float:
    """
    Admissible & consistent heuristic h(n):
    Minimum possible travel time (minutes) at network max speed (90 km/h) along great-circle distance.
    """
    n1 = graph.nodes[node_id]
    n2 = graph.nodes[goal_id]
    dist_km = haversine_km(n1["lat"], n1["lon"], n2["lat"], n2["lon"])
    return (dist_km / graph.max_speed_kmh) * 60.0


def _format_result(
    algorithm: str,
    goal_node: Optional[SearchNode],
    nodes_expanded: int,
    max_tree_depth: int,
    max_frontier_size: int,
    explored: set,
    frontier: set,
) -> Dict:
    if goal_node is None:
        return {
            "algorithm": algorithm,
            "found": False,
            "path": [],
            "edges": [],
            "path_cost_min": math.inf,
            "distance_km": math.inf,
            "nodes_expanded": nodes_expanded,
            "max_tree_depth": max_tree_depth,
            "max_frontier_size": max_frontier_size,
            "explored": explored,
            "frontier": frontier,
        }

    chain = goal_node.get_path_from_root()
    return {
        "algorithm": algorithm,
        "found": True,
        "path": [n.state for n in chain],
        "edges": [n.action for n in chain[1:]],
        "path_cost_min": round(goal_node.cost, 2),
        "distance_km": round(goal_node.distance_km, 2),
        "nodes_expanded": nodes_expanded,
        "max_tree_depth": max_tree_depth,
        "max_frontier_size": max_frontier_size,
        "explored": explored,
        "frontier": frontier,
    }


def bfs_search(graph: CasablancaRoadGraph, start: str, goal: str, rush_hour: bool = True) -> Dict:
    """Breadth-First Search (minimizes number of road segments / hops, not weighted minutes)."""
    root = SearchNode(start, cost=0.0, distance_km=0.0, depth=0)
    if start == goal:
        return _format_result("BFS", root, 0, 0, 1, {start}, set())

    frontier = [root]
    reached = {start}
    nodes_expanded = 0
    max_tree_depth = 0
    max_frontier_size = 1

    while frontier:
        max_frontier_size = max(max_frontier_size, len(frontier))
        current = frontier.pop(0)
        nodes_expanded += 1
        max_tree_depth = max(max_tree_depth, current.depth)

        for edge in graph.adj.get(current.state, []):
            step_cost = graph.edge_cost(edge, rush_hour=rush_hour)
            if math.isinf(step_cost):
                continue
            nxt = edge["to_node"]
            if nxt not in reached:
                child = SearchNode(
                    state=nxt,
                    parent=current,
                    action=edge["edge_id"],
                    cost=current.cost + step_cost,
                    distance_km=current.distance_km + edge["distance_km"],
                    depth=current.depth + 1,
                )
                if nxt == goal:
                    return _format_result(
                        "BFS",
                        child,
                        nodes_expanded,
                        max(max_tree_depth, child.depth),
                        max_frontier_size,
                        reached,
                        {n.state for n in frontier},
                    )
                reached.add(nxt)
                frontier.append(child)

    return _format_result("BFS", None, nodes_expanded, max_tree_depth, max_frontier_size, reached, set())


def dfs_search(graph: CasablancaRoadGraph, start: str, goal: str, rush_hour: bool = True) -> Dict:
    """
    Depth-First Search with path-history cycle checking (no global reached set,
    preserving O(b*m) linear space complexity per AIMA Task 2).
    """
    root = SearchNode(start, cost=0.0, distance_km=0.0, depth=0)
    frontier = [root]
    explored_trace = set()
    nodes_expanded = 0
    max_tree_depth = 0
    max_frontier_size = 1

    while frontier:
        max_frontier_size = max(max_frontier_size, len(frontier))
        current = frontier.pop()
        nodes_expanded += 1
        explored_trace.add(current.state)
        max_tree_depth = max(max_tree_depth, current.depth)

        if current.state == goal:
            return _format_result(
                "DFS",
                current,
                nodes_expanded,
                max_tree_depth,
                max_frontier_size,
                explored_trace,
                {n.state for n in frontier},
            )

        # Path-history cycle check along active branch
        active_branch = set()
        cursor = current
        while cursor is not None:
            active_branch.add(cursor.state)
            cursor = cursor.parent

        for edge in reversed(graph.adj.get(current.state, [])):
            step_cost = graph.edge_cost(edge, rush_hour=rush_hour)
            if math.isinf(step_cost):
                continue
            nxt = edge["to_node"]
            if nxt not in active_branch:
                child = SearchNode(
                    state=nxt,
                    parent=current,
                    action=edge["edge_id"],
                    cost=current.cost + step_cost,
                    distance_km=current.distance_km + edge["distance_km"],
                    depth=current.depth + 1,
                )
                frontier.append(child)

    return _format_result("DFS", None, nodes_expanded, max_tree_depth, max_frontier_size, explored_trace, set())


def greedy_best_first_search(graph: CasablancaRoadGraph, start: str, goal: str, rush_hour: bool = True) -> Dict:
    """Greedy Best-First Search: f(n) = h(n)."""
    root = SearchNode(start, cost=0.0, distance_km=0.0, depth=0)
    if start == goal:
        return _format_result("Greedy Best-First", root, 0, 0, 1, {start}, set())

    frontier = PriorityQueue()
    frontier.put(root, haversine_time_heuristic(graph, start, goal))
    reached = {start}
    nodes_expanded = 0
    max_tree_depth = 0
    max_frontier_size = 1

    while not frontier.empty():
        max_frontier_size = max(max_frontier_size, len(frontier))
        current = frontier.get()
        nodes_expanded += 1
        max_tree_depth = max(max_tree_depth, current.depth)

        if current.state == goal:
            return _format_result(
                "Greedy Best-First",
                current,
                nodes_expanded,
                max_tree_depth,
                max_frontier_size,
                reached,
                frontier.frontier_states(),
            )

        for edge in graph.adj.get(current.state, []):
            step_cost = graph.edge_cost(edge, rush_hour=rush_hour)
            if math.isinf(step_cost):
                continue
            nxt = edge["to_node"]
            if nxt not in reached:
                reached.add(nxt)
                child = SearchNode(
                    state=nxt,
                    parent=current,
                    action=edge["edge_id"],
                    cost=current.cost + step_cost,
                    distance_km=current.distance_km + edge["distance_km"],
                    depth=current.depth + 1,
                )
                frontier.put(child, haversine_time_heuristic(graph, nxt, goal))

    return _format_result("Greedy Best-First", None, nodes_expanded, max_tree_depth, max_frontier_size, reached, set())


def weighted_a_star_search(
    graph: CasablancaRoadGraph,
    start: str,
    goal: str,
    weight: float = 1.0,
    rush_hour: bool = True,
) -> Dict:
    """
    A* Search (weight = 1.0, admissible & optimal) and Weighted A* (weight > 1.0).
    Evaluation function: f(n) = g(n) + weight * h(n).
    """
    algo_name = "A* (Admissible)" if abs(weight - 1.0) < 1e-9 else f"Weighted A* (w={weight})"
    root = SearchNode(start, cost=0.0, distance_km=0.0, depth=0)
    if start == goal:
        return _format_result(algo_name, root, 0, 0, 1, {start}, set())

    frontier = PriorityQueue()
    frontier.put(root, weight * haversine_time_heuristic(graph, start, goal))
    best_g = {start: 0.0}
    expanded_set = set()
    nodes_expanded = 0
    max_tree_depth = 0
    max_frontier_size = 1

    while not frontier.empty():
        max_frontier_size = max(max_frontier_size, len(frontier))
        current = frontier.get()

        if current.cost > best_g.get(current.state, math.inf) + 1e-9:
            continue

        nodes_expanded += 1
        expanded_set.add(current.state)
        max_tree_depth = max(max_tree_depth, current.depth)

        if current.state == goal:
            return _format_result(
                algo_name,
                current,
                nodes_expanded,
                max_tree_depth,
                max_frontier_size,
                expanded_set,
                frontier.frontier_states(),
            )

        for edge in graph.adj.get(current.state, []):
            step_cost = graph.edge_cost(edge, rush_hour=rush_hour)
            if math.isinf(step_cost):
                continue
            nxt = edge["to_node"]
            new_g = current.cost + step_cost
            if new_g < best_g.get(nxt, math.inf):
                best_g[nxt] = new_g
                child = SearchNode(
                    state=nxt,
                    parent=current,
                    action=edge["edge_id"],
                    cost=new_g,
                    distance_km=current.distance_km + edge["distance_km"],
                    depth=current.depth + 1,
                )
                f_val = new_g + weight * haversine_time_heuristic(graph, nxt, goal)
                frontier.put(child, f_val)

    return _format_result(algo_name, None, nodes_expanded, max_tree_depth, max_frontier_size, expanded_set, set())


def a_star_search(graph: CasablancaRoadGraph, start: str, goal: str, rush_hour: bool = True) -> Dict:
    """Optimal A* Search (weight = 1.0)."""
    return weighted_a_star_search(graph, start, goal, weight=1.0, rush_hour=rush_hour)
