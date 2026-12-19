"""
Helper and spatial visualization module for Le Dispatcher des Urgences (Casablanca Network).
Modeled directly after the AIMA Maze Helper architecture (parse -> inspect -> visualize search tree).
"""

import math
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two GPS coordinates."""
    r_earth = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


class CasablancaRoadGraph:
    """Directed weighted urban graph built from casablanca_road_network.csv."""

    def __init__(self, road_df: pd.DataFrame):
        self.road_df = road_df.copy()
        self.nodes = {}          # node_id -> {'label': str, 'lat': float, 'lon': float}
        self.adj = {}            # node_id -> list of edge dicts
        self.edges_by_id = {}    # edge_id -> edge dict
        self.max_speed_kmh = float(road_df["speed_limit_kmh"].max())
        self._build_graph()

    def _build_graph(self):
        for _, row in self.road_df.iterrows():
            u, v = row["from_node"], row["to_node"]
            if u not in self.nodes:
                self.nodes[u] = {
                    "label": row["from_label"],
                    "lat": float(row["from_lat"]),
                    "lon": float(row["from_lon"]),
                }
            if v not in self.nodes:
                self.nodes[v] = {
                    "label": row["to_label"],
                    "lat": float(row["to_lat"]),
                    "lon": float(row["to_lon"]),
                }
            self.adj.setdefault(u, [])
            self.adj.setdefault(v, [])

            edge = {
                "edge_id": row["edge_id"],
                "from_node": u,
                "to_node": v,
                "road_name": row["road_name"],
                "distance_km": float(row["distance_km"]),
                "speed_limit_kmh": float(row["speed_limit_kmh"]),
                "base_travel_min": float(row["base_travel_min"]),
                "rush_hour_factor": float(row["rush_hour_factor"]),
                "is_blocked": bool(row["is_blocked"]),
            }
            self.adj[u].append(edge)
            self.edges_by_id[edge["edge_id"]] = edge

    def clone(self) -> "CasablancaRoadGraph":
        """Return a deep copy of the graph for safe online replanning mutations."""
        return CasablancaRoadGraph(self.road_df.copy())

    def edge_cost(self, edge: dict, rush_hour: bool = True) -> float:
        """Dynamic traversal time in minutes."""
        if edge["is_blocked"]:
            return math.inf
        factor = edge["rush_hour_factor"] if rush_hour else 1.0
        return round(edge["base_travel_min"] * factor, 4)

    def block_edge(self, edge_id: str):
        if edge_id in self.edges_by_id:
            self.edges_by_id[edge_id]["is_blocked"] = True
            self.road_df.loc[self.road_df["edge_id"] == edge_id, "is_blocked"] = True

    def apply_congestion_spike(self, node_id: str, multiplier: float = 1.65):
        """Increase rush_hour_factor on incident edges connected to node_id."""
        for _, edge_list in self.adj.items():
            for edge in edge_list:
                if edge["from_node"] == node_id or edge["to_node"] == node_id:
                    edge["rush_hour_factor"] = round(edge["rush_hour_factor"] * multiplier, 2)


def load_environment(data_dir: str = "data"):
    """Load all 5 CSV datasets and construct the CasablancaRoadGraph."""
    calls_df = pd.read_csv(f"{data_dir}/emergency_calls.csv")
    hospitals_df = pd.read_csv(f"{data_dir}/hospitals.csv")
    ambulances_df = pd.read_csv(f"{data_dir}/ambulances.csv")
    road_df = pd.read_csv(f"{data_dir}/casablanca_road_network.csv")
    telemetry_df = pd.read_csv(f"{data_dir}/live_telemetry_events.csv")
    graph = CasablancaRoadGraph(road_df)
    return {
        "calls": calls_df,
        "hospitals": hospitals_df,
        "ambulances": ambulances_df,
        "road_df": road_df,
        "telemetry": telemetry_df,
        "graph": graph,
    }


def show_casablanca_network(
    graph: CasablancaRoadGraph,
    hospitals_df: pd.DataFrame = None,
    ambulances_df: pd.DataFrame = None,
    path: list = None,
    explored: set = None,
    frontier: set = None,
    title: str = "Casablanca Emergency Dispatch Network",
    save_path: str = None,
):
    """
    Plot the Casablanca urban graph with search states (Explored, Frontier, Final Path),
    blocked roads, hospitals, and ambulance units.
    """
    path = path or []
    explored = explored or set()
    frontier = frontier or set()
    path_edges = set(zip(path[:-1], path[1:])) if len(path) > 1 else set()

    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.set_facecolor("#f8fafc")

    drawn_pairs = set()
    for u, edges in graph.adj.items():
        for e in edges:
            v = e["to_node"]
            pair = tuple(sorted((u, v)))
            is_path = (u, v) in path_edges or (v, u) in path_edges
            if pair in drawn_pairs and not is_path:
                continue
            drawn_pairs.add(pair)

            x1, y1 = graph.nodes[u]["lon"], graph.nodes[u]["lat"]
            x2, y2 = graph.nodes[v]["lon"], graph.nodes[v]["lat"]

            if e["is_blocked"]:
                ax.plot([x1, x2], [y1, y2], color="#dc2626", linestyle="--", linewidth=2.2, zorder=2)
                ax.text((x1 + x2) / 2, (y1 + y2) / 2, "BLOCKED", color="#dc2626", fontsize=7, fontweight="bold")
            elif is_path:
                ax.plot([x1, x2], [y1, y2], color="#0d9488", linewidth=4.0, zorder=4)
            else:
                ax.plot([x1, x2], [y1, y2], color="#cbd5e1", linewidth=1.4, zorder=1)

    hospital_nodes = set(hospitals_df["node_id"]) if hospitals_df is not None else set()
    saturated_nodes = (
        set(hospitals_df[hospitals_df["is_saturated"] == True]["node_id"])
        if hospitals_df is not None
        else set()
    )

    for nid, info in graph.nodes.items():
        x, y = info["lon"], info["lat"]
        if path and nid == path[0]:
            color, size, marker = "#2563eb", 170, "o"
        elif path and nid == path[-1]:
            color, size, marker = "#16a34a", 190, "*"
        elif nid in saturated_nodes:
            color, size, marker = "#dc2626", 150, "s"
        elif nid in hospital_nodes:
            color, size, marker = "#e11d48", 140, "P"
        elif nid in path:
            color, size, marker = "#0d9488", 120, "o"
        elif nid in frontier:
            color, size, marker = "#f59e0b", 105, "o"
        elif nid in explored:
            color, size, marker = "#64748b", 95, "o"
        else:
            color, size, marker = "#94a3b8", 75, "o"

        ax.scatter(x, y, s=size, c=color, marker=marker, edgecolors="white", linewidth=1.2, zorder=5)
        short_label = f"{nid}: {info['label'][:22]}"
        ax.annotate(
            short_label,
            (x, y),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7.5,
            color="#0f172a",
            fontweight="bold" if nid in path or nid in hospital_nodes else "normal",
            zorder=6,
        )

    if ambulances_df is not None:
        for _, amb in ambulances_df.iterrows():
            if amb["status"] == "AVAILABLE":
                ax.scatter(
                    amb["lon"] - 0.0012,
                    amb["lat"] - 0.0010,
                    s=55,
                    c="#7c3aed",
                    marker="^",
                    zorder=6,
                )

    legend_handles = [
        mpatches.Patch(color="#2563eb", label="Start (S)"),
        mpatches.Patch(color="#16a34a", label="Goal Hospital (G)"),
        mpatches.Patch(color="#0d9488", label="Optimal Path (P)"),
        mpatches.Patch(color="#f59e0b", label="Frontier (F)"),
        mpatches.Patch(color="#64748b", label="Explored (.)"),
        mpatches.Patch(color="#e11d48", label="ER Hospital (Available)"),
        mpatches.Patch(color="#dc2626", label="Saturated ER / Blocked Road"),
        mpatches.Patch(color="#7c3aed", label="Available Ambulance"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.92)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Longitude (°W)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=180)
    plt.close(fig)
    return save_path
