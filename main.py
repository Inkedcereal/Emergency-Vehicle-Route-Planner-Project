import csv
import heapq
import importlib.util
import math
import os
import random
import site
import subprocess
import sys
import time
from collections import defaultdict, deque
# --------------------------------------------------------------------------
# 0. Setup: install missing packages and find the data files
# --------------------------------------------------------------------------
def ensure_packages(*packages):
    """Install any missing packages into the Python running this file (the
    interpreter VS Code has selected), so nobody has to pip install by hand."""
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if not missing:
        return
    print(f"Installing {', '.join(missing)} (first run only)...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
    except (subprocess.CalledProcessError, OSError):
        sys.exit(f"Could not install {', '.join(missing)} automatically. In VS Code's terminal run:\n"
                 f'    "{sys.executable}" -m pip install {" ".join(missing)}\n'
                 "If pip says the environment is 'externally managed', press Ctrl+Shift+P,\n"
                 "choose 'Python: Create Environment' > Venv, then run this file again.")
    importlib.invalidate_caches()                      # let Python see the new package
    user_site = site.getusersitepackages()             # pip may have put it in a user folder
    if site.ENABLE_USER_SITE and user_site not in sys.path:     # that didn't exist at start
        site.addsitedir(user_site)


ensure_packages("matplotlib")

# The CSVs (and the saved pictures) live next to this file, whichever folder
# VS Code or the terminal starts in
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NODES_FILE = os.path.join(BASE_DIR, "road_nodes.csv")
EDGES_FILE = os.path.join(BASE_DIR, "road_edges.csv")

# road_edges.csv also has footways, trails, bike paths and stairs (over half the
# rows), so the graph keeps only these drivable OpenStreetMap road types.
# "service" roads (parking lots, alleys, driveways) are left out so routes stay on
# public streets; add "service" here to route into parking lots and complexes.
DRIVABLE = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
}


# --------------------------------------------------------------------------
# 1. Build the adjacency list
# --------------------------------------------------------------------------
def load_graph(nodes_file=NODES_FILE, edges_file=EDGES_FILE):
    """Return (graph, coords).

    graph[node]  -> [(neighbour, distance_km, road_name), ...]
    coords[node] -> (latitude, longitude)

    An adjacency list stores only roads that exist, so memory is O(V + E).
    An adjacency matrix stores a V x V grid, so memory is O(V^2), almost all
    of it empty because each point on a road connects to only a few others.
    """
    coords = {}
    with open(nodes_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            coords[row["node_id"]] = (float(row["latitude"]), float(row["longitude"]))

    graph = defaultdict(list)
    with open(edges_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["highway_type"] not in DRIVABLE:
                continue                              # no ambulances on footpaths
            u, v = row["from_node"], row["to_node"]
            km, name = float(row["distance_km"]), row["road_name"]
            # The data has no one-way column, so every road is stored both ways.
            graph[u].append((v, km, name))
            graph[v].append((u, km, name))
    return dict(graph), coords


def nearest_node(graph, coords, lat, lon):
    """Snap a GPS point (ambulance or 911 caller) to the closest drivable node."""
    squash = math.cos(math.radians(lat))   # 1 deg of longitude is shorter than 1 deg of latitude
    return min(graph, key=lambda n: (coords[n][0] - lat) ** 2
                                    + ((coords[n][1] - lon) * squash) ** 2)


# --------------------------------------------------------------------------
# Small helpers for reading a route
# --------------------------------------------------------------------------
def build_path(parent, goal):
    """Follow the parent links back from the goal to rebuild the route."""
    path = []
    while goal is not None:
        path.append(goal)
        goal = parent[goal]
    return path[::-1]


def route_km(graph, path):
    """Total length of a route in km."""
    return sum(min(km for nbr, km, _ in graph[u] if nbr == v)
               for u, v in zip(path, path[1:]))


def directions(graph, path):
    """The streets a route drives along, in order."""
    streets = []
    for u, v in zip(path, path[1:]):
        name = next(name for nbr, _, name in graph[u] if nbr == v)
        if not streets or streets[-1] != name:
            streets.append(name)
    return " -> ".join(streets)


def streets_at(graph, node):
    """Names of the streets that meet at a node."""
    return " & ".join(sorted({name for _, _, name in graph[node]}))

def get_street_names(graph, closed):
    street_names = set()

    for node, neighbors in graph.items():
        for neighbor, _distance_km, street_name in neighbors:
            edge = (node, neighbor)

            if edge in closed:
                street_names.add(street_name)

    return sorted(street_names)


# --------------------------------------------------------------------------
# 2. BFS - fewest road segments
# --------------------------------------------------------------------------
def bfs(graph, start, goal, closed=frozenset()):
    """Explore outward in rings from the start (queue: first in, first out).

    The first time BFS reaches the goal it has used the FEWEST segments, but it
    treats a 5 m segment and a 400 m segment the same, so it is not the shortest
    drive. Time O(V + E).
    """
    parent = {start: None}                 # doubles as the "visited" set
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            return build_path(parent, goal)
        for nbr, _, _ in graph[node]:
            if nbr not in parent and (node, nbr) not in closed:
                parent[nbr] = node
                queue.append(nbr)
    return None                            # goal can't be reached


# --------------------------------------------------------------------------
# 3. DFS - does ANY route exist?
# --------------------------------------------------------------------------
def dfs(graph, start, goal, closed=frozenset()):
    # Partner A: DFS done.
    """Depth first search with a stack (last in, first out).
    
    find the first route using a depth-first search"""
    parent = {}
    stack = [(start, None)]
    while stack:
        node, came_from = stack.pop()
        if node in parent:
            continue
        parent[node] = came_from
        if node == goal:
            return build_path(parent, goal)
        for nbr, _, _ in graph[node]:
            if nbr not in parent and (node, nbr) not in closed:
                stack.append((nbr, node))
    return None


# --------------------------------------------------------------------------
# 4. Dijkstra - shortest route in km
# --------------------------------------------------------------------------
def dijkstra(graph, start, goal, closed=frozenset()):
    """Always settle the closest unsettled node next (priority queue: min-heap).

    Road lengths are never negative, so when the goal comes off the heap its
    distance is final and no route is shorter. Time O((V + E) log V).
    Returns (route, km), or (None, inf) if the goal can't be reached.
    """
    dist = {start: 0.0}                    # best km found so far
    parent = {start: None}
    heap = [(0.0, start)]                  # (km from start, node)
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue                       # stale entry: a shorter way was found later
        if node == goal:
            return build_path(parent, goal), d
        for nbr, km, _ in graph[node]:
            if (node, nbr) in closed:
                continue
            if d + km < dist.get(nbr, math.inf):
                dist[nbr] = d + km
                parent[nbr] = node
                heapq.heappush(heap, (d + km, nbr))
    return None, math.inf


# --------------------------------------------------------------------------
# 5. Road closures
# --------------------------------------------------------------------------
def close_street(graph, street):
    closed = set()
    for u in graph:
        for v, km, name in graph[u]:
            if name == street:
                closed.add((u, v))
    return closed


# --------------------------------------------------------------------------
# 6. Map of the area the data covers  (matplotlib installs itself, see section 0)
# --------------------------------------------------------------------------
# One fixed style per route: (colour, line width, line style). Wider lines are
# drawn underneath, so routes that share a street show up as nested bands.
ROUTE_STYLES = {
    "BFS": ("#f47230", 4, "-"),                        # orange
    "DFS": ("#00b894", 6, "-"),                        # aqua
    "Dijkstra": ("#257de0", 2, "-"),                   # blue
    "Dijkstra reroute": ("#257de0", 2.5, "--"),        # blue dashes: Dijkstra after the closure
}
CLOSURE_RED = "#dc3c3d"                                # no-entry signs on closed streets
CLOSURE_BAND = "#ec9494"                               # light red band along closed streets


def plot_area(graph, coords, routes=None, closed=frozenset(),
              edges_file=EDGES_FILE, filename=os.path.join(BASE_DIR, "data_area.png")):
    """Draw every edge in the CSV, the box its nodes cover, any labelled routes,
    and any closed streets.

    routes: {"BFS": path, "DFS": path, "Dijkstra": path, "Dijkstra reroute": path}
    """
    import matplotlib.pyplot as plt                    # imported here so the planner
    from matplotlib.collections import LineCollection  # still runs without matplotlib

    def xy(node):                                      # map x = longitude, y = latitude
        return coords[node][1], coords[node][0]

    def line(path):                                    # route -> (x list, y list)
        return [xy(n)[0] for n in path], [xy(n)[1] for n in path]

    def box(edge="none"):                              # white box behind text on the map
        return dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=edge, alpha=0.9)

    # Every edge in the file: drivable roads, everything else, and main-road names
    drivable, other, main_roads = [], [], defaultdict(list)
    with open(edges_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            segment = [xy(row["from_node"]), xy(row["to_node"])]
            (drivable if row["highway_type"] in DRIVABLE else other).append(segment)
            if row["highway_type"] in ("primary", "secondary"):
                main_roads[row["road_name"]].append(segment[0])

    fig, ax = plt.subplots(figsize=(9, 9.5))
    fig.subplots_adjust(bottom=0.21, top=0.95)         # leave room for the legend under the map
    ax.add_collection(LineCollection(other, colors="#d4d4d4", linewidths=0.8,
                                     label="Footways, trails, service roads (not used)"))
    ax.add_collection(LineCollection(drivable, colors="#8a8a8a", linewidths=1.3,
                                     label="Drivable roads (the graph)"))

    # The exact area: the box around every node in road_nodes.csv
    lats = [lat for lat, lon in coords.values()]
    lons = [lon for lat, lon in coords.values()]
    south, north, west, east = min(lats), max(lats), min(lons), max(lons)
    squash = math.cos(math.radians((south + north) / 2))
    width_km = (east - west) * 111.2 * squash          # 1 degree of latitude = ~111.2 km
    height_km = (north - south) * 111.2
    ax.plot([west, east, east, west, west], [south, south, north, north, south],
            color="#666666", linewidth=1,
            label=f"Data boundary: {width_km:.1f} km x {height_km:.1f} km")

    # Each route in its own style, named in the legend (with its length) and on the map
    routes = {name: path for name, path in (routes or {}).items() if path}  # skip None
    route_points = [xy(n) for p in routes.values() for n in p]

    def far_from_routes(points):                       # the point farthest from every route,
        return max(points, key=lambda p: min([abs(p[0] - x) + abs(p[1] - y)   # so labels
                                              for x, y in route_points], default=1))  # don't hide them

    for name, path in routes.items():
        color, width, style = ROUTE_STYLES[name]
        ax.plot(*line(path), color=color, linewidth=width, linestyle=style,
                zorder=10 - width,                     # wider lines sit underneath
                label=f"{name}: {route_km(graph, path):.2f} km, {len(path) - 1} segments")
        others = {n for other, p in routes.items() if other != name for n in p}
        own = [n for n in path if n not in others] or path   # nodes only this route uses
        ax.annotate(name, xy(own[len(own) // 2]), ha="center", va="center", fontsize=9,
                    color="#191919", bbox=box(edge=color), zorder=10)

    # Road closures: a red band under each closed street, plus a no-entry sign and a
    # "CLOSED" label on it, so an audience can see exactly what is blocked
    if closed:
        ax.add_collection(LineCollection([[xy(u), xy(v)] for u, v in closed], colors=CLOSURE_BAND,
                                         linewidths=12, capstyle="round", zorder=2.5,
                                         label="Road closure"))
        closed_points = defaultdict(list)              # street name -> points along it
        for u, v in closed:
            street = next(name for nbr, _, name in graph[u] if nbr == v)
            closed_points[street].append(xy(u))
        for street, points in closed_points.items():
            spot = far_from_routes(points)             # the part of the street no route covers
            ax.plot(*spot, "o", color=CLOSURE_RED, markersize=17, zorder=13,
                    markeredgecolor="white", markeredgewidth=2)       # red disc ...
            ax.plot(*spot, "_", color="white", markersize=10, markeredgewidth=3.5,
                    zorder=14)                                        # ... with a white bar
            ax.annotate(f"CLOSED: {street}", spot, xytext=(14, -4), textcoords="offset points",
                        fontsize=9.5, fontweight="bold", color="#191919",
                        bbox=box(edge=CLOSURE_RED), zorder=15)

    if routes:                                         # all routes share start and goal
        path = next(iter(routes.values()))
        for node, name, shape in [(path[0], "Ambulance", "o"), (path[-1], "Incident", "s")]:
            ax.plot(*xy(node), shape, color="#191919", markersize=10, zorder=11,
                    markeredgecolor="white", markeredgewidth=2)
            ax.annotate(name, xy(node), xytext=(9, 7), textcoords="offset points",
                        fontsize=11, color="#191919", bbox=box(), zorder=12)

    # Name each main road at the spot farthest from the routes (ignoring its ends)
    for name, points in main_roads.items():
        middle = sorted(points)[len(points) // 10: len(points) * 9 // 10]
        ax.annotate(name, far_from_routes(middle), ha="center", va="center", fontsize=8.5,
                    color="#666666", bbox=box(), zorder=3)

    ax.set_aspect(1 / squash)                          # so 1 km looks the same both ways
    ax.set_anchor("S")                                 # sit the map right above the legend
    ax.set_title(f"Area covered by the data: {len(coords):,} nodes, "
                 f"{len(drivable) + len(other):,} edges", loc="left", color="#191919")
    ax.set_xlabel("Longitude", color="#666666")
    ax.set_ylabel("Latitude", color="#666666")
    ax.tick_params(colors="#666666")
    for spine in ax.spines.values():                   # the data boundary is the frame
        spine.set_visible(False)
    ax.margins(0.02)
    # The legend belongs to the whole figure (not the map), so it stays on screen
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"Map saved to {filename}")
    plt.show()


# --------------------------------------------------------------------------
# 7. Adjacency matrix: the data structure we compare the adjacency list with
# --------------------------------------------------------------------------
def build_matrix(graph):
    """adjecency matrix version of the graph, returned as a list of lists """

    index = {node: i for i, node in enumerate(graph)}
    V = len(graph)
    matrix = [[0.0] * V for _ in range(V)]
    for node in graph:
        for nbr, km, name in graph[node]:
            matrix[index[node]][index[nbr]] = km
    return matrix


def bfs_matrix(matrix, start, goal):
    """
    Scanning all V cells of a row for every node makes this O(V^2), against
    O(V + E) for bfs() on the adjacency list.
    """
    parent = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            return build_path(parent, goal)
        for nbr, km in enumerate(matrix[node]):
            if km and nbr not in parent:
                parent[nbr] = node
                queue.append(nbr)
    return None


def check_route(graph, path, start, goal, closed=frozenset()):
    """Shared checks: a real route from start to goal that avoids closed roads."""
    assert isinstance(path, list) and path, f"should return a list of nodes, got {path!r}"
    assert path[0] == start and path[-1] == goal, "the route must start at start and end at goal"
    assert len(set(path)) == len(path), "the route visits the same node twice"
    for u, v in zip(path, path[1:]):
        assert any(nbr == v for nbr, _, _ in graph[u]), f"there is no road from {u} to {v}"
        assert (u, v) not in closed, f"the route drives through the closed road ({u}, {v})"


# --------------------------------------------------------------------------
# Demo: dispatch an ambulance, then reroute around a closure
# --------------------------------------------------------------------------
def demo(graph, coords):
    """The route demo from the main file: BFS, DFS, Dijkstra, a closure and the map."""
    # Adjacency list vs adjacency matrix: how much would each store?
    V = len(graph)
    E = sum(len(nbrs) for nbrs in graph.values()) // 2
    print(f"Drivable network: {V:,} nodes, {E:,} road segments")
    print(f"  adjacency list   O(V+E): {V + 2 * E:>10,} stored entries")
    print(f"  adjacency matrix O(V^2): {V * V:>10,} cells\n")

    # GPS points snapped onto the road network (swap in your own coordinates)
    start = nearest_node(graph, coords, 42.3048, -83.2501)   # ambulance (Michigan Ave & Tenny St)
    goal = nearest_node(graph, coords, 42.2959, -83.2516)    # 911 call (Cass St & Nowlin St)
    print(f"Ambulance at: {streets_at(graph, start)}")
    print(f"Incident at:  {streets_at(graph, goal)}\n")

    path, km = dijkstra(graph, start, goal)
    if path is None:
        raise SystemExit("No drivable route between these two points.")
    bfs_path = bfs(graph, start, goal)
    dfs_path = dfs(graph, start, goal)

    print(f"{'Algorithm':10}{'segments':>9}{'km':>7}")
    print(f"{'BFS':10}{len(bfs_path) - 1:>9}{route_km(graph, bfs_path):>7.2f}  fewest segments")
    print(f"{'DFS':10}{len(dfs_path) - 1:>9}{route_km(graph, dfs_path):>7.2f}  a route, not a short one")
    print(f"{'Dijkstra':10}{len(path) - 1:>9}{km:>7.2f}  shortest distance")
    print(f"Route: {directions(graph, path)}\n")

    # A crash blocks a street on that route: close it and reroute.
    blocked = "Cass Street and Nowlin Street"
    closed = close_street(graph, "Cass Street") | close_street(graph, "Nowlin Street")
    print(f"CLOSED: {blocked}")
    if dfs(graph, start, goal, closed) is None:   # DFS answers "is there ANY way in?"
        print("The incident is cut off - no open route exists.")
    else:                                         # Dijkstra then finds the best way in
        new_path, new_km = dijkstra(graph, start, goal, closed)
        print(f"Rerouted: {new_km:.2f} km (+{new_km - km:.2f} km)")
        print(f"Route: {directions(graph, new_path)}")

    # Map: BFS, DFS and Dijkstra routes, the closure, and the reroute if there is one
    reroute, _ = dijkstra(graph, start, goal, closed)    # None if the incident is cut off
    plot_area(graph, coords, {"BFS": bfs_path, "DFS": dfs_path, "Dijkstra": path,
                              "Dijkstra reroute": reroute}, closed=closed)


def custom_route():
    start = nearest_node(graph, coords, 42.3048, -83.2501)
    goal = nearest_node(graph, coords, 42.2959, -83.2516)
    closed = set()
    while True:
        #default to demo
        start_latitude, start_longitude = coords[start]
        goal_latitude, goal_longitude = coords[goal]


        print(f"\nStart: {start_latitude}, {start_longitude}")
        print(f"Incident: {goal_latitude}, {goal_longitude}")
        print(f"Closed streets: {sorted(get_street_names(graph, closed))}")

        print("\n-----Route Configuration-----\n")
        print("OPTIONS:\n")
        print("Set Start")
        print("Set Incident")
        print("Close Street")
        print("List Closures")
        print("Reopen Street")
        print("Calculate Route")
        print("EXIT")

        choice = input("Option: ")

        if choice == "Set Start":
            print("\nRecommended to include up to ten-thousandsth\n")
            usrCoords = input("Input Latitude,Longitude [Enter to keep current]: ").strip()
            if usrCoords:
                latitude, longitude = map(float, usrCoords.split(","))
                start = nearest_node(graph, coords, latitude, longitude)
        elif choice == "Set Incident":
            print("\nRecommended to include up to ten-thousandsth\n")
            usrCoords = input("Input Latitude,Longitude [Enter to keep current]: ").strip()
            if usrCoords:
                latitude, longitude = map(float, usrCoords.split(","))
                goal = nearest_node(graph, coords, latitude, longitude)
        elif choice == "Close Street":
            street = input("\nName of street being closed: ")

            if not street:
                print("Enter a street name")
                continue

            street_edges = close_street(graph, street)

            if not street_edges:
                print(f"No drivable street found with the exact name {street!r}")
            elif street_edges <= closed:
                print(f"{street} is already closed")
            else:
                closed.update(street_edges)
                print(f"Closed {street}")
            
        elif choice == "List Closures":
            streets = get_street_names(graph, closed)
            if streets:
                print("Closed Streets:")
                for street in streets:
                    print(f" - {street}")
                print("\n")
            else:
                print("No streets currently closed\n")
        elif choice == "Reopen Street":
            street = input("\nName of street being opened: ")
            
            if not street:
                print("Enter a street name")
                continue
            
            street_edges = close_street(graph, street)
            
            if not street_edges:
                print(f"No drivable street found with the exact name {street!r}")
            elif street_edges <= closed:
                print(f"{street} is already closed")
            else:
                closed.difference_update(street_edges)
                print(f"Opened {street}")

        elif choice == "Calculate Route":
            bfs_path = bfs(graph, start, goal, closed)
            dfs_path = dfs(graph, start, goal, closed)
            dijkstra_path, dijkstra_km = dijkstra(graph, start, goal, closed)

            if dijkstra_path is None:
                print("No Route is possible\n")
                reroute = None
            else:
                reroute = dijkstra_path
                print(f"Shortest open route: {dijkstra_km:.2f} km")

            plot_area(graph, coords, {
                "BFS": bfs_path,
                "DFS": dfs_path,
                "Dijkstra reroute": reroute,
                },
                closed = closed,
                )

        elif choice == "EXIT":
            break
        else:
            print("\nNot a valid input, type the option exactly as shown\n")


if __name__ == "__main__":
    for path in (NODES_FILE, EDGES_FILE):              # a clear message instead of a crash
        if not os.path.exists(path):
            sys.exit(f"Can't find {os.path.basename(path)}. Put road_nodes.csv and "
                     f"road_edges.csv in the same folder as this file:\n    {BASE_DIR}")
    graph, coords = load_graph()

    #menu
    menu = True
    while menu == True:
        print("\n-----Emergency Route Planner Menu-----\n")
        print("OPTIONS:\n")
        print("Demo")
        print("Start Route")
        print("EXIT")
        
        choice = input("Option: ")

        if choice == "Demo":
            demo(graph, coords)

        elif choice == "Start Route":
            custom_route()

        elif choice == "EXIT":
            menu = False

        else:
            print("\nNot a valid input, type the option exactly as shown\n")