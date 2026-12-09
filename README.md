# Emergency-Vehicle-Route-Planner-Project
Find routes in a road network and reroute after road closures based on OpenStreetMap data
**Team:** Paul, Derek, Brandon 

## Files
- `main.py`: the program (BFS, DFS and Dijkstra routes, road closures, maps and benchmarks)
- `road_nodes.csv`, `road_edges.csv`: road data for west Dearborn, Michigan
- `benchmark_data/`: real road samples of 1,000 to 100,000 nodes for the benchmarks
- `data_area.png`: sample map output
- `report.pdf`: project report

## How to run
1. Keep the CSV files and the `benchmark_data` folder in the same folder as `main.py`.
2. Run `python main.py` with Python 3.8 or newer. matplotlib installs itself on the first run.
3. Type an option exactly as shown:
   - `Demo`: compares BFS, DFS and Dijkstra on one trip, closes two streets and draws the map
   - `Start Route`: set your own start and incident (`latitude,longitude`), close or reopen streets, and calculate a route
   - `Benchmarks`: compares the adjacency list with the adjacency matrix (about a minute) and saves `benchmark.png`
   - `EXIT`: quits

## Data
OpenStreetMap Michigan extract from Geofabrik (https://download.geofabrik.de/north-america/us/michigan.html), cut to a 3.0 × 2.7 km area of west Dearborn.

