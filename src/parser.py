# src/parser.py
"""
Parser for the TSPLIB/CVRPLIB file format (Task 2a: "Write a small parser
for the TSPLIB/CVRPLIB file format yourself").

File layout (Augerat Set A):
    NAME : A-n32-k5
    COMMENT : (...)
    TYPE : CVRP
    DIMENSION : 32
    EDGE_WEIGHT_TYPE : EUC_2D
    CAPACITY : 100
    NODE_COORD_SECTION
     1 82 76            <- node id, x, y   (node ids start at 1)
     ...
    DEMAND_SECTION
    1 0                 <- node id, demand
    ...
    DEPOT_SECTION
     1                  <- depot node id
     -1                 <- end of section
    EOF

Our internal convention (see src/instance.py): depot = index 0,
customers = indices 1..n. The parser therefore puts the depot first and
renumbers the remaining nodes in file order.
"""

import os
import re

from src.instance import Instance


SECTIONS = {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}


def load_bks(path):
    """
    Read the BKS table (instances/bks.txt): one 'name value' pair per line.
    Lines starting with '#' are comments. Returns {name: value}.
    """
    table = {}
    if not os.path.exists(path):
        return table
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, value = line.split()[:2]
            table[name] = int(value)
    return table


def parse(path, bks=None):
    """
    Read a CVRPLIB .vrp file and return an Instance.

    path : path to the .vrp file
    bks  : best-known solution value. If None, it is looked up in
           bks.txt next to the .vrp file (values taken from CVRPLIB).
    """
    header = {}
    coords_by_id = {}
    demand_by_id = {}
    depot_ids = []
    section = None

    with open(path) as f:
        for raw in f:
            line = raw.strip()                  # removes leading/trailing spaces
            if not line:
                continue
            if line == "EOF":
                break

            # --- section headers -------------------------------------------
            if line in SECTIONS:
                section = line
                continue

            # --- header lines: "KEY : VALUE" --------------------------------
            if section is None:
                if ":" in line:
                    key, value = line.split(":", 1)
                    header[key.strip().upper()] = value.strip()
                continue

            # --- section contents --------------------------------------------
            parts = line.split()
            if section == "NODE_COORD_SECTION":
                node_id, x, y = int(parts[0]), float(parts[1]), float(parts[2])
                # keep integers as int (all Set A coordinates are integers)
                coords_by_id[node_id] = (int(x) if x.is_integer() else x,
                                         int(y) if y.is_integer() else y)
            elif section == "DEMAND_SECTION":
                demand_by_id[int(parts[0])] = int(parts[1])
            elif section == "DEPOT_SECTION":
                node_id = int(parts[0])
                if node_id == -1:               # end of depot section
                    section = None
                else:
                    depot_ids.append(node_id)

    # --- sanity checks: fail loudly instead of producing a wrong instance ---
    name = header.get("NAME", os.path.splitext(os.path.basename(path))[0])
    if header.get("EDGE_WEIGHT_TYPE", "EUC_2D") != "EUC_2D":
        raise ValueError(f"{name}: only EUC_2D is supported, "
                         f"got {header['EDGE_WEIGHT_TYPE']}")
    if len(depot_ids) != 1:
        raise ValueError(f"{name}: expected exactly one depot, got {depot_ids}")
    dimension = int(header["DIMENSION"])
    if len(coords_by_id) != dimension or len(demand_by_id) != dimension:
        raise ValueError(f"{name}: DIMENSION = {dimension}, but read "
                         f"{len(coords_by_id)} coordinates and "
                         f"{len(demand_by_id)} demands")

    # --- renumber: depot -> 0, customers -> 1..n (in file order) ------------
    depot = depot_ids[0]
    order = [depot] + [i for i in sorted(coords_by_id) if i != depot]
    coords = [coords_by_id[i] for i in order]
    demand = [demand_by_id[i] for i in order]
    if demand[0] != 0:
        raise ValueError(f"{name}: depot demand should be 0, got {demand[0]}")

    Q = int(header["CAPACITY"])

    # --- fleet size K: Set A names encode it ("A-n32-k5" -> K = 5) ----------
    K = None
    if "TRUCKS" in header:
        K = int(header["TRUCKS"])
    else:
        m = re.search(r"-k(\d+)", name)
        if m:
            K = int(m.group(1))

    # --- BKS from bks.txt (CVRPLIB values), not from the COMMENT line -------
    if bks is None:
        table = load_bks(os.path.join(os.path.dirname(path), "bks.txt"))
        bks = table.get(name)

    # CVRPLIB rounds distances to the nearest integer -> round_dist=True
    return Instance(name, coords, demand, Q, K=K, bks=bks,
                    penalty=0, round_dist=True)


def read_sol(path):
    """
    Read a CVRPLIB .sol file and return (routes, cost).

    Format:
        Route #1: 21 31 19 17 13 7 26
        ...
        Cost 784

    In CVRPLIB solution files the depot is node 0 and customers are numbered
    1..n, which is exactly our internal convention, so no renumbering is needed.
    cost is None if the file has no 'Cost' line.
    """
    routes, cost = [], None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if line.lower().startswith("route"):
                _, customers = line.split(":", 1)
                routes.append([int(c) for c in customers.split()])
            elif line.lower().startswith("cost"):
                cost = float(line.split()[1])
                if cost.is_integer():
                    cost = int(cost)
    return routes, cost
