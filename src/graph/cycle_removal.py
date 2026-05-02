import networkx as nx

def remove_cycles(edges):
    """
    Remove cycles from a directed graph by iteratively removing the lowest-weight edge in any cycle.
    edges: list of dictionaries, e.g., [{'src_skill_id': 1, 'dst_skill_id': 2, 'weight': 0.5, ...}]
    """
    G = nx.DiGraph()
    for e in edges:
        G.add_edge(e['src_skill_id'], e['dst_skill_id'], weight=e['weight'])

    while True:
        try:
            cycle = nx.find_cycle(G, orientation='original')
            # cycle is a list of edges, e.g. [(u, v), (v, w), (w, u)]
            
            # Find the edge in the cycle with the minimum weight
            min_weight = float('inf')
            min_edge = None
            
            for edge in cycle:
                u, v = edge[0], edge[1]
                w = G[u][v]['weight']
                if w < min_weight:
                    min_weight = w
                    min_edge = (u, v)
                    
            # Remove the weakest edge
            G.remove_edge(*min_edge)
        except nx.NetworkXNoCycle:
            break

    # Reconstruct edges list based on the acyclic graph
    # Keep original metadata if needed, but we can reconstruct it
    valid_edges = set(G.edges())
    
    acyclic_edges = []
    for e in edges:
        if (e['src_skill_id'], e['dst_skill_id']) in valid_edges:
            acyclic_edges.append(e)
            
    return acyclic_edges
