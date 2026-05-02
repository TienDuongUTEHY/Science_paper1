import pytest
import pandas as pd
from src.graph.cycle_removal import remove_cycles

def test_cycle_removal():
    edges = [
        {'src_skill_id': 1, 'dst_skill_id': 2, 'weight': 0.5},
        {'src_skill_id': 2, 'dst_skill_id': 3, 'weight': 0.6},
        {'src_skill_id': 3, 'dst_skill_id': 1, 'weight': 0.2}, # Cycle
    ]
    
    acyclic = remove_cycles(edges)
    assert len(acyclic) == 2
    # The edge with weight 0.2 should be removed
    weights = [e['weight'] for e in acyclic]
    assert 0.2 not in weights
    assert 0.5 in weights
    assert 0.6 in weights
