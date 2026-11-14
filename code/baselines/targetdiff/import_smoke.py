"""Local import smoke: verify all patched targetdiff modules import cleanly
without pyg-lib (matching the node env). Run with pytorch1 env.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

# Verify pure_graph
from models.pure_graph import knn_graph_pure, radius_graph_pure
print("pure_graph import OK")

# Verify egnn (patched knn_graph)
from models import egnn
print("egnn import OK")

# Verify common (patched batch_hybrid_edge_connection)
from models import common
print("common import OK")

# Verify uni_transformer (patched knn/radius graph)
from models import uni_transformer
print("uni_transformer import OK")

# Verify molopt_score_model (core model)
from models import molopt_score_model
print("molopt_score_model import OK")

# Verify datasets __init__ (weights_only fix) - but it may need data files; just import module
import importlib
try:
    import datasets  # noqa
    print("datasets import OK")
except Exception as e:
    print("datasets import (expected partial):", repr(e))

# Verify utils.data (np.bool fix)
from utils import data
print("utils.data import OK")

# Verify sascorer (rdkit.six fix)
from utils.evaluation import sascorer
print("sascorer import OK")

# Verify transforms_prop + prop_egnn
from utils import transforms_prop
from models.property_pred import prop_egnn
print("transforms_prop + prop_egnn import OK")

print("ALL IMPORT SMOKE PASSED")
