"""Stage 3 GNN: residual predictor g_theta (message passing with edge features).

Predicts a per-customer scalar (the residual between the computable Newton step and the
oracle future dual), in normalized (mean-arc-distance) units. Depot output is masked.
Backbone: GINEConv (uses edge features) with LayerNorm + residual; an MLP readout head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv
from torch_geometric.utils import scatter
from torch_geometric.utils import softmax as edge_softmax


class CorrectionGNN(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int = 2, hidden: int = 64,
                 layers: int = 3, dropout: float = 0.0, drop_capacity: bool = False,
                 cap_feature_idx=None):
        super().__init__()
        self.in_dim = in_dim
        self.edge_dim = edge_dim
        self.hidden = hidden
        self.layers = layers
        self.drop_capacity = drop_capacity
        # indices of capacity-aware node features [d_i/Q, delta uses Q-free...]; for the
        # ablation we zero d_i/Q (col 2) and the global fleet-tightness (handled by caller).
        self.cap_feature_idx = cap_feature_idx or []

        self.enc = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                nn.Linear(hidden, hidden))
            self.convs.append(GINEConv(mlp, edge_dim=edge_dim, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))

    def forward(self, data):
        x, ei, ea = data.x, data.edge_index, data.edge_attr
        if self.drop_capacity and self.cap_feature_idx:
            x = x.clone()
            x[:, self.cap_feature_idx] = 0.0
        h = self.enc(x)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(torch.relu(norm(conv(h, ei, ea))))
        return self.head(h).squeeze(-1)            # (N,)


class EdgeNodeBlock(nn.Module):
    """Symmetric edge<->node block on a sparse (bidirectional) kNN graph.

    Sparse adaptation of the TSP one-tree ``SymmetricEdgeNodeBlock``: it keeps an evolving
    per-edge state ``e`` (the input geometry ``edge_attr`` stays constant) and alternates
      * edge -> node: attention-gated message aggregation (softmax over each node's in-edges),
      * node -> edge: update from [edge state, edge_attr, symmetric node terms, symmetric
        rich-edge-summary terms]. Symmetry in (src, dst) keeps ``e`` identical on the two
        directed copies of an undirected kNN edge, so no explicit symmetrization is needed
        (``featurize`` emits symmetric edge_attr + both arcs).
    """

    def __init__(self, node_dim: int, edge_dim: int, edge_attr_dim: int,
                 edge_hidden_mult: int = 3, update_edge: bool = True):
        super().__init__()
        # node-update path (always present)
        self.e2n_msg = nn.Sequential(nn.Linear(edge_dim + edge_attr_dim, node_dim),
                                     nn.SiLU(), nn.Linear(node_dim, node_dim))
        self.e2n_gate = nn.Sequential(nn.Linear(edge_dim + edge_attr_dim, node_dim),
                                      nn.SiLU(), nn.Linear(node_dim, 1))
        self.node_update = nn.Sequential(nn.Linear(2 * node_dim, node_dim),
                                         nn.SiLU(), nn.Linear(node_dim, node_dim))
        self.node_norm = nn.LayerNorm(node_dim)
        # edge-update path: only built when the next block (or, on the last block, the readout)
        # consumes the updated edge state. The readout uses node states only, so the final block
        # is node-only -- skipping its edge update saves compute and leaves no dead parameters.
        self.update_edge = bool(update_edge)
        if self.update_edge:
            self.summary_proj = nn.Sequential(nn.Linear(3 * edge_dim, edge_dim), nn.SiLU())
            edge_in = edge_dim + edge_attr_dim + 2 * node_dim + 2 * edge_dim
            edge_hidden = edge_dim * max(1, int(edge_hidden_mult))
            self.edge_update = nn.Sequential(nn.Linear(edge_in, edge_hidden),
                                             nn.SiLU(), nn.Linear(edge_hidden, edge_dim))
            self.edge_norm = nn.LayerNorm(edge_dim)

    def forward(self, h, e, edge_attr, edge_index, N):
        src, dst = edge_index[0], edge_index[1]
        ein = torch.cat([e, edge_attr], dim=-1)
        msg = self.e2n_msg(ein)                                  # (E, node_dim)
        gate = self.e2n_gate(ein).squeeze(-1)                    # (E,)
        attn = edge_softmax(gate, dst, num_nodes=N)             # softmax over in-edges per node
        agg = scatter(attn.unsqueeze(-1) * msg, dst, dim=0, dim_size=N, reduce="sum")
        h = self.node_norm(h + self.node_update(torch.cat([h, agg], dim=-1)))
        if not self.update_edge:
            return h, e

        # rich per-node edge summary [mean, std, max] over incident (in-)edges -> edge_dim
        e_mean = scatter(e, dst, dim=0, dim_size=N, reduce="mean")
        e_dev = e - e_mean[dst]
        e_std = scatter(e_dev * e_dev, dst, dim=0, dim_size=N, reduce="mean").clamp_min(1e-8).sqrt()
        e_max = scatter(e, dst, dim=0, dim_size=N, reduce="max")
        summ = self.summary_proj(torch.cat([e_mean, e_std, e_max], dim=-1))   # (N, edge_dim)

        hi, hj = h[src], h[dst]
        si, sj = summ[src], summ[dst]
        pair = torch.cat([e, edge_attr, hi + hj, (hi - hj).abs(),
                          si + sj, (si - sj).abs()], dim=-1)
        e = self.edge_norm(e + self.edge_update(pair))
        return h, e


class EdgeNodeGNN(nn.Module):
    """Stage-3 residual predictor with an edge-centric backbone (drop-in for CorrectionGNN).

    Same I/O contract as :class:`CorrectionGNN` -- consumes a PyG ``Data`` with ``x`` (N,in_dim),
    ``edge_index`` (2,E), ``edge_attr`` (E,edge_dim) and returns a per-node scalar (N,). The depot
    output is masked by the caller. The backbone is ``layers`` :class:`EdgeNodeBlock`s on the
    sparse symmetric kNN graph (TSP-style edge<->node message passing), then an MLP node head.
    """

    def __init__(self, in_dim: int, edge_dim: int = 2, hidden: int = 64,
                 layers: int = 3, dropout: float = 0.0, drop_capacity: bool = False,
                 cap_feature_idx=None, edge_hidden: int = 32, edge_hidden_mult: int = 3):
        super().__init__()
        self.in_dim = in_dim
        self.edge_in_dim = edge_dim          # raw edge-attr dim (geometry), constant across layers
        self.hidden = hidden
        self.layers = layers
        self.edge_hidden = edge_hidden       # evolving edge-state dim
        self.drop_capacity = drop_capacity
        self.cap_feature_idx = cap_feature_idx or []

        self.node_embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                                        nn.Linear(hidden, hidden))
        self.edge_embed = nn.Sequential(nn.Linear(edge_dim, edge_hidden), nn.SiLU(),
                                        nn.Linear(edge_hidden, edge_hidden))
        self.blocks = nn.ModuleList([
            EdgeNodeBlock(hidden, edge_hidden, edge_dim, edge_hidden_mult=edge_hidden_mult,
                          update_edge=(i < layers - 1))      # last block is node-only (readout uses h)
            for i in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, data):
        x, ei, ea = data.x, data.edge_index, data.edge_attr
        if self.drop_capacity and self.cap_feature_idx:
            x = x.clone()
            x[:, self.cap_feature_idx] = 0.0
        N = x.shape[0]
        h = self.node_embed(x)
        e = self.edge_embed(ea)
        for blk in self.blocks:
            h, e = blk(h, e, ea, ei, N)
            h = self.drop(h)
        return self.head(h).squeeze(-1)            # (N,)


def build_gnn(cfg):
    """Instantiate the Stage-3 GNN from a checkpoint cfg, switching on ``cfg['backbone']``.

    Defaults to ``'gine'`` so pre-backbone checkpoints (no ``backbone`` key) keep loading the
    original :class:`CorrectionGNN`. New unsupervised runs write ``backbone='edgenode'``.
    """
    common = dict(in_dim=cfg["in_dim"], edge_dim=cfg.get("edge_dim", 2),
                  hidden=cfg.get("hidden", 64), layers=cfg.get("layers", 3),
                  dropout=cfg.get("dropout", 0.0),
                  drop_capacity=cfg.get("drop_capacity", False),
                  cap_feature_idx=cfg.get("cap_feature_idx", []))
    if cfg.get("backbone", "gine") == "edgenode":
        return EdgeNodeGNN(edge_hidden=cfg.get("edge_hidden", 32),
                           edge_hidden_mult=cfg.get("edge_hidden_mult", 3), **common)
    return CorrectionGNN(**common)


def masked_huber(pred, data, delta: float = 1.0):
    """Per-customer Huber loss, depot masked, averaged over customer nodes."""
    mask = data.cust_mask
    return nn.functional.huber_loss(pred[mask], data.y[mask], delta=delta)


def save_checkpoint(path, model, cfg):
    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, path)


def load_model(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ckpt["cfg"]
    model = build_gnn(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(map_location)   # actually place the model on the requested device (was missing)
    return model, cfg
