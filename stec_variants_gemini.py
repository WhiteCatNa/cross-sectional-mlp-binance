import torch
import torch.nn as nn

import xs_seq
import xs_seq_models

class CorrSTECLayer(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float, n_nodes: int):
        super().__init__()
        self.attn = xs_seq_models.InterpretableMHA(d, heads, dropout)
        self.temp = nn.Parameter(torch.ones(1))
        self.e1 = nn.Parameter(torch.randn(n_nodes, xs_seq_models.GRAPH_RANK) * 0.1)
        self.e2 = nn.Parameter(torch.randn(n_nodes, xs_seq_models.GRAPH_RANK) * 0.1)
        self.w_h = nn.Linear(d, d)
        self.w_g = nn.Linear(d, d, bias=False)
        self.gate = xs_seq_models.GateAddNorm(d, d, dropout)
        self.last_graph = None

    def forward(self, e, x_raw, day_idx, coin_idx, n_days: int, n_nodes: int):
        n, L, d = e.shape
        temporal = self.attn(e, e)
        
        grid = e.new_zeros(n_days, n_nodes, L, d)
        grid[day_idx, coin_idx] = e
        
        grid_raw = e.new_zeros(n_days, n_nodes, L)
        grid_raw[day_idx, coin_idx] = x_raw[..., 0]
        
        mask = torch.zeros(n_days, n_nodes, dtype=torch.bool, device=e.device)
        mask[day_idx, coin_idx] = True
        
        # Pearson correlation
        u = grid_raw.mean(dim=2, keepdim=True)
        s = grid_raw.std(dim=2, keepdim=True, unbiased=False) + 1e-8
        normed = (grid_raw - u) / s
        corr = torch.bmm(normed, normed.transpose(1, 2)) / L
        
        gc = xs_seq_models.STECLayer._masked_softmax(corr / self.temp, mask)
        gl = xs_seq_models.STECLayer._masked_softmax((self.e1 @ self.e2.T).expand(n_days, -1, -1), mask)
        g = gc + gl
        self.last_graph = g.detach()
        
        mixed = torch.einsum('bij,bjtd->bitd', g, grid)[day_idx, coin_idx]
        spatial = self.w_h(e) + self.w_g(mixed)
        return self.gate(xs_seq_models.GRAPH_WEIGHT * spatial + (1 - xs_seq_models.GRAPH_WEIGHT) * temporal, e)

class VariantCorrGraphTFT(nn.Module):
    def __init__(self, n_in: int, H: int, d: int, heads: int, dropout: float, n_nodes: int):
        super().__init__()
        self.n_nodes = n_nodes
        self.vsn = xs_seq_models.VariableSelection(n_in, d, dropout)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.post_enc = xs_seq_models.GateAddNorm(d, d, dropout)
        self.h_emb = nn.Parameter(torch.randn(H, d) * 0.1)
        self.dec1 = xs_seq_models.TemporalDecoder(d, heads, dropout)
        self.st = CorrSTECLayer(d, heads, dropout, n_nodes)
        self.pred_emb = nn.Linear(1, d)
        self.dec2 = xs_seq_models.TemporalDecoder(d, heads, dropout)

    def forward(self, x, day_idx=None, coin_idx=None, n_days=None):
        xi, w = self.vsn(x)
        e, state = self.enc(xi)
        e = self.post_enc(e, xi)
        q = self.h_emb.expand(x.shape[0], -1, -1)
        
        e = self.st(e, x, day_idx, coin_idx, n_days, self.n_nodes)
        q1 = self.dec1(e, q, state)
        q2 = self.dec2(e, q + self.pred_emb(q1.unsqueeze(-1)), state)
        k = xs_seq_models.CASCADE_SPLIT
        return {'pred': torch.cat([q1[:, :k], q2[:, k:]], dim=1), 'q1': q1, 'q2': q2, 'vsn_weights': w}

class VariantFeatDropTFT(nn.Module):
    def __init__(self, n_in: int, H: int, d: int, heads: int, dropout: float, n_nodes: int):
        super().__init__()
        self.n_nodes = n_nodes
        self.vsn = xs_seq_models.VariableSelection(n_in, d, dropout)
        self.vsn_norm = nn.LayerNorm(d)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.post_enc = xs_seq_models.GateAddNorm(d, d, dropout)
        self.h_emb = nn.Parameter(torch.randn(H, d) * 0.1)
        self.dec1 = xs_seq_models.TemporalDecoder(d, heads, dropout)
        self.st = xs_seq_models.STECLayer(d, heads, dropout, n_nodes)
        self.pred_emb = nn.Linear(1, d)
        self.dec2 = xs_seq_models.TemporalDecoder(d, heads, dropout)

    def forward(self, x, day_idx=None, coin_idx=None, n_days=None):
        if self.training:
            mask = (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > 0.1).float() / 0.9
            x = x * mask
            
        xi, w = self.vsn(x)
        xi = self.vsn_norm(xi)
        e, state = self.enc(xi)
        e = self.post_enc(e, xi)
        q = self.h_emb.expand(x.shape[0], -1, -1)
        
        e = self.st(e, day_idx, coin_idx, n_days, self.n_nodes)
        q1 = self.dec1(e, q, state)
        q2 = self.dec2(e, q + self.pred_emb(q1.unsqueeze(-1)), state)
        k = xs_seq_models.CASCADE_SPLIT
        return {'pred': torch.cat([q1[:, :k], q2[:, k:]], dim=1), 'q1': q1, 'q2': q2, 'vsn_weights': w}

def build_corrgraph(n_in, n_nodes, cfg):
    return VariantCorrGraphTFT(
        n_in=n_in, 
        H=xs_seq.HORIZON, 
        d=cfg.get('d', xs_seq_models.D_MODEL), 
        heads=cfg.get('heads', xs_seq_models.HEADS), 
        dropout=cfg.get('dropout', xs_seq_models.DROPOUT), 
        n_nodes=n_nodes
    )

def build_featdrop(n_in, n_nodes, cfg):
    return VariantFeatDropTFT(
        n_in=n_in, 
        H=xs_seq.HORIZON, 
        d=cfg.get('d', xs_seq_models.D_MODEL), 
        heads=cfg.get('heads', xs_seq_models.HEADS), 
        dropout=cfg.get('dropout', xs_seq_models.DROPOUT), 
        n_nodes=n_nodes
    )

VARIANTS = {
    "v_stec_corrgraph": {
        "build": build_corrgraph,
        "loss": xs_seq_models.loss_fn
    },
    "v_stec_featdrop": {
        "build": build_featdrop,
        "loss": xs_seq_models.loss_fn
    }
}
