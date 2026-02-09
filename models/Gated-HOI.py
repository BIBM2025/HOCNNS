import torch
import torch.nn as nn
from models.encoders.symm_triu_mlp import SymmetricTriuMLPEncoder
from models.encoders.score_pool import ScorePool
from models.gating.gate_net import GateNet


class HOCNNS(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.f_enc = SymmetricTriuMLPEncoder(
            cfg.n_roi, cfg.feat_dim, cfg.mlp_hidden_dim, cfg.dropout
        )
        self.s_enc = SymmetricTriuMLPEncoder(
            cfg.n_roi, cfg.feat_dim, cfg.mlp_hidden_dim, cfg.dropout
        )

        self.embed_f = nn.Parameter(torch.randn(1, cfg.n_roi, cfg.feat_dim) * 0.02)
        self.embed_s = nn.Parameter(torch.randn(1, cfg.n_roi, cfg.feat_dim) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.feat_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.feat_dim * cfg.ffn_mult,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.self_f = nn.TransformerEncoder(layer, cfg.self_layers)
        self.self_s = nn.TransformerEncoder(layer, cfg.self_layers)

        self.pool_f = ScorePool(cfg.feat_dim)
        self.pool_s = ScorePool(cfg.feat_dim)

        self.gate = GateNet(cfg.n_roi, cfg.gate_hidden_dim, cfg.dropout, cfg.z_sf_dim)

        self.cls = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.feat_dim * 2 + cfg.z_sf_dim, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def forward(self, fmri, msn, sfc):
        x_f = fmri[:, 0].reshape(fmri.size(0), -1, fmri.size(-1))
        x_s = msn[:, 0].reshape(msn.size(0), -1, msn.size(-1))

        f = self.self_f(self.f_enc(x_f).view(fmri.size(0), -1, self.embed_f.size(-1)) + self.embed_f)
        s = self.self_s(self.s_enc(x_s).view(msn.size(0), -1, self.embed_s.size(-1)) + self.embed_s)

        zf, wf = self.pool_f(f)
        zs, ws = self.pool_s(s)

        g, z_sf = self.gate(sfc.view(sfc.size(0), -1))
        fused = torch.cat([zf * g[:, :1], zs * g[:, 1:], z_sf], dim=1)

        return self.cls(fused), {"w_f": wf, "w_s": ws, "g": g}