import math
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter


class GraphConvolution(torch.nn.Module):
    def __init__(self, in_features, out_features, dropout, act=torch.relu, bias=False):
        super(GraphConvolution, self).__init__()
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()
        self.act = act
        self.dropout = nn.Dropout(dropout)

    def reset_parameters(self):
        stdv = math.sqrt(1.0 / (self.weight.size(0) + self.weight.size(1)))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        x = self.dropout(input)
        support = torch.matmul(x, self.weight)
        output = torch.matmul(adj, support)
        if self.bias is not None:
            output = output + self.bias
        return self.act(output)


class PositionalEncoding1D(nn.Module):
    def __init__(self, channels):
        super(PositionalEncoding1D, self).__init__()
        self.channels = channels
        inv_freq = 1.0 / (10000 ** (torch.arange(0, channels, 2).float() / channels))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, tensor):
        batch_size, x, orig_ch = tensor.shape
        pos_x = torch.arange(x, device=tensor.device).type(self.inv_freq.type())
        sin_inp_x = torch.einsum("i,j->ij", pos_x, self.inv_freq)
        emb_x = torch.cat((sin_inp_x.sin(), sin_inp_x.cos()), dim=-1)
        emb = torch.zeros((x, self.channels), device=tensor.device).type(tensor.type())
        emb[:, : self.channels] = emb_x
        return emb[None, :, :].repeat(batch_size, 1, 1)


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, feat_dim, max_len):
        super(LearnablePositionalEncoding, self).__init__()
        self.pos_encoding = nn.Embedding(max_len, feat_dim)
        self.transformer_pos_encoding = PositionalEncoding1D(feat_dim)

    def forward(self, x):
        seq_len = x.size(1)
        transformer_pos_encoded = self.transformer_pos_encoding(x)
        positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device)
        vit_pos_encoded = self.pos_encoding(positions)
        x_pos = x + transformer_pos_encoded + vit_pos_encoded
        return x_pos


class HCCGCN(nn.Module):
    def __init__(self, feat_dim, hidden_size, num_classes, nhead, dropout):
        super(HCCGCN, self).__init__()
        self.LPE = LearnablePositionalEncoding(feat_dim, 116)
        self.SPE = LearnablePositionalEncoding(feat_dim, 116)
        self.attn_g2s = nn.MultiheadAttention(embed_dim=feat_dim,
                                              num_heads=nhead,
                                              dropout=dropout,
                                              batch_first=True)
        self.attn_s2f = nn.MultiheadAttention(embed_dim=feat_dim,
                                              num_heads=nhead,
                                              dropout=dropout,
                                              batch_first=True)
        self.norm_s = nn.LayerNorm(feat_dim)
        self.norm_f = nn.LayerNorm(feat_dim)
        self.layerNorm = nn.LayerNorm(feat_dim)

        # ---------- Graph & classifier ----------
        self.gcn = GraphConvolution(feat_dim, hidden_size, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(274 * hidden_size, 274 * hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(274 * hidden_size // 2, 274 * hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(274 * hidden_size // 4, num_classes)
        )

    def forward(self, fmri_feat, gene_feat, smri_feat, adj):
        B = fmri_feat.size(0)
        # ---------- Projection ----------
        xg = gene_feat
        xs = self.SPE(smri_feat)
        xf = self.LPE(fmri_feat)
        x1 = torch.cat((xg, xs, xf), dim=1)
        # ---------- 因果级联 ----------
        # 第一层：Gene -> sMRI (基因决定结构)
        g2s_out, g2s_w = self.attn_g2s(xs, xg, xg)  # Query = sMRI, Key/Value = Gene
        xs_hat = xs + self.layerNorm(g2s_out)
        # 第二层：Structure -> Function (结构决定功能)
        s2f_out, s2f_w = self.attn_s2f(xf, xs_hat, xs_hat)  # Query = fMRI, Key/Value = sMRI (经过G增强后的)
        xf_hat = xf + self.layerNorm(s2f_out)
        attn_output = torch.cat((xg, xs_hat, xf_hat), dim=1)
        # ---------- Graph aggregation ----------
        x = x1 + self.layerNorm(attn_output)
        h = self.gcn(x, adj)
        logits = self.classifier(h.reshape(B, -1))
        return logits, {"xs": xs,
                        "xs_hat": xs_hat,
                        "xf_hat": xf_hat,
                        "g2s_w": g2s_w,
                        "s2f_w": s2f_w}


