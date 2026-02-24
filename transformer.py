# add all  your Encoder and Decoder code here
from  __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class EncoderConfig:
    vocab_size: int
    max_seq_len: int
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    dropout: float = 0.1
    pad_id: int = 0

@dataclass
class DecoderConfig:
    vocab_size: int
    max_seq_len: int
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    dropout: float = 0.1
    pad_id: int = 0

# positional embedding
class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        return self.pos_emb(pos)
    
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3*d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        # get q,k,v matrix
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # use q,k to compute the score
        scores = (q @ k.transpose(-2, -1)) / (self.d_head ** 0.5)
        if attn_mask is not None:
            scores = scores + attn_mask
        
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = attn @ v
        out = out.transpose(1,2).contiguous().view(B, T, self.d_model)
        out = self.out_proj(out)
        out = self.resid_dropout(out)
        return out, attn
    
    def _build_causal_mask(self, T, device):
        mask = torch.triu(
            torch.ones(T, T, device=device),
            diagonal=1
        )
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask.view(1, 1, T, T)
    
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor]:
        # self-attention
        a, attn = self.attn(self.ln1(x), attn_mask=attn_mask)
        # residual coneection
        x = x + a
        # feed-forward
        f = self.ffn(self.ln2(x))
        x = x + f
        return x, attn
    
class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
    def forward(self, x, pad_mask, casual_mask):
        mask = casual_mask if pad_mask is None else (pad_mask + casual_mask)
        attn_out, attn = self.attn(self.ln1(x), attn_mask=mask)
        x = x + attn_out
        ff_out = self.ffn(self.ln2(x))
        x = x + ff_out
        return x, attn 

    
class TransformerEncoder(nn.Module):
    def __init__(self, cfg:EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = LearnedPositionalEmbedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([
            EncoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.final_ln = nn.LayerNorm(cfg.d_model)

    def _build_padding_mask(self, x_ids: torch.Tensor) -> Optional[torch.Tensor]:
        if self.cfg.pad_id is None:
            return None
        # key padding: True where pad
        pad = (x_ids == self.cfg.pad_id)  # (B, T)
        if not pad.any():
            return None
        # additive mask: pad positions get -inf (block)
        mask = pad[:, None, None, :].float()  # (B,1,1,T)
        mask = mask * (-1e9)
        return mask
    
    def forward(self, x_ids: torch.Tensor, return_attn: bool = True) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # input: x_ids: (B, T)
        B, T = x_ids.shape
        if T > self.cfg.max_seq_len:
             raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}")
        x = self.tok_emb(x_ids) + self.pos_emb(x_ids)
        x = self.drop(x)

        attn_list: List[torch.Tensor] = []
        attn_mask = self._build_padding_mask(x_ids)
        for blk in self.blocks:
            x, attn = blk(x, attn_mask=attn_mask)
            if return_attn:
                attn_list.append(attn)
        x = self.final_ln(x)
        return x, attn_list
    
class TransformerDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [DecoderBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.pad_id = cfg.pad_id
        self.cfg = cfg
        self.drop = nn.Dropout(cfg.dropout)
    
    def _build_padding_mask(self, x_ids: torch.Tensor) -> Optional[torch.Tensor]:
        if self.cfg.pad_id is None:
            return None
        # key padding: True where pad
        pad = (x_ids == self.cfg.pad_id)  # (B, T)
        if not pad.any():
            return None
        # additive mask: pad positions get -inf (block)
        mask = pad[:, None, None, :].float()  # (B,1,1,T)
        mask = mask * (-1e9)
        return mask

    def _build_causal_mask(self, T, device):
        mask = torch.triu(
            torch.ones(T, T, device=device),
            diagonal=1
        )
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask.view(1, 1, T, T)

    def forward(self, x_ids, targets=None):
        B, T = x_ids.shape
        device = x_ids.device
        tok = self.token_emb(x_ids)
        pos = self.pos_emb(torch.arange(T,device=device))[None,:,:]
        x = self.drop(tok + pos)

        pad_mask = self._build_padding_mask(x_ids)

        causal_mask = self._build_causal_mask(T, device)

        attn_list=[]

        for block in self.blocks:
            x,attn = block(x,pad_mask,causal_mask)
            attn_list.append(attn)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits, attn_list

        loss = F.cross_entropy(
            logits.view(-1,logits.size(-1)),
            targets.view(-1)
        )
        return loss



