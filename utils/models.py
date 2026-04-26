import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1, causal: bool = False):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.causal = causal
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = tensor.size()
        tensor = tensor.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return tensor.transpose(1, 2)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        query = self._shape(self.q_proj(x))
        key = self._shape(self.k_proj(x))
        value = self._shape(self.v_proj(x))

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        if self.causal:
            seq_len = x.size(1)
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask[None, None, :, :], torch.finfo(scores.dtype).min)

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        context = torch.matmul(weights, value)
        context = context.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.hidden_size)
        return self.out_proj(context)


class FeedForward(nn.Module):
    def __init__(self, hidden_size: int, ff_hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, ff_hidden_size)
        self.linear2 = nn.Linear(ff_hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return self.dropout(x)


class EncoderBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, ff_hidden_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = MultiHeadSelfAttention(hidden_size, num_heads, dropout=dropout, causal=False)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ffn = FeedForward(hidden_size, ff_hidden_size, dropout=dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attention_mask=attention_mask)
        x = x + self.ffn(self.ln2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, ff_hidden_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = MultiHeadSelfAttention(hidden_size, num_heads, dropout=dropout, causal=True)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ffn = FeedForward(hidden_size, ff_hidden_size, dropout=dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attention_mask=attention_mask)
        x = x + self.ffn(self.ln2(x))
        return x


class EncoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_length: int,
        hidden_size: int,
        num_heads: int,
        num_layers: int,
        ff_hidden_size: int,
        dropout: float,
        num_sentiment_classes: int,
        num_category_classes: int,
        num_detail_classes: int = 3,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_length, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [
                EncoderBlock(hidden_size, num_heads, ff_hidden_size, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(hidden_size)
        self.sentiment_head = nn.Linear(hidden_size, num_sentiment_classes)
        self.category_head = nn.Linear(hidden_size, num_category_classes)
        self.detail_head = nn.Linear(hidden_size, num_detail_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)
        x = self.final_ln(x)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return {
            "sequence_output": x,
            "pooled_embedding": pooled,
            "sentiment_logits": self.sentiment_head(pooled),
            "category_logits": self.category_head(pooled),
            "detail_logits": self.detail_head(pooled),
        }


class DecoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_length: int,
        hidden_size: int,
        num_heads: int,
        num_layers: int,
        ff_hidden_size: int,
        dropout: float,
        pad_id: int,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_length, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [
                DecoderBlock(hidden_size, num_heads, ff_hidden_size, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor | None = None) -> dict:
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)
        x = self.final_ln(x)
        logits = self.lm_head(x)

        output = {"logits": logits}
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            output["loss"] = loss
        return output

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        eos_id: int,
    ) -> torch.Tensor:
        generated = input_ids.clone()
        generated_mask = attention_mask.clone()
        max_len = self.position_embedding.num_embeddings
        vocab_size = self.token_embedding.num_embeddings
        for _ in range(max_new_tokens):
            if generated.size(1) >= max_len:
                break

            outputs = self.forward(generated, generated_mask)
            next_token_logits = outputs["logits"][:, -1, :]

            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            next_token = next_token.clamp(0, vocab_size - 1)

            generated = torch.cat([generated, next_token], dim=1)

            next_mask = torch.ones_like(next_token)
            generated_mask = torch.cat([generated_mask, next_mask], dim=1)

            if torch.all(next_token.squeeze(-1) == eos_id):
                break

        return generated