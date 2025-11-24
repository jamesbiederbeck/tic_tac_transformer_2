import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class SelfAttention(nn.Module):
    """Non-causal self-attention for processing the entire board at once."""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        assert hasattr(torch.nn.functional, "scaled_dot_product_attention")

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # Non-causal attention: all positions can attend to all other positions
        y = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = SelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 9        # 9 squares on a 3x3 board
    vocab_size: int = 3        # 3 tokens: empty (0), X (1), O (2)
    n_layer: int = 1
    n_head: int = 1
    n_embd: int = 12           # Must be divisible by n_head
    dropout: float = 0.0
    bias: bool = False


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # Token embeddings: one-hot vectors projected to n_embd
        # Token 0 (Empty) -> [1, 0, 0], Token 1 (X) -> [0, 1, 0], Token 2 (O) -> [0, 0, 1]
        # We project these 3-dimensional one-hot vectors to n_embd dimensions
        self.token_proj = nn.Linear(config.vocab_size, config.n_embd, bias=False)

        # 2D positional encoding: separate embeddings for row and column
        # Each position on the 3x3 board has a row (0-2) and column (0-2)
        self.row_emb = nn.Embedding(3, config.n_embd // 2)
        self.col_emb = nn.Embedding(3, config.n_embd // 2)

        self.transformer = nn.ModuleDict(
            dict(
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )

        # Output head: predicts logits for each of the 3 token classes at each position
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

        # report number of parameters
        print(f"number of parameters: {self.get_num_params()}")

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the 2D positional embeddings
        (row_emb and col_emb) are subtracted.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.row_emb.weight.numel()
            n_params -= self.col_emb.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _get_token_embeddings(self, idx):
        """Convert token indices to one-hot embeddings and project to n_embd."""
        device = idx.device
        # Create one-hot encoding: (batch, 9) -> (batch, 9, 3)
        one_hot = F.one_hot(idx, num_classes=self.config.vocab_size).float()
        # Project to embedding dimension: (batch, 9, 3) -> (batch, 9, n_embd)
        return self.token_proj(one_hot)

    def _get_2d_positional_encoding(self, device):
        """Create 2D positional encoding for a 3x3 board."""
        # For a 3x3 board, positions 0-8 map to:
        # Position: 0 1 2 3 4 5 6 7 8
        # Row:      0 0 0 1 1 1 2 2 2
        # Col:      0 1 2 0 1 2 0 1 2
        positions = torch.arange(9, device=device)
        rows = positions // 3  # Integer division for row index
        cols = positions % 3   # Modulo for column index

        # Get row and column embeddings
        row_emb = self.row_emb(rows)  # (9, n_embd // 2)
        col_emb = self.col_emb(cols)  # (9, n_embd // 2)

        # Concatenate to form full positional embedding
        pos_emb = torch.cat([row_emb, col_emb], dim=-1)  # (9, n_embd)
        return pos_emb

    def forward(self, idx, targets=None):
        """
        Forward pass for board state prediction.

        Args:
            idx: (batch, 9) tensor of token indices representing current board state
            targets: (batch, 9) tensor of token indices representing target board state

        Returns:
            logits: (batch, 9, 3) tensor of logits for each position's token prediction
            loss: cross-entropy loss if targets provided, else None
        """
        device = idx.device
        b, t = idx.size()
        assert (
            t == self.config.block_size
        ), f"Input must have exactly {self.config.block_size} positions, got {t}"

        # Get token embeddings (one-hot projected to n_embd)
        tok_emb = self._get_token_embeddings(idx)  # (b, 9, n_embd)

        # Get 2D positional encoding
        pos_emb = self._get_2d_positional_encoding(device)  # (9, n_embd)

        # Combine token and positional embeddings
        x = self.transformer.drop(tok_emb + pos_emb)

        # Pass through transformer blocks
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        # Project to output logits: (b, 9, n_embd) -> (b, 9, 3)
        logits = self.lm_head(x)

        if targets is not None:
            # Calculate cross-entropy loss for board state prediction
            # logits: (b, 9, 3) -> (b*9, 3)
            # targets: (b, 9) -> (b*9,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            loss = None

        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
        )
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
        )
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, **extra_args
        )
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    @torch.no_grad()
    def predict_next_board(self, idx, temperature=1.0):
        """
        Given a current board state, predict the next board state.

        Args:
            idx: (batch, 9) tensor of token indices representing current board state
            temperature: Temperature for sampling (default: 1.0)

        Returns:
            next_board: (batch, 9) tensor of predicted token indices for next board state
        """
        # Forward pass to get logits for all positions
        logits, _ = self(idx)  # (batch, 9, 3)

        # Apply temperature scaling
        logits = logits / temperature

        # Sample from the distribution at each position
        # Reshape for multinomial: (batch * 9, 3)
        b = logits.size(0)
        probs = F.softmax(logits.view(-1, logits.size(-1)), dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1)

        # Reshape back to (batch, 9)
        next_board = next_tokens.view(b, 9)

        return next_board

    @torch.no_grad()
    def predict_move(self, idx, player_token, temperature=1.0):
        """
        Given a current board state and the player to move, predict the best move.
        This is a convenience method that finds the position where an empty square
        should become the player's token.

        Args:
            idx: (batch, 9) tensor of token indices representing current board state
            player_token: Token value for the player making the move (1 for X, 2 for O)
            temperature: Temperature for sampling (default: 1.0)

        Returns:
            move_positions: (batch,) tensor of position indices (0-8) for the predicted move
        """
        # Get logits for all positions
        logits, _ = self(idx)  # (batch, 9, 3)

        # We want to find positions that should change from EMPTY to player_token
        # Get the logits for the player_token class at each position
        player_logits = logits[:, :, player_token]  # (batch, 9)

        # Mask out positions that are already occupied (not EMPTY)
        empty_mask = (idx == 0)  # (batch, 9) - True where empty
        masked_logits = player_logits.clone()
        masked_logits[~empty_mask] = -1e9  # Use large negative instead of -inf for numerical stability

        # Apply temperature and sample
        masked_logits = masked_logits / temperature
        probs = F.softmax(masked_logits, dim=-1)
        move_positions = torch.multinomial(probs, num_samples=1).squeeze(-1)

        return move_positions
