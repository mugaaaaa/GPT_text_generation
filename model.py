import torch
import torch.nn as nn
from torch.nn import functional as F
import math

import config as cfg

class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))

class Head(nn.Module):
    """
    和参考的 minGPT 的实现不同, 这里把 Head 和 MHA 分开, 更简单, 避免了复杂的分块矩阵处理.
    """
    def __init__(self, head_size):
        super().__init__()
        self.k = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.q = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.v = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.register_buffer(
            'tril', 
            torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        )   # 因果掩码
        self.attn_dropout = nn.Dropout(cfg.attn_pdrop)

    def forward(self, x):
        B, T, C = x.shape
        k = self.k(x)
        q = self.q(x)
        v = self.v(x)

        att = q @ k.transpose(-2, -1) * C**-0.5 # (Q V^T) / sqrt(d_k)
        att = att.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # 因果掩码
        att = F.softmax(att, dim=-1)    # (Q V^T) / sqrt(d_k) -> softmax((Q V^T) / sqrt(d_k))
        att = self.attn_dropout(att)

        out = att @ v   # softmax((Q V^T) / sqrt(d_k)) -> softmax((Q V^T) / sqrt(d_k)) V
        return out

class MHA(nn.Module):
    """
    多头注意力机制.
    """
    def __init__(self):
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.heads = nn.ModuleList([Head(head_size) for _ in range(cfg.n_head)])
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.resid_dropout = nn.Dropout(cfg.resid_pdrop)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.resid_dropout(out)
        return out

class FFN(nn.Module):
    """
    对应 minGPT 的 Block 类中的 self.mlp, 个人感觉叫前馈层 ffn 会好一些.
    """
    def __init__(self):
        super().__init__()
        # minGPT 中的 mlp 是用 ModuleDict 定义的, 但是他定义的顺序是: 
        # c_fc(n_embd -> 4*n_embd) -> c_proj(4*n_embd -> n_embd) -> act(gelu) -> dropout
        # 而实际调用的顺序是 self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x)))) 可能会让人疑惑.
        # 这里就用 Sequential 用调用的顺序定义.
        self.ffn = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            # nn.ReLU(),
            GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.resid_pdrop),
        )

    def forward(self, x):
        return self.ffn(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        # 按照调用顺序定义, 清晰一点
        self.mha = MHA()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.ffn = FFN()
        self.ln_2 = nn.LayerNorm(cfg.n_embd)

    def forward(self, x):
        x = x + self.mha(self.ln_1(x))  # x = x + f(x) -> 残差连接
        x = x + self.ffn(self.ln_2(x))
        return x

class TextGen(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd) # word token embedding
        # 与 Attention is all you need 原文不一样, 没有采用余弦编码, 使用的是可学习的位置编码.
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) # word position embedding
        self.blocks = nn.Sequential(
            *[Block() for _ in range(cfg.n_layer)]
        )
        self.drop = nn.Dropout(cfg.embd_pdrop)
        self.ln_f = nn.LayerNorm(cfg.n_embd)    # layer normalization final
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)    # language model head

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb   # 像注意力的原文一样直接相加就有效果
        x = self.drop(x)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None: # 推理模式时不需要计算损失
            loss = None
        else:
            B, T, C = logits.shape  # B: 批次大小, T: 序列长度, C: 词汇表大小
            logits = logits.view(B*T, C)    # 对于批次中的每个序列, 在每个时间步上都有一个 C 维的预测向量. 
            targets = targets.view(B*T)     # 下一个 token 的索引, 与 logits 的 B T 维度对应
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        """
        生成文本.
        idx: 代表了当前已经生成的文本序列的 token 索引的张量. 
            每次迭代会不断将新 token 加入到末尾.
        """
        for _ in range(max_new_tokens):
            # 确保上下文窗口不超过 block_size. idx_cond : index for conditioning
            idx_cond = idx if idx.size(1) <= cfg.block_size else idx[:, -cfg.block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :] / cfg.temperature     # logits[:, -1, :] : B 维度上选择所有批次, T 维度上选择最后一个时间步, C 维度上选择所有词汇
            if cfg.top_k is not None: 
                v, _ = torch.topk(logits, cfg.top_k)    # 这里的 top_k 是预处理, 过滤掉 logits 值太低的选项
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)   # 和概率统计关系最紧密的地方, 直接生成预测的下一个词的概率
            if cfg.do_sample:
                idx_next = torch.multinomial(probs, num_samples=1)  # 从多项式分布中采样, 得到下一个 token 的索引
            else: 
                _, idx_next = torch.topk(probs, k=1, dim=-1)    # 这里的 top_k 是决策, 选择概率最高的 token 作为下一个 token
            idx = torch.cat((idx, idx_next), dim=1)     # 将新生成的 token 加入末尾
        return idx
