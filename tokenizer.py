import torch
import os
import sys

try:
    from bpe import BPETokenizer as MinGPTBPETokenizer
except ImportError:
    MinGPTBPETokenizer = None

class Tokenizer:
    """ 分词器基类 """
    def encode(self, text):
        raise NotImplementedError
    
    def decode(self, indices):
        raise NotImplementedError

class CharTokenizer(Tokenizer):
    """ 字符级分词器 """
    def __init__(self, text=None, chars=None):
        """
        Args:
            text: 用于构建词表的文本
            chars: 预定义的字符列表 (如果提供了 text，则忽略此参数)
        """
        if text is None and chars is None:
            # 允许空初始化，稍后通过 train 方法构建
            self.chars = []
            self.stoi = {}
            self.itos = {}
            self.vocab_size = 0
        else:
            if text is not None:
                self.train(text)
            elif chars is not None:
                self.chars = sorted(list(chars))
                self._build_vocab()

    def train(self, text):
        """ 根据文本构建词表 """
        self.chars = sorted(list(set(text)))
        self._build_vocab()

    def _build_vocab(self):
        self.vocab_size = len(self.chars)
        self.stoi = { ch:i for i,ch in enumerate(self.chars) }
        self.itos = { i:ch for i,ch in enumerate(self.chars) }

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, l):
        if isinstance(l, torch.Tensor):
            l = l.tolist()
        return ''.join([self.itos[i] for i in l])

class BPETokenizerWrapper(Tokenizer):
    """ minGPT BPE 分词器包装器 """
    def __init__(self):
        if MinGPTBPETokenizer is None:
            raise ImportError("无法导入 minGPT. 请确保 'referrences/minGPT' 目录存在且包含 mingpt 包。")
        self.model = MinGPTBPETokenizer()
        # GPT-2 词表大小
        self.vocab_size = 50257

    def encode(self, text):
        token_tensor = self.model(text)
        return token_tensor[0].tolist()

    def decode(self, idx):
        if isinstance(idx, list):
            idx = torch.tensor(idx, dtype=torch.long)
        if idx.dim() == 0:
             idx = idx.unsqueeze(0)
        return self.model.decode(idx)
