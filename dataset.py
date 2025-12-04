import torch
from tokenizer import CharTokenizer

class TextDataset:
    def __init__(self, text, tokenizer, block_size, batch_size, device, train_split=0.9):
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.tokenizer = tokenizer
        
        # 使用传入的分词器进行编码
        print(f"当前使用分词器: {tokenizer.__class__.__name__}...")
        encoded_ids = self.tokenizer.encode(text)
        self.data = torch.tensor(encoded_ids, dtype=torch.long)
        print(f"总 token 数: {len(self.data)}. 词表大小: {tokenizer.vocab_size}")
        
        # 划分训练集和验证集
        n = int(train_split * len(self.data))
        self.train_data = self.data[:n]
        self.val_data = self.data[n:]

    def get_batch(self, split):
        data = self.train_data if split == 'train' else self.val_data
        ix = torch.randint(len(data) - self.block_size, (self.batch_size,))
        x = torch.stack([data[i:i+self.block_size] for i in ix])
        y = torch.stack([data[i+1:i+self.block_size+1] for i in ix])
        return x.to(self.device), y.to(self.device)

class CharDataset(TextDataset):
    """ 
    自动创建一个 CharTokenizer 并调用父类初始化
    """
    def __init__(self, text, block_size, batch_size, device, train_split=0.9):
        tokenizer = CharTokenizer(text)
        super().__init__(text, tokenizer, block_size, batch_size, device, train_split)
        # 为了兼容旧代码，暴露 stoi, itos 等
        self.stoi = tokenizer.stoi
        self.itos = tokenizer.itos
        self.chars = tokenizer.chars
        self.vocab_size = tokenizer.vocab_size
    
    def encode(self, s):
        return self.tokenizer.encode(s)
        
    def decode(self, l):
        return self.tokenizer.decode(l)

@torch.no_grad()
def estimate_loss(model, dataset, eval_iters):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = dataset.get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
