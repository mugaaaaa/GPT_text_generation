import torch
import config as cfg
from model import TextGen
from dataset import TextDataset, estimate_loss
from tokenizer import CharTokenizer, BPETokenizerWrapper
import os

torch.manual_seed(cfg.seed)

def main():
    data_path = cfg.data_path
    if not os.path.exists(data_path):
        print(f"错误: 数据文件 '{data_path}' 未找到。")
        return

    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"初始化 {cfg.tokenizer_type} 分词器...")
    if cfg.tokenizer_type == 'bpe':
        try:
            tokenizer = BPETokenizerWrapper()
        except ImportError as e:
            print(f"错误: 初始化 BPE 分词器时出错: {e}")
            return
    else:
        tokenizer = CharTokenizer(text)

    print(f"分词器: {tokenizer.__class__.__name__}, 词表大小: {tokenizer.vocab_size}")

    cfg.vocab_size = tokenizer.vocab_size

    dataset = TextDataset(text, tokenizer, cfg.block_size, cfg.batch_size, cfg.device)

    model = TextGen()
    model = model.to(cfg.device)
    print(f"模型参数: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    print(f"使用设备: {cfg.device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    print("开始训练循环: ")
    for iter in range(cfg.max_iters):
  
        if iter % cfg.eval_interval == 0 or iter == cfg.max_iters - 1:
            losses = estimate_loss(model, dataset, cfg.eval_iters)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        xb, yb = dataset.get_batch('train')

        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(f"模型保存至 {cfg.model_path}")
    torch.save(model.state_dict(), cfg.model_path)

if __name__ == "__main__":
    main()
