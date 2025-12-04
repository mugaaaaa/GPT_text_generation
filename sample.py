import torch
import config as cfg
from model import TextGen
from tokenizer import CharTokenizer, BPETokenizerWrapper
import os

def main():
    if cfg.tokenizer_type == 'bpe':
        try:
            tokenizer = BPETokenizerWrapper()
        except ImportError:
            print("错误: 找不到 BPE 分词器")
            return
    else:
        # 字符级分词器需要从训练数据中构建词表
        with open(cfg.data_path, 'r', encoding='utf-8') as f:
            text = f.read()
        tokenizer = CharTokenizer(text)

    print(f"分词器: {cfg.tokenizer_type} ")

    # 更新设置
    cfg.vocab_size = tokenizer.vocab_size
    print(f"词表大小: {cfg.vocab_size}")

    # 载入模型
    print(f"载入模型: {cfg.model_path}")
    if not os.path.exists(cfg.model_path):
        print("错误: 模型文件未找到")
        return

    model = TextGen()
    model.load_state_dict(torch.load(cfg.model_path, map_location=cfg.device))
    model.to(cfg.device)
    model.eval() # 切换到评估模式
    
    start_str = input("\n输入提示: ")
    # 编码
    start_ids = tokenizer.encode(start_str)
    context = torch.tensor([start_ids], dtype=torch.long, device=cfg.device)
    
    # 生成文本. config.py 中的 top_k, do_sample 设置会在 model.generate 中使用
    generated_ids = model.generate(context, max_new_tokens=cfg.max_new_tokens)
    
    # 解码
    generated_text = tokenizer.decode(generated_ids[0].tolist())
    
    print("\n生成结果:")
    print(generated_text)
    print("-" * 50)

if __name__ == "__main__":
    main()
