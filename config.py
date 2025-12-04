import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
seed = 42

max_iters = 10000
eval_interval = 100
learning_rate = 1.5e-3

eval_iters = 200

tokenizer_type = 'bpe' # 'char' 或 'bpe'

batch_size = 32
block_size = 64

n_embd = 512
n_head = 8
n_layer = 6
embd_pdrop = 0.3
resid_pdrop = 0.3
attn_pdrop = 0.3

top_k = 20
do_sample = True
temperature = 0.8
max_new_tokens = 200

data_path = "datasets/dailydialog_train.txt"
model_path = "models/bpe-10000.pt"
