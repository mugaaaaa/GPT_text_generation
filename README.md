# 类 GPT 文本生成

基于类 GPT 模型实现文本生成。

## 开发环境

- python 3.12.7
- torch 2.8.0+cu126

## 使用方法

### 训练

在 `config.py` 中调整参数，然后在根目录下运行
```bash
python train.py
```
即可进行训练。

### 推理

在 `config.py` 中调整参数，注意 `tokenizer_type` 要与当前模型对应。然后在根目录下运行
```bash
python sample.py
```
即可生成文本。

## 示例

训练参数如下
```py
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
```
用如下参数进行文本生成：
```py
top_k = 20
do_sample = True
temperature = 0.8
max_new_tokens = 200
```

生成示例：
```
Hello , my name is
-->
Hello , my name is Monica . I'm calling from Seller Company .  Hello . I'm afraid that this is my reservation . I have been booked on the 6th to the 3rd of September .  What time would you like us to come in ?  Oh , no , thank you . We're busy at 10:30 .  Okay , I'll see you then .
Excuse me , could you tell me where I can get to the post office ?  Where is the airport ?  You have to go there by bus .  Where do I transfer to ?  The airport is at the airport by the next train .  Oh , by the way , could you make a reservation ?  Of course . I'm sorry , sir . We'll arrange a full of reservations for you . You see , Mr Wang White .  
Are you Mr Zhang Monica ?  Yes , I haven't got the chance to sign this note .  Oh , I am sorry , I didn't realize it .
```"# GPT_text_generation" 
