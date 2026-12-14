# 训练与优化实验记录

本文件是索引和流水日志；较长的专题分析放在 [`notes/`](notes/) 目录下。

## 环境

- 系统：Windows 11
- GPU：RTX 5070 Ti 16GB
- 模型：minimind-3，64M dense（hidden 768，8 层）
- 日志：swanlab（通过 `--use_wandb` 开启）
- `torch.compile`：Windows 下依赖 triton-windows

## 时间线

### 2026-12-09　mini 预训练 + mini SFT

- 数据：`pretrain_t2t_mini.jsonl` → `sft_t2t_mini.jsonl`
- 预训练最终 loss 约 1.8。
- 产出权重重命名为 `*_mini`（如 `full_sft_mini`），以便和后续全量训练区分。

### 2026-12-10 ~ 12-11　全量预训练

- 数据：`pretrain_t2t.jsonl`，5 个 epoch，`--use_compile 1`。
- 速度实验：
  - 在等效 batch（batch_size × accumulation_steps）不变的前提下扫 batch_size，速度基本没有变化，约 10 h/epoch。
  - 开启 `torch.compile` 后降到约 6 h/epoch。
- 结论：这个规模下单步吞吐主要受 kernel 开销限制，调 batch 不如开 compile。

### 全量 SFT

```bash
python train_full_sft.py --data_path ../dataset/sft_t2t.jsonl --use_compile 1 --use_wandb
```

- 2 个 epoch，lr 1e-5，max_seq_len 768。
- 与 `full_sft_mini` 的主观对比：
  - 重复明显减少，指令遵循和回答结构更好。
  - 仍有事实幻觉（例如光合作用相关问题）。
  - 模型基本跳过思考：`<think>` 打开后立刻闭合。

### DPO

```bash
python train_dpo.py --use_wandb
```

- 数据 `dpo.jsonl`，lr 4e-8，beta 0.15。
- 约 10 min/epoch，dpo_loss 起始约 0.69（即 ln 2，符合初始时 policy 与 ref 相同的预期）。

### GRPO（RLAIF）

```bash
python train_grpo.py --from_weight dpo --loss_type grpo --use_wandb --debug_mode
```

- 奖励：格式 / 长度规则 + `internlm2-1_8b-reward` 奖励模型；共 9751 步。
- 环境修复：`sentencepiece`、`tiktoken`、`pip install -U protobuf`、`transformers==4.57.6`
  （v5 会破坏 InternLM2 tokenizer）、`datasets==3.6.0`。不要 `pip install -r requirements.txt`
  （旧版 `ujson` 在 Windows 上需要 MSVC）。
- 遇到两次显存问题，详见 [GRPO 显存优化笔记](notes/2026-12-14-grpo-memory.md)。

## 优化记录

| # | 日期 | 现象 | 诊断 | 改动 | 前 → 后 | 详情 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-12-14 | GRPO ~36 s/step，~10.6 GB 溢出到共享 GPU 内存，ref 前向 OOM | padding batch 退回手写 fp32 `[B,H,L,L]` attention，O(L²) 激活 | SDPA + bool causal/padding mask，[`ee8d0ef`](https://github.com/Summer-Summer/minimind/commit/ee8d0ef317c8cb4e3a5b55dac19f1f69a93998a5) | 校验峰值 4.11 → 2.63 GB；共享内存 ~10.6 → ~1.7 GB；GPU 利用率 ~93% | [笔记](notes/2026-12-14-grpo-memory.md#问题-1padding-batch-退回手写-fp32-attention显存溢出到共享内存) |
| 2 | 2026-12-14 | 第 ~188 步 policy 带梯度前向 OOM | MLP 激活 + logits + 常驻 1.8B 奖励模型 | 可选 `--gradient_checkpointing 1`，[`426673f`](https://github.com/Summer-Summer/minimind/commit/426673ff441c047b361c777f2102e34784aed92e) | 最坏训练步峰值 13.4 → 6.3 GB | [笔记](notes/2026-12-14-grpo-memory.md#问题-2带梯度的-policy-前向-oom) |

每条优化的写法：现象 → 诊断 → 改动（附提交链接）→ 前后数字 → 结论。

## 待办 / 下一步

- [ ] 决定是否把 NVIDIA「CUDA - Sysmem Fallback Policy」设为 Prefer No Sysmem Fallback，让显存不足直接报错。
- [ ] RL 效果诊断：
  - 看 pass@1 与 pass@k 的差距，判断 RL 是在「提高采样到正确答案的概率」还是在「扩展能力上限」。
  - 监控组内奖励方差：方差接近 0 的 prompt 不产生优势信号，占比过高说明数据太难或太简单。
  - `agent_rl_math.jsonl` 的答案可验证，适合做上述诊断。
- [ ] Agent RL：`train_agent.py --from_weight grpo`。
- [ ] 数学 RLVR。
