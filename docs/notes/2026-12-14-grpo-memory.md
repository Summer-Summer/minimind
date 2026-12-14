# GRPO 显存优化笔记（2026-12-14）

> 环境：Windows 11，RTX 5070 Ti 16GB，模型 minimind-3 64M dense（hidden 768，8 层），
> 奖励模型 internlm2-1_8b-reward 常驻显存。
>
> 训练命令：
>
> ```bash
> python train_grpo.py --from_weight dpo --loss_type grpo --use_wandb --debug_mode
> ```
>
> 默认 batch_size=2、num_generations=6，即每步 12 条序列；prompt + 生成最长约 1500 token。全程 9751 步。

## 问题 1：padding batch 退回手写 fp32 attention，显存溢出到共享内存

**现象**

- 每步约 36 s，任务管理器显示约 10.6 GB 溢出到 Windows「共享 GPU 内存」，GPU 利用率低。
- 最终在 reference 模型前向时 OOM。

**诊断**

- `model_minimind.py` 的 attention 只有在「无 padding mask、无 KV cache」时才走
  `F.scaled_dot_product_attention`；GRPO 的生成和打分 batch 都是左 padding，因此全部退回手写路径。
- 手写路径会物化 fp32 的 `[B, H, L, L]` 分数矩阵，并为反向保存，显存是 O(L²)。
  按 B=12、L≈1500 估算约 20 GB，远超 16 GB，于是驱动把多出来的部分放进系统内存，速度骤降。

**改动**

- 有 padding 或使用 KV cache 时，构造 bool 类型的 causal + padding mask，仍然走 SDPA，
  这样可以用上 memory-efficient kernel，不再物化 L×L 矩阵。
- 完全被 mask 的左 padding query 行改为只 attend 自己，避免 softmax 全 -inf 产生 NaN。
- 提交：[`ee8d0ef`](https://github.com/Summer-Summer/minimind/commit/ee8d0ef317c8cb4e3a5b55dac19f1f69a93998a5)（分支 `sdpa-padding-mask`）
- 校验脚本：`scripts/check_sdpa_mask.py`，对比新旧路径的输出、梯度、生成结果和显存。

**前后对比**

| 指标 | 改前 | 改后 |
| --- | --- | --- |
| 校验脚本峰值显存（dpo 权重，bs=4，L=1024） | 4.11 GB | 2.63 GB |
| 与旧路径的 logits 最大差 | — | 3.5e-5（无 NaN） |
| 与旧路径的梯度最大差 | — | 7e-6 |
| greedy 生成 | — | 与旧路径完全一致 |
| GRPO 训练时共享 GPU 内存占用 | ~10.6 GB | ~1.7 GB |
| GPU 利用率 | 低 | ~93% |

**结论**

- 任何「带 mask 就退回手写 attention」的实现，在 RL 这种必然有 padding 的场景下都会踩坑；
  SDPA 支持 bool mask，没必要退回。
- Windows 下显存不足不会立刻 OOM，而是悄悄溢出到共享内存，表现为「变慢很多」。
  看到每步时间异常时，先看任务管理器里的共享 GPU 内存。

## 问题 2：带梯度的 policy 前向 OOM

**现象**

- 修完问题 1 后训练正常跑起来，但在第 ~188 步再次 OOM，位置在 policy 带梯度的前向。

**诊断**

- 显存大头变成：每层 MLP 激活（为反向保存）、整段序列的 logits，再加上常驻的 1.8B 奖励模型。
- 序列长度随生成长度波动，遇到 12 条都接近最长（L≈1504）的 batch 时达到峰值。

**改动**

- `MiniMindModel` 新增 `gradient_checkpointing` 开关：对每个 decoder layer 使用
  `torch.utils.checkpoint`（`use_reentrant=False`），只在训练、需要梯度、不用 KV cache 时生效，默认关闭。
- `train_grpo.py` 新增参数 `--gradient_checkpointing 0/1`。
- 提交：[`7b07619`](https://github.com/Summer-Summer/minimind/commit/7b0761983e7cc98a4cefb41c8288f0bb521bf6ea)（加入检查点和 micro-batch）、[`426673f`](https://github.com/Summer-Summer/minimind/commit/426673ff441c047b361c777f2102e34784aed92e)（去掉 micro-batch，只保留检查点），分支 `grpo-grad-ckpt-microbatch`。

**前后对比**（最坏情况：12 条序列，L=1504 = prompt 480 + gen 1024，奖励模型常驻）

| 配置 | 训练步峰值显存 |
| --- | --- |
| 基线 | 13.4 GB |
| 梯度检查点 | 6.3 GB |
| 梯度检查点 + policy micro-batch 4（试验过，未采用） | 5.1 GB |

开启检查点后 fp32 梯度与基线的相对误差约 7e-6。

**结论**

- 64M 小模型的瓶颈不在参数，而在「长序列 × 多条生成」的激活；梯度检查点用约一次额外前向的算力，
  把峰值减半以上，16 GB 卡上已经足够。
- micro-batch 还能再省约 1.2 GB，但增加了 loss 加权和 DDP 同步的复杂度，最终只保留梯度检查点。

## 其他记录

- **NVIDIA「CUDA 系统内存回退策略」（CUDA - Sysmem Fallback Policy）**：在 NVIDIA 控制面板里可以设为
  「Prefer No Sysmem Fallback」，显存不够时直接 OOM 报错，而不是悄悄变慢。便于尽早发现问题 1 这类情况。（待决定是否开启）
- **环境依赖**（GRPO 需要加载 InternLM2 奖励模型）：
  - 需要 `sentencepiece`、`tiktoken`，`protobuf` 需 `pip install -U`。
  - `transformers==4.57.6`（v5 会破坏 InternLM2 的 tokenizer），`datasets==3.6.0`。
  - 不要直接 `pip install -r requirements.txt`：其中旧版 `ujson` 在 Windows 上需要 MSVC 编译。
