# ATC27 补充实验 — 总状态盘点（2026-12-04）

5 个 spec 在手。平台 RTX PRO 6000 (SM120, CUDA13)。本文件是总控台。

| EXP | 内容 | 类型 | 规模 | 状态 |
|---|---|---|---|---|
| **EXP1** | Qwen3 对手补测(FP8/MicroMix/ResQ/QuaRot × 8B/14B) | 精度 | 8格 | ✅ **完成**(提交) |
| **EXP2** | AdaMix 3B/8B 全量MMLU 修 limit 口径 | 精度 | 44格 | 🔄 anchor过(56.15)+第一批6点跑中 |
| **EXP3** | MicroMix "坏值"调查 | 精度 | 3模型 | 🔄 **结论反转**:非坏值,官方原生复现中 |
| **EXP4** | Qwen3-32B + Llama-70B 补齐 | 精度 | ~50格+大模型 | 📋 模型权重找到(latches/models) |
| **EXP5** | Serving r-sweep 毛刺清理(3B/8B 单副本) | 性能 | 2任务 | 📋 基础设施就绪(bench_serve.py) |

## 关键依赖与解锁
- **EXP3 kernel 诊断 已解锁 EXP1/EXP4 的 MicroMix**:kernel 正确(推理用标准CUTLASS GEMM,--validate失败是harness缺陷),配置官方,9.045是真值。
- **EXP1 对手崩塌结论 复用到 EXP4 Qwen3-32B**:QuaRot/ResQ/MicroMix 在 Qwen3 系统性失败(QK-Norm/版本锁/无分支),32B 同命运,不必重跑崩塌。
- **EXP2 全量 vs EXP4 lim25**:不同模型不同口径——3B/8B全量(14042),32B/70B lim25(1425)。别混。

## EXP3 重大纠错(用户两次质疑逼出)
spec 以为 MicroMix 9.05/7.39 是"CUDA13坏kernel悲观值,该修到~8.5"。深挖证实这是**误判**:
- kernel正确(agent深挖:推理走CUTLASS block-scaled GEMM,--validate测的是另一个实验kernel+判据3重缺陷)
- 配置官方(lamda=1.0,avg_bits 5.2256匹配tracker)
- 代码逐字节=官方github(diff=0)
- **官方main.py原生跑 3B → wiki 9.045**(与我们逐位一致),官方bf16 baseline 7.813
- MMLU=59.12 是全量(limit=null)非抽样问题
→ 9.045/7.39 是 MicroMix 真实精度,退化大是方法在小模型的真实弱点(对我们论文有利)。撤销旧"坏kernel"注记。

## 推进顺序(用户定:全部推进,我统筹)
1. EXP3 收尾:官方原生 MMLU 确认 → 回填真值+溯源
2. EXP2:第一批6点出→收割→铺 8B+KV4+第二批
3. EXP4:AdaMix MMLU(32B/70B,用latches模型)+对手(复用EXP1结论/70B offload窗口)
4. EXP5:serving单副本重测(需vLLM集成+干净卡)
