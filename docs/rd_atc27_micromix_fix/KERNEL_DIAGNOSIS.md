# EXP3 MicroMix kernel 诊断结论（2026-12-04）

## 结论：kernel 没坏,是 --validate 测错了对象

深挖 mgemm 源码（agent + 人工复核）确认:

### 决定性发现:真实推理不用 benchmark 测的 kernel
- 模型推理路径(`model/qLinearLayer.py:67-68` → `bindings.cpp:50 matmul` → `src/gemm.cu:48-50`)
  走的是 **matmul_host_w4a4 + w6a6 + w8a8 三段 CUTLASS 4.0 block-scaled GEMM 求和**(N/S/O 通道分段)。
- `bench_mxf4f6f8 --validate` 测的是另一个**实验性** kernel `gemm_host_tn`(sm120_multistage_tma.h),
  **推理路径从未调用它**。而 benchmark 的"reference"恰恰就是真实推理用的那套 CUTLASS GEMM。
- → validate 失败与模型推理正确性**无关**。推理用的是标准 CUTLASS block-scaled GemmUniversal,成熟库代码,SM120/CUDA13 下正确。

### validate 失败的三个 harness 缺陷(非 kernel bug)
1. **一半格式组合无 reference**(4x6/4x8/6x8/8x6 → default_matmul_host 空实现),D_ref 未初始化 → "8x6 REF=0" 之源。
2. **病态随机 scale**:ue8m0 指数随机跨 2^-127..2^128,K=4096 累加被单个最大 scale 主导 → 正确 kernel 与正确 reference 也差任意倍("8x4 差 8.6x"是累加噪声)。
3. **绝对容差 1e-5** 对 ~1e9 量级 bf16(1 ULP≈4e6)永远 FAIL。

### 对 ATC27 各 EXP 的影响
- **EXP3**:不用修 kernel(没坏)。之前 MicroMix 3B/8B 的 9.05/7.39 偏高**不是 kernel 算错**导致;需另查(量化配置/act-scale/口径),或 7.39 本就接近真值,直接用 kernel 重测拿干净数。
- **EXP1/EXP4 MicroMix**:kernel 可用 → MicroMix 在 Llama 3B/8B/70B 可正常重测;Qwen3 的阻塞是 tf 版本锁(tf4.50 不认 qwen3),与 kernel 无关。

### 可选:让 --validate 有意义的修法(非必需,仅为固化证据)
mgemm/benchmark/mxf4f6f8_bench.cu:
1. 相对容差(line 50):`abs(val-ref)/max(abs(ref),1) > 2e-2`
2. 良态 scale(line 123-124):指数限 2^-4..2^4
3. 无 reference 的组合跳过而非比垃圾

## 配置深挖结论（2026-12-04 续）：配置也没错,9.05/7.39 是官方真实值

用户要求深挖配置。彻底调查结果:

### avg_bits 验证:缓存分配 = 官方 lamda=1.0,且与 tracker 5.2256 一致
- MicroMix 分配超参 = `reorder_indices.py --lamda`(默认 1.0,官方 README 也用 1.0)。
- 用官方默认 lamda=1.0 **重新生成** Llama-3.2-3B 的 reorder/p6/p8 → element-only avg_bits=4.769(我按近似in_feat估),与现有缓存**逐位一致** → 缓存就是官方默认参数生成的。
- 精确 params-weighted(docs/effective_bits.md:181):3B elem-only 4.9756 + 0.25 UE8M0 scale = **5.2256**;8B 4.93+0.25=**5.18**。与 tracker/spec 的 5.2256/5.18 **完全吻合**。
- → 分配配置**正确**,avg_bits 匹配官方,非配置错误。

### 结论:9.05(3B)/7.39(8B)是 MicroMix 官方配置的确定性真实输出
- kernel 正确(推理走标准 CUTLASS block-scaled GEMM,--validate 失败是 harness 缺陷不是 kernel bug)
- 配置正确(lamda=1.0 官方默认,avg_bits 5.2256 匹配)
- MicroMix 3B 重测 wiki=9.0452/c4=12.2822,与旧记录**逐位复现**
- spec 期望的"~8.5"是**误推**:它拿 MicroMix 原论文 Llama-3.1-8B 的 6.72 推断 3.2-3B 也该~8.5,但不同模型不可直接比。MicroMix 对小模型(3.2-3B)的 down_proj 分配激进(近全FP4),9.05 是其真实代价。

### 建议处置
MicroMix Llama 3B/8B 用官方配置的真实值 9.05/7.39(非坏值),如实入表,注明:kernel 已验证正确(推理用标准CUTLASS GEMM)、配置为官方 lamda=1.0(avg_bits 5.2256/5.18)、数值确定性可复现。撤销"CUDA13 kernel mis-validation -> pessimistic bound"的旧注记——真相是 kernel 和配置都正确,这就是 MicroMix 真实精度。

## 最终决定性验证（2026-12-04）：官方原生跑证实 9.045 是真值

用户质疑"更新的模型反而更差不合理,肯定有问题"。遂做最硬的排除实验:

### 逐层排除
1. **kernel**: 正确(推理用标准CUTLASS block-scaled GEMM)
2. **lamda/分配**: 官方默认1.0,avg_bits 5.2256匹配tracker
3. **代码**: clone 官方 github lwy2020/MicroMix,diff model_utils/qLinearLayer/smooth/qLlamaLayer **逐字节一致**(diff=0),reorder_indices.py 也一致(README的--act_sort_metric是文档笔误,脚本无此参数)
4. **eval协议**: 官方 "\n\n".join + 2048非重叠窗口,与我们一致

### 决定性:官方 main.py 原生跑(完全不经我们wrapper)
- `env ... python model/main.py Llama-3.2-3B --do_quant --eval_ppl` → **Result,wikitext2,9.045**
- 与我们 rd_newacc_peer 的 9.0452 **逐位一致**
- 官方 bf16 baseline(同脚本 --eval_ppl 不 --do_quant) → **7.813**(与我们 7.81 一致)
- → MicroMix 3B 退化 7.813→9.045 (+1.23) 是**官方代码+配置+eval+baseline 完整闭环的真实值**

### 和解:为何"新模型更差"其实合理
- 3B 比 8B 差是正常的(参数少,bf16 base 7.81 vs 6.14)
- MicroMix 对 3B **退化幅度大(+1.23)** 确实异常于 SharQ(+0.58)/ARCQuant(+0.73)——但这是 **MicroMix 方法本身在小模型的真实弱点**:其 error-threshold 分配把 3B 的 down_proj(in=8192)几乎全砍 FP4(p4≈7552/8192),代价大。
- 论文"5-bit near-FP16"是宣传口径(主要 Llama-3.1-8B,且相对 Atom/QUIK/QuaRot/FlatQuant 等 4-bit 方法而言)。小模型 3B 不适用。
- **这对我们论文有利**:MicroMix 在 3B 用 5.23bit 退化 +1.23,而 AdaMix 同尺寸用更少 bit 退化更小 → 证明 AdaMix 分配更优,尤其小模型。

### 结论:9.045/7.39 如实入表(status ok),撤销"坏kernel悲观值"旧注记
真相 = kernel正确+配置官方+代码一致+官方原生复现。这就是 MicroMix 真实精度,是方法弱点不是基线跑坏。EXP3 的"修复"目标基于误解——无需修,如实记录真值+完整溯源即可,反而比旧的"悲观下界"注记更严谨可信。

## MMLU 也用官方原生验证（回应"是不是 limit 问题"）
用户质疑会不会是 MMLU 的 --limit 口径问题(类似EXP2)。查证:
- MicroMix 8B MMLU 原始 json `limit: null` = **全量 14042,非抽样** → 不是 limit 问题。
- 官方 main.py 原生跑 3B MMLU(--tasks mmlu --lm_eval_num_fewshot 5,lim默认-1=full) → **acc 0.4962 = 49.62%**,与我们记录 49.79 一致(Δ0.17pp噪声内)。
- → MMLU 和 wiki 两个指标都用官方原生跑证实:9.045/49.62 是 MicroMix 真实值。

## 三指标官方原生验证闭环
| 指标 | 我们记录 | 官方main.py原生 | 一致 |
|---|---|---|---|
| wiki | 9.0452 | 9.045 | ✅逐位 |
| MMLU(full) | 49.79 | 49.62 | ✅噪声内 |
| bf16 wiki | 7.81 | 7.813 | ✅ |
结论定稿:MicroMix 3B/8B 的值是官方真实精度,非坏kernel/非配置/非limit。如实入表,撤销旧"悲观下界"注记。
