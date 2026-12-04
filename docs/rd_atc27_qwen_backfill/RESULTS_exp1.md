# ATC27 补充实验 1 结果 — Qwen3 对手精度补齐

> 2026-12-04 ｜ 平台 RTX PRO 6000 (SM120) ｜ spec `~/.gemini/.../ATC27_SUPPLEMENTAL_EXPERIMENTS.md`
> 范围(用户定):Qwen3-8B + Qwen3-14B,4 对手方法。崩塌/不支持 as-is 如实记录,不魔改。
> 原始 json:`docs/rd_atc27_qwen_backfill/{method}_qwen3-{8b,14b}.json`

## 结果回填表(= 源 spec §4)

| Method | KV | avg_bits | Qwen3-8B Wiki | 8B C4 | 8B MMLU(lim25) | Qwen3-14B Wiki | 14B C4 | 14B MMLU(lim25) |
|---|---|---|---|---|---|---|---|---|
| BF16 *(anchor)* | 16 | 16 | 9.725 | 13.30 | 77.68 | 8.646 | 12.01 | 80.63 |
| NVFP4 *(anchor)* | 16 | ~4.5 | 10.07 | 13.78 | 74.88 | 8.898 | 12.40 | 77.82 |
| **FP8 W8A8** | 16 | 8.01 | **9.799** | **13.344** | **77.54** | **8.660** | **12.041** | **79.79** |
| **MicroMix** | 16 | — | unsupported | — | — | unsupported | — | — |
| **ResQ** | 4 | 4.51 | unsupported | — | — | unsupported | — | — |
| **QuaRot** | 4 | 4.005 | **collapsed(43888)** | — | — | **collapsed(crash)** | — | — |
| AdaMix r=0.1 *(KV16)* | 16 | 4.875 | 9.90 | 13.62 | 76.14 | 8.85 | 12.31 | 80.07 |
| AdaMix r=0.1 *(KV4)* | 4 | 4.875 | 9.96 | 13.74 | 73.82 | 8.90 | 12.36 | 79.79 |

## 逐方法结论

### FP8 W8A8 — ✅ ok(唯一跑通的对手)
- 近无损,全指标 >bf16 极小差:8B wiki +0.074/c4 +0.044/mmlu −0.14;14B wiki +0.014/c4 +0.031/mmlu −0.84(均噪声内)。
- 成功原因:FP8 是**架构无关**的逐 Linear 量化(llm-compressor FP8_DYNAMIC),不碰 Qwen3 的 QK-Norm(RMSNorm 非 Linear),无旋转假设。
- harness:ckpt via llm-compressor 0.14 oneshot;PPL via rd_qwenmid_vllm_ppl.py;MMLU via lm-eval vllm backend lim25(与 Qwen3 NVFP4 锚点同口径)。

### QuaRot — ❌ collapsed(两种崩法)
- **8B**:as-shipped 跑完 36 层旋转+GPTQ,但 LlamaForCausalLM 强载 Qwen3("using a model of type qwen3 to instantiate a model of type llama ... can yield errors"),Hadamard 旋转融合**忽略 QK-Norm** → wiki **43888**(bf16 的 ~4800×)。
- **14B**:旋转阶段直接 assert 崩 —— down_proj in_features=17408(=68×256,非 2 的幂),QuaRot `get_hadK` 无 had68 分解,`assert is_pow2(n)` 失败。

### MicroMix — ❌ unsupported(版本死锁)
- MicroMix repo 实际有 Qwen 层包装,但只到 **Qwen2**(qQwenLayer→Qwen2DecoderLayer),且 pin **transformers==4.50.0**(其 mixedgemm kernel 依赖)。
- tf 4.50.0 **不认 qwen3 架构**(需 ≥4.51):`ValueError: ... model type qwen3 but Transformers does not recognize this architecture`。升级 tf 破坏其 Qwen2 层+kernel → 不魔改原则下无解。

### ResQ — ❌ unsupported(无 qwen3 分支)
- ptq.py 模型 dispatch 只有 llama/qwen2/qwen2-vl 分支;"qwen3" 落 else → 被当 **Qwen2VLForConditionalGeneration**(视觉模型)加载,架构错配。
- 另需 ResQ 专属 R/basis_change artifacts(Qwen3 无);用 ResQ-patched modeling_llama_2(无 Qwen3/QK-Norm 等价);venv_resq 容器重建后损坏。多重壁垒。

## 核心论据(论文 §6.2 RQ1)

对手的 **Llama-wired 量化管线系统性无法泛化到 Qwen3 的 QK-Norm 架构**:
- 旋转类(QuaRot/SharQ 42804/ARCQuant):Hadamard/旋转融合不处理 QK-Norm → 数值崩塌或 assert 崩
- kernel 锁版本类(MicroMix):固定 tf 版本不支持 Qwen3
- 官方 repo 无分支类(ResQ):根本没有 qwen3 代码路径

唯一跑通的 FP8 是因为**架构无关**。而 **AdaMix 的 Qwen3 plugin 原生支持**(head_dim=128 + QK-Norm 线程化 + down_proj had68/had100),全 11 档 r × KV16/KV4 曲线完整落地(见 metricsweep)。→ "跨架构泛化"是 AdaMix 相对所有旋转类对手的结构性优势,不是调参结果。
