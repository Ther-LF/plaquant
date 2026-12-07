# ATC27 补充实验 — 总结果索引

> 2026-12-07 更新。8 个补充实验 spec 的结果汇总与数据链接。
> 平台:RTX PRO 6000 (SM120, CUDA13) + Spark GB10。分支 feat/rd-alloc。

## 完成状态总览

| EXP | 内容 | 状态 | 结果文档 | 原始数据 |
|---|---|---|---|---|
| **EXP1** | Qwen3 对手补测(FP8/MicroMix/ResQ/QuaRot × 8B/14B) | ✅ 完成 | [RESULTS_exp1.md](rd_atc27_qwen_backfill/RESULTS_exp1.md) | `rd_atc27_qwen_backfill/*.json` |
| **EXP2** | AdaMix 3B/8B 全量 MMLU 口径修正 | ✅ 完成 44/44 | [RESULTS_exp2.md](rd_atc27_full_mmlu/RESULTS_exp2.md) | `rd_atc27_full_mmlu/*.json` (44) |
| **EXP3** | MicroMix "坏值"调查 | ✅ 定稿(+README复现加固中) | [KERNEL_DIAGNOSIS.md](rd_atc27_micromix_fix/KERNEL_DIAGNOSIS.md) | 同文档 |
| **EXP4** | Qwen3-32B + Llama-70B 补齐 | 🔄 32B 22/22 ✅;70B KV16 7/9(r0.4/0.8 跑中,剩 r1.0) | — | `rd_atc27_70b_32b_backfill/*.json` |
| **EXP5** | Serving r-sweep 毛刺清理 | ❌ 未开始 | — | — |
| **EXP6** | 全局ΔD vs 单层固定 分配消融 | ✅ 完成 42/42 | [RESULTS_exp6.md](rd_atc27_alloc_ablation/RESULTS_exp6.md) | `rd_atc27_alloc_ablation/data/*.json` (42) |
| **EXP7** | 算子36点 + Table5 消融 | 🔄 kernel+基线开发完成,待实测benchmark | — | — |
| **EXP8** | ΔD分配连续性/零-gather 验证 | ✅ 完成(4 gate 全过) | [RESULTS_exp8.md](rd_atc27_contiguity/RESULTS_exp8.md) | `rd_atc27_contiguity/data/*.json` (15) |

## 三个完成 EXP 的一句话结论

### EXP1 — 对手在 Qwen3 系统性失败,AdaMix 原生支持
唯一跑通的对手是 **FP8**(架构无关,近无损:8B 9.80/13.34/77.54、14B 8.66/12.04/79.79)。**QuaRot 崩塌**(8B wiki 43888 因 QK-Norm;14B Hadamard assert 崩)、**MicroMix unsupported**(tf4.50 锁不认 qwen3)、**ResQ unsupported**(无 qwen3 分支)。核心论据:对手的 Llama-wired 旋转/kernel 管线不泛化 Qwen3 QK-Norm,而 AdaMix 的 Qwen3 plugin 原生跑通全曲线。

### EXP2 — AdaMix 全量 MMLU 曲线(44点)全部单调、同口径
3B/8B × KV16/KV4 × 11档 r 全铺完,全 44 点 **n=14042 真全量**逐点验证。wiki 4 条曲线严格单调下降,MMLU 随 r↑ 升。**修正了一次假数据事故**:8B 首轮 22 点误带 lim25(67.02 是抽样伪影),已全量重跑——**8B bf16 全量真值 = 65.33**(非 67.02),AdaMix 8B r1.0 = 63.97(低于 bf16 ~1.3pp,是量化真实代价);3B bf16 = 56.15,r1.0 = 55.61。

### EXP3 — MicroMix 的"坏值"是真值,非 bug(重大纠错)
spec 以为 MicroMix 9.05/7.39 是 CUDA13 坏 kernel 的悲观下界该修到 ~8.5。**三重验证证伪**:(1) kernel 正确(推理用标准 CUTLASS GEMM,--validate 失败是 harness 缺陷);(2) 配置官方(lamda=1.0,avg_bits 5.2256 匹配);(3) **官方 main.py 原生跑复现 wiki 9.045/MMLU 49.62**。MicroMix 在小模型退化大是方法本身弱点,不是基线跑坏。应撤销旧"坏kernel悲观值"注记。

## 待办(EXP4/5/7)

- **EXP4**: 32B 22/22 完成;70B KV16 r0.4/r0.8 跑中,剩 r1.0。
- **EXP5**: serving 单副本重测(PROMIX_DECODE_GEMV=0),需 vLLM bench + 干净卡。
- **EXP7**: kernel + 官方 torch._scaled_mm_v2 naive 基线(与 §3.3 Fig5 同源,act-MSE 与 fused 逐值对齐)开发完成;待实测 Table5 benchmark。

## EXP6 一句话结论

**全局预算分配显著优于单层固定比例,低预算差距最大**(r0.05: 3B +0.55 / 8B +0.45 PPL),排序指标(实测ΔD vs 方差proxy)是二阶效应;shipped measured r0.125 锚点在消融管线中零漂移复现。

## EXP8 一句话结论

**shipped 的 measured(实测ΔD)分配在 b=512 已 100% 零-gather**:Llama-3B/8B 的 FP8 组 168/168、192/192 全落 PCA 尾部连续块(Π=I),Spearman ρ(ΔD, ring_idx)=1.000、Top-1/2 尾部命中 100%;Qwen3-8B 99.5–100%。b=32 才有 10.1%/14.6% 非连续,b≥64 塌到 ~0——组宽 512 使 ΔD 严格对齐 PCA 尾部。**结论:measured 无需改 global_var 即天然零-gather**,直接回应审稿人"ΔD 与 PCA 顺序一致吗"。偶发 gather 成本仅 +4.4µs(算子 +0.4%)。
