# ATC27 补充实验 — 总结果索引

> 2026-12-05 更新。7 个补充实验 spec 的结果汇总与数据链接。
> 平台:RTX PRO 6000 (SM120, CUDA13) + Spark GB10。分支 feat/rd-alloc。

## 完成状态总览

| EXP | 内容 | 状态 | 结果文档 | 原始数据 |
|---|---|---|---|---|
| **EXP1** | Qwen3 对手补测(FP8/MicroMix/ResQ/QuaRot × 8B/14B) | ✅ 完成 | [RESULTS_exp1.md](rd_atc27_qwen_backfill/RESULTS_exp1.md) | `rd_atc27_qwen_backfill/*.json` (9) |
| **EXP2** | AdaMix 3B/8B 全量 MMLU 口径修正 | ✅ 完成 44/44 | [RESULTS_exp2.md](rd_atc27_full_mmlu/RESULTS_exp2.md) | `rd_atc27_full_mmlu/*.json` (44) |
| **EXP3** | MicroMix "坏值"调查 | ✅ 定稿 | [KERNEL_DIAGNOSIS.md](rd_atc27_micromix_fix/KERNEL_DIAGNOSIS.md) | 同文档 |
| **EXP4** | Qwen3-32B + Llama-70B 补齐 | 🔄 32B KV16 11/11 + KV4 5/11;70B 跑起 | — | `rd_atc27_70b_32b_backfill/*.json` |
| **EXP5** | Serving r-sweep 毛刺清理 | ❌ 未开始 | — | — |
| **EXP6** | 全局ΔD vs 单层固定 分配消融 | ✅ 完成 42/42 | [RESULTS_exp6.md](rd_atc27_alloc_ablation/RESULTS_exp6.md) | `rd_atc27_alloc_ablation/data/*.json` (42) |
| **EXP7** | 算子36点 + Table5 消融 | 🔄 开发中 | — | — |

## 三个完成 EXP 的一句话结论

### EXP1 — 对手在 Qwen3 系统性失败,AdaMix 原生支持
唯一跑通的对手是 **FP8**(架构无关,近无损:8B 9.80/13.34/77.54、14B 8.66/12.04/79.79)。**QuaRot 崩塌**(8B wiki 43888 因 QK-Norm;14B Hadamard assert 崩)、**MicroMix unsupported**(tf4.50 锁不认 qwen3)、**ResQ unsupported**(无 qwen3 分支)。核心论据:对手的 Llama-wired 旋转/kernel 管线不泛化 Qwen3 QK-Norm,而 AdaMix 的 Qwen3 plugin 原生跑通全曲线。

### EXP2 — AdaMix 全量 MMLU 曲线(44点)全部单调、同口径
3B/8B × KV16/KV4 × 11档 r 全铺完。wiki 4 条曲线严格单调下降,MMLU 随 r↑ 升,r1.0 贴近不超 bf16。**修正了 spec 的口径误解**:8B bf16 真值 67.02(非65.28),AdaMix r1.0=67.09 其实近无损。

### EXP3 — MicroMix 的"坏值"是真值,非 bug(重大纠错)
spec 以为 MicroMix 9.05/7.39 是 CUDA13 坏 kernel 的悲观下界该修到 ~8.5。**三重验证证伪**:(1) kernel 正确(推理用标准 CUTLASS GEMM,--validate 失败是 harness 缺陷);(2) 配置官方(lamda=1.0,avg_bits 5.2256 匹配);(3) **官方 main.py 原生跑复现 wiki 9.045/MMLU 49.62**。MicroMix 在小模型退化大是方法本身弱点,不是基线跑坏。应撤销旧"坏kernel悲观值"注记。

## 待办(EXP4/5/7)

- **EXP4**: 32B KV4 剩 r{0.0,0.7,0.8,0.9}(r0.3/0.4/0.6 在跑);70B KV16 8 点(RAM-bound,offload,r0.125 已启动)。
- **EXP5**: serving 单副本重测(PROMIX_DECODE_GEMV=0),需 vLLM bench + 干净卡。
- **EXP7**: 需实现 PROMIX_NAIVE_TWO_LAUNCH vLLM 开关 + 算子36点脚本对齐。

## EXP6 一句话结论

**全局预算分配显著优于单层固定比例,低预算差距最大**(r0.05: 3B +0.55 / 8B +0.45 PPL),排序指标(实测ΔD vs 方差proxy)是二阶效应;shipped measured r0.125 锚点在消融管线中零漂移复现。
