# ATC27 补充实验总规划 — 7 个 EXP（2026-12-04）

平台 RTX PRO 6000 (SM120, CUDA13) + Spark GB10。本文件是 7 个 spec 的总控台与依赖图。

## 全景表

| EXP | 内容 | 类型 | 规模 | 需写代码? | 状态 |
|---|---|---|---|---|---|
| **EXP1** | Qwen3 对手补测(FP8/MicroMix/ResQ/QuaRot×8B/14B) | 精度 | 8格 | 否 | ✅ **完成** |
| **EXP2** | AdaMix 3B/8B 全量MMLU 修 limit 口径 | 精度 | 44格 | 否(修了gate bug) | 🔄 第一批6点跑中 |
| **EXP3** | MicroMix "坏值"调查 | 诊断 | — | 否 | ✅ **定稿**(非坏值,官方原生复现) |
| **EXP4** | Qwen3-32B+Llama-70B 补齐(AdaMix MMLU+对手) | 精度 | ~50格+大模型 | 否 | 📋 权重找到(latches/models) |
| **EXP5** | Serving r-sweep 毛刺清理(3B/8B 单副本) | 性能 | 2任务 | 否(用现有env) | 📋 基础设施就绪 |
| **EXP6** | 全局ΔD vs 单层固定 分配消融 | 精度 | ~40格 | **是**(Uniform+Global-Var allocator) | 📋 需开发 |
| **EXP7** | 算子36点+r=0修复 + Table5消融 | 性能 | 396点+10行 | **是**(PROMIX_NAIVE_TWO_LAUNCH开关) | 📋 最大最复杂 |

## 依赖图
- EXP3 kernel诊断 → 解锁 EXP1/EXP4/EXP7 的 MicroMix(kernel正确,9.045真值)
- EXP1 对手崩塌结论 → 复用到 EXP4 Qwen3-32B(QuaRot/ResQ/MicroMix同崩)
- EXP5 单副本ckpt → EXP7 Part B Table5 用同一份
- EXP6/EXP7 需写代码(allocator变体 / naive-two-launch开关),是仅有的两个开发任务

## 分类
**纯跑脚本(无需开发)**: EXP1✅ EXP2 EXP3✅ EXP4 EXP5
**需写代码**: EXP6(2个allocator) EXP7(1个vLLM开关+算子脚本对齐)

## 口径备忘(防混)
- EXP2: 全量MMLU 14042 (3B/8B)
- EXP4: lim25 1425 (32B/70B)
- EXP6/EXP7: 主 wiki/c4 PPL + 选测MMLU全量
- EXP5/EXP7-B: serving PROMIX_DECODE_GEMV=0 单副本 (3B 3.18GiB/8B 6.09GiB)

## 推进策略(用户:全部推进,我统筹)
**Wave 1(进行中,无需开发,后台铺)**: EXP2 全44格 + EXP4 AdaMix MMLU(大模型)
**Wave 2(需开发,串行谨慎)**: EXP6 allocator → EXP7 naive开关(都碰量化/vLLM核心,不并行派写agent)
**Wave 3(性能,需干净卡)**: EXP5 + EXP7 算子/Table5
**收尾**: EXP3 回填 + 各 spec 回填表 + 更新论文证据索引
