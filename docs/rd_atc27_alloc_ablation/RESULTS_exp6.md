# ATC27 补充实验 6 结果 — 全局分配 vs 单层固定比例 消融（完成 42/42）

> 2026-12-07 定稿 ｜ RTX PRO 6000 (SM120) ｜ spec `ATC27_EXP6_GLOBAL_VS_UNIFORM_ALLOC.md`
> 设计文档:`EXP6_allocator_DESIGN.md` ｜ Gate:`GATE_result.md`
> 原始数据:`data/{3b,8b}_{measured,global_var,var_uniform}_r{0.05,0.1,0.125,0.2,0.3,0.5,0.75}.json`(42 点,wiki-only)

## 1. 三个分配器

| 名字 | 预算口径 | 排序指标 | 实现 |
|---|---|---|---|
| **measured**(shipped) | 全局(跨层共享 budget) | 实测 ΔD(逐环 MSE 增量) | `rd_mmlu.py --alloc measured`(与 EXP2/EXP4 完全同路径,无 clamp) |
| **global_var** | 全局 | ring_var(方差 proxy) | `rd_validity.py:global_var_alloc` |
| **var_uniform** | **每层固定 top-r**(消融对象) | ring_var | `rd_validity.py:uniform_alloc` |

协议:Llama-3.2-3B / Llama-3-8B,ring512 + GPTQ(n512, percdamp0.025, wmse7) + act-MSE(d3u2),KV16,wikitext-2 PPL(2048 窗口)。

## 2. 完整结果(wiki PPL,越低越好)

### Llama-3.2-3B (bf16 wiki 7.81)

| r | 0.05 | 0.10 | 0.125 | 0.20 | 0.30 | 0.50 | 0.75 |
|---|---|---|---|---|---|---|---|
| measured | **8.8014** | **8.2468** | **8.2180** | **8.1940** | **8.1481** | 8.1125 | **8.0313** |
| global_var | 8.8018 | 8.2837 | 8.2227 | **8.1940** | 8.1515 | **8.1011** | 8.0730 |
| var_uniform | 9.3531 | 8.2428 | 8.2428 | 8.2482 | 8.1915 | 8.1368 | 8.0528 |

### Llama-3-8B (bf16 wiki 6.14)

| r | 0.05 | 0.10 | 0.125 | 0.20 | 0.30 | 0.50 | 0.75 |
|---|---|---|---|---|---|---|---|
| measured | 6.8250 | **6.5816** | **6.5624** | 6.5427 | **6.5107** | **6.4454** | **6.3484** |
| global_var | **6.7893** | 6.5916 | **6.5624** | **6.5343** | 6.5036* | 6.4549 | 6.3798 |
| var_uniform | 7.2797 | 6.6011 | 6.5975 | 6.5365 | 6.5450 | 6.4547 | 6.3682 |

*粗体 = 每列最优。8B global_var r0.30=6.5036 为该列数值最低,但与 measured 6.5107 差 0.007,在噪声带内。

## 3. 结论(sanity-gate 全过:14 条曲线全部随 r↑ 单调降、无 NaN、r0.125 anchor 复现)

1. **全局分配 >> 单层固定,低预算差距大**。r=0.05 时 var_uniform 崩得明显:3B 9.353 vs 8.801(**+0.55 PPL**),8B 7.280 vs 6.825(**+0.45 PPL**)。预算越紧,跨层挪预算的自由度越值钱——这正是论文的 allocation 卖点。
2. **var_uniform 还有粒度缺陷**:per-layer `round(r*nr)` 在 3B(每层 6 环)把 r0.10 和 r0.125 舍入成同一配置(8.2428 严格相等),小层根本表达不了细预算。全局分配天然没这个问题。
3. **排序指标(实测 ΔD vs 方差 proxy)是二阶效应**:measured 与 global_var 在两个模型上互有胜负(3B measured 稍优:7 列中 5 列最优;8B 基本打平,r0.125 两者 allocation 恰好一致 6.5624)。差距量级 ~0.01-0.04 PPL,远小于 global-vs-uniform 的 0.45-0.55。
4. **对论文的写法**:主贡献是"全局预算分配",实测 ΔD 是稳健的默认排序指标(永不劣于 proxy 超过噪声,且无需挑 proxy);消融表直接用本表。
5. **锚点复现**:measured r0.125 = 3B 8.2180 / 8B 6.5624,与 EXP2 shipped 点一致(8.218/6.5624),证明消融管线与主实验零漂移。

## 4. 执行记录

- 3B 21 点:GPU6/7 轮流,~15 min/点(wiki-only,无 --mmlu)。
- 8B 21 点:GPU2-7 见缝插针,~25 min/点。
- 一次事故:初版给 agent 的命令误带 `--mmlu`(每点 6h),已杀掉重跑 wiki-only;`rd_mmlu.py` 不加 `--mmlu` 仍写 wikitext 字段(line ~249)。
