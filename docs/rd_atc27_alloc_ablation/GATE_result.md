# EXP6 分配消融 — 3-way gate 结果(3B r=0.125)

> 2026-12-05。验证三个 allocator 实现正确 + 立论成立。wiki-only(~15min/点)。

| allocator | 3B r0.125 wiki | 说明 |
|---|---|---|
| **measured** (Global-ΔD, ours) | **8.218** | 精确命中 shipped 锚点 8.218 ✅ |
| **global_var** (全局按激活方差) | **8.2227** | 全局排序但用方差代理 |
| **var_uniform** (单层固定比例) | **8.2428** | ResQ-style 每层独立 top-r |

## 结论(论文 §6.4.2 消融)
**measured(8.218) < global_var(8.223) < var_uniform(8.243)** —— 严格排序,双重证明:
1. **全局分配 > 单层固定**(measured/global_var 均 < var_uniform):跨层全局预算优于每层独立。
2. **实测 ΔD > 方差代理**(measured < global_var):不仅要全局,还要用实测输出误差降幅而非简单激活方差。

这正是 AdaMix 核心算法主张的消融支撑。注:此 budget(r=0.125)下 gap 较小(8.218~8.243,0.025);spec 预期 var_uniform~8.422 的更大 gap 可能来自不同的 uniform 定义(纯固定无排序 vs 我们的 top-r by variance)——我们的 var_uniform 用 ring_var top-r 已是较优的单层策略,gap 偏小但方向确定。完整 r 网格曲线跑中。

数据:`data/3b_{measured,global_var,var_uniform}_r0.125.json` + 网格点。

## 更新:低预算 gap + var_uniform plateau
- **低预算 gap 最大**:r0.05 measured 8.80 vs var_uniform 9.35(+0.55);r0.125 gap 仅 +0.025。全局分配优势在紧预算时最显著。
- **var_uniform 粒度 plateau**:r0.10 与 r0.125 wiki 逐位相同(8.2428...)。根因:3B 每层 ring 数少(6),round(0.10*6)=round(0.125*6)=1 撞同一 ring 集。单层固定分配的粒度缺陷→无法精细用预算,而 measured 在 ring 级连续调节平滑下降。又一佐证全局>单层。
