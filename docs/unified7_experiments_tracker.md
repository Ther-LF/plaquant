# 统一 7-Projection AdaMix 正式实验进度登记表（ATC 2027）

> **定稿时间**：2026-12-08（与用户逐项确认对齐 [2026-12-08-atc27-unified7-experiment-plan.md](superpowers/specs/2026-12-08-atc27-unified7-experiment-plan.md)、`introduction.tex`、`evaluation.tex`）
> **最后更新**：2026-12-09 04:23 CST
> **状态标记**：`✅` 已完成（通过核验） / `🔄` 运行中 / `⬜` 待跑 / `♻️` 复用已有同口径数据（无需重跑）
> **统一配方（全 7 模型 & 全消融零特调）**：7/7 投影统一（`R1 b=512`, `R2 b_h=32`, `o_proj` 16×32 打包进同一全局 $\Delta D$ 池、无 `clamp_chosen`、`q/k/v` & `gate/up` 原子绑定）、参数加权 `avg_linear_bits = 4.50 + 3.75 × avg_fp8_param ∈ [4.50, 8.25]`、`gptq_nsamples=512, percdamp=0.01, WEIGHT_MSE_STEPS=7, ACT_MSE_STEPS=3/2, WEIGHT_2LEVEL=1`、纯单副本 Serving（`PROMIX_DECODE_GEMV=0`）。
> **预算网格（两档分批跑齐）**：
> - **第一批 7 点**：`r ∈ {0.0, 0.05, 0.125, 0.25, 0.5, 0.75, 1.0}`
> - **补齐十进制 7 点（合计 14 点）**：`r ∈ {0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9}`（先小中模型 `1B/3B/8B/Qwen3-8B`，紧接大模型 `Qwen3-14B/32B/70B`）

---

## 跟踪表 A — 主精度前沿（§6.2 Figure 6 & Table 1，全 7 模型）

> 口径：前 6 模型全量 `14,042` 5-shot MMLU（`--real_kernel`，硬断言 `n=14042`）；`Llama-3-70B` 用双卡 `accelerate` `lim25 (n=1425)` 对齐所有 70B 外部对手。KV16 与 KV4 均测 MMLU。
> 服务器路径：`/home/luofan/unified7_eval/stage1/`

| 模型 | KV | 第一批 7 点（Wiki / C4） | 第一批 7 点（MMLU / 0-shot） | 补齐十进制 7 点（共 14 点） | 当前状态 & 亮点 |
|---|---|---|---|---|---|
| **Llama-3.2-1B-Instruct** | KV16 | `7/7 ✅` | MMLU `7/7 ✅` · 0-shot `7/7 ✅` | `7/7 ✅` | **全 14/14 完成！**（`MMLU 40.73%→45.70%`, `zs 55.25%→59.29%`） |
| **Llama-3.2-1B-Instruct** | KV4 | `7/7 ✅` | MMLU `7/7 ✅` | `7/7 ✅` | **全 14/14 完成！**（`MMLU 39.95%→44.94%`，含十进制 7 点；1B 合计 28/28 全完！） |
| **Llama-3.2-3B** | KV16 | `7/7 ✅` | MMLU `7/7 ✅` · 0-shot `7/7 ✅` | `0/7 🔄` | 第一批全完（`wiki 9.38→7.93`, `MMLU 50.59%→55.68%`）；GPU 4 跑完 A1 紧接补齐 |
| **Llama-3.2-3B** | KV4 | `7/7 ✅` | MMLU `7/7 ✅` | `0/7 🔄` | 第一批全完（`wiki 9.49→7.98`, `MMLU 50.43%→55.31%`）；GPU 4 跑完 A1 紧接补齐 |
| **Llama-3-8B** | KV16 | `7/7 ✅` | MMLU `7/7 ✅` · 0-shot `7/7 ✅` | `7/7 ✅` | **全 14/14 完成！**（`MMLU 58.91%→64.91%`，光滑单调） |
| **Llama-3-8B** | KV4 | `7/7 ✅` | MMLU `7/7 ✅` | `3/7 🔄` | 第一批全完；**GPU 6 已完 `r=0.1/0.2/0.3`，正跑 `r=0.4`（~1.5 h 后 8B 28/28 全完）** |
| **Qwen3-8B** | KV16 | `7/7 ✅` | MMLU `7/7 ✅` · 0-shot `7/7 ✅` | `0/7 🔄` | 第一批全完（`MMLU 71.34%→74.68%` vs BF16 `74.93%`）；GPU 7 排队补齐十进制 7 点 |
| **Qwen3-8B** | KV4 | `7/7 ✅` | MMLU `1/7 🔄`（GPU 7 跑中） | `0/7 🔄` | **GPU 7 已完 `r=0.0 (71.32%)`，`r=0.05` MMLU 已至 79%！** |
| **Qwen3-14B** | KV16 | `7/7 ✅` | MMLU `7/7 ✅` · 0-shot `7/7 ✅` | `0/7 🔄` | 第一批 7/7 全完（`r=1.0: 78.69%` 超 FP8 `78.56%`）；**GPU 0 已启动 Tier-2 十进制 7 点补齐** |
| **Qwen3-14B** | KV4 | `7/7 ✅` | MMLU `7/7 ✅`（全量 `14,042`） | `0/7 🔄` | **第一批 7/7 KV4 全量 MMLU 全完（`76.60%→78.54%`）**；GPU 0 紧接补齐十进制 7 点 |
| **Qwen3-32B** | KV16 | `4/7 🔄` | MMLU `4/7 🔄` · 0-shot `4/7 🔄` | `0/7 ⬜` | **GPU 1 已完 `r=0.0..0.25` (`r=0.25: 7.755/81.14%/zs 74.86%` 仅距 BF16 0.10 pp 0-shot!)，正跑 `r=0.5` (L40/64)；GPU 5 ~20m 后接反向车道** |
| **Qwen3-32B** | KV4 | `0/7 ⬜` | MMLU `0/7 ⬜`（含全量 MMLU） | `0/7 ⬜` | GPU 5 接续（`--mmlu --batch_size 1`） |
| **Llama-3-70B-Instruct** | KV16 | `2/7 🔄` | MMLU `lim25` `2/7 🔄` · 0-shot `2/7 🔄` | `0/7 ⬜` | **GPU 2, 3：`r=0.05` 全完（`6.119/10.005/MMLU 77.26%/zs 75.33%`, 暴救 `+48.6 pp` MMLU!），`r=0.125` GPTQ 已至 Layer 67/80！** |
| **Llama-3-70B-Instruct** | KV4 | `0/7 ⬜` | MMLU `lim25` `0/7 ⬜` | `0/7 ⬜` | Tier-2 排队中（`rd_scale70b_lmeval.py` 带 `lim25` MMLU） |

---

## 跟踪表 B — 外部基线与全量 BF16 锚点对齐（§6.2）

> 服务器路径：`/home/luofan/unified7_eval/anchors/`

| 模型组 | 对手 / 锚点 | 口径 | 状态 | 备注 / 数值 |
|---|---|---|---|---|
| **Llama-3 (`1B/3B/8B/70B`)** | 外部竞争对手（`FP8/NVFP4/GPTQ/AWQ/QuaRot/SpinQuant/Atom/ResQ/CoQuant/ARCQuant/MicroMix/SharQ`） | 已有同协议全量（70B `lim25`） | `♻️` | 直接复用 `docs/dashboard_data.json` |
| **Llama-3 (`1B/3B/8B`)** | BF16 同 harness 锚点 | Wiki + C4 + 全量 `14,042` MMLU + 0-shot | `✅` | `1B: 13.16 / 45.34% / 59.33%`；`3B: 7.81 / 56.11% / 68.09%`；`8B: 6.14 / 65.28% / 73.33%` |
| **Qwen3-8B** | BF16 锚点 | Wiki + C4 + 全量 `14,042` MMLU + 0-shot | `✅` | `wiki=9.7247, MMLU=74.93%, zs=70.41%` |
| **Qwen3-14B** | BF16 锚点 | Wiki + C4 + 全量 `14,042` MMLU + 0-shot | `✅` | `MMLU=78.80%` |
| **Qwen3-32B** | BF16 锚点 | Wiki + C4 + 全量 `14,042` MMLU + 0-shot | `✅` | **`wiki=7.6074, c4=10.7815, MMLU=81.98% (n=14042), zs=74.96%`**（全 6 模型 BF16 锚点齐备！） |
| **Qwen3 (`8B/14B/32B`)** | `FP8 W8A8`（`Qwen3-32B-fp8` 已量化完成 ✅）+ `NVFP4` | Wiki + C4 + **全量 `14,042` MMLU** + 0-shot（vLLM 后端） | `5/6 🔄` | **`8B/14B/32B-fp8` (`74.81/78.56/81.69%`) + `8B/14B-NVFP4` (`72.96/77.60%`) 全完**；GPU 5 正跑最后一项 `32B-NVFP4` (MMLU 46%，~20 min 后切入 32B 反向车道！) |
| **Qwen3 (`8B/14B/32B`)** | `QuaRot / ResQ / MicroMix` | 旧实测崩塌/不支持记录 | `♻️` | 复用 `docs/rd_atc27_qwen_backfill/` |

---

## 跟踪表 C — 算子微基准（§6.3）与双平台 Serving（§6.4）

> 服务器路径：Pro6000 `/home/luofan/unified7_eval/stage3/`；Spark GB10 `/home/luofan/unified7_gb10/`

| 平台 | 项目 | 覆盖范围 | 状态 | 关键结果 / 备注 |
|---|---|---|---|---|
| **SM120 + SM121** | §6.3 算子微基准（图 7） | 36 点纯形状 `(M, N, K, K_high)` | `♻️` | 复用已有数据（与 `o_proj` 分配无关） |
| **Pro6000 (SM120)** | `Llama-3.2-3B` 统一 7-proj 单副本 Serving | 7 点前沿（`bs=64/128/256` + `L2048` + QServe）+ BF16 + `gate_t0/t2` | `✅` | 7/7 `GATE_T0_PASS (112/112)`，`|ΔPPL| ≤ 0.0077`，Prefill `1.89×→1.18×` |
| **Pro6000 (SM120)** | `Llama-3.2-3B` ShareGPT 512-prompt | `BF16` vs `r=0.125` vs `r=0.25` | `✅` | `r=0.125`: 总吞吐 **+20.7%**，中位 TTFT **-32.4%** |
| **Pro6000 (SM120)** | `Llama-3-8B` 统一 7-proj 单副本 Serving | 7 点前沿（`bs=64/128/256` + `L2048` + QServe）+ BF16 + `gate_t0/t2` | `✅` | 7/7 `GATE_T0_PASS (128/128)`，`r=0.125` Prefill `6520 vs 12381 ms` (**1.90×**) |
| **Pro6000 (SM120)** | `Llama-3-8B` ShareGPT 512-prompt | `BF16` vs `r=0.125` vs `r=0.25` | `✅` | 已完（待统一收割汇总） |
| **Pro6000 (SM120)** | 外部 Serving 对手（`FP8/NVFP4/GPTQ/AWQ` + ShareGPT） | `3B & 8B`（`bs=64/128/256`，**去掉 `bs=16`**） | `♻️` | 复用 `docs/vllm_final_data/`（同栈 BF16 锚点差仅 `0.05%–0.91%`） |
| **Spark GB10 (SM121a)** | `Llama-3.2-3B` 7 点统一导出 | `r ∈ {0.0..1.0}` + `SM121A_KLOW_ZERO_PASS` | `✅` | 7/7 导出全完（`cos=0.999999`） |
| **Spark GB10 (SM121a)** | `Llama-3.2-3B` 单次启动 5-way + 7 点 Serving + 门控 | `boot_id=de09c9e5-681a-4c8a-b28b-795500f07782` | `✅` | **26/26 JSON 全完并已同步本地**！`r=0.125`: Prefill `1.39×`, QServe `b128` `1.24×`, TPOT `59.91 vs 73.94 ms`; `gate_t0` `112/112 PASS`, `gate_t2 |ΔPPL|=0.0093 (r=0.125) / 0.0015 (r=1.0)` |
| **Spark GB10 (SM121a)** | 同 `boot_id` KDA-4 `fk` 开关核验 | `PROMIX_FK=0` vs `PROMIX_FK=1` (`pm3b_7proj_r0.125`) | `✅` | **同一 `boot_id` 完成并已同步本地（总计 28/28 JSON）**！`fk: TPOT 58.09 vs nofk 58.57 ms` |

---

## 跟踪表 D — Motivation 与 7 项消融实验（§3 & §6.5）

| 编号 | 名称与论文对应 | 测什么 / 证明什么 | 状态 | 输出路径 / 预计耗时 |
|---|---|---|---|---|
| **A1** | 算法模块累加消融（表 4） | `3B @ r=0.125` 逐组件累加（RTN → +GPTQ → +Ring → +Uniform → +Global ΔD → +MSE） | `2/5 🔄` | **GPU 4 已完 `s1_rtn (8.990/49.95%)` & `s2_gptq (40.75/48.88%)`，正跑 `s3_ring` (L25/28)** |
| **A2** | 分配策略对比（EXP6） | `3B & 8B` `measured (ΔD)` vs `global_var` vs `var_uniform` 7 点全量 MMLU + Wiki + C4 | `✅` | **3B 14/14 + 8B 14/14 全部完成！** `8B r=0.05: measured 6.702/61.39%` 大幅领先 `var_uniform 7.433/59.60%` |
| **A3** | 环宽 `b` 敏感度（EXP4 / 表 6） | `3B & 8B @ r=0.125` 扫 `b ∈ {32, 64, 128, 256, 512}` | `✅` | **10/10 全部完成！** `3B: 8.303/8.342/8.284/8.276/8.267`; `8B: 6.596/6.580/6.588/6.599/6.592` |
| **A4** | 零 gather 与分头分布（EXP8） | 6 模型 zero-gather 率 + `o_proj` `0/4..4/4` 分头分布 | `✅` | `/home/luofan/unified7_eval/exp8/`（6/6 全完） |
| **A5** | 系统优化累加消融（表 5） | `3B & 8B @ r=0.125` 5 行全实测（Row 1 naive → Row 2–5 融合/分发/split-K/epilogue） | `✅` | **10/10 全部完成！** `3B TPOT 84.31→11.54 ms (7.3×)`；`8B TPOT 123.77→16.51 ms (7.5×)` |
| **A6** | **`o_proj` 头内敏感度（Motivation）+ `b_h=32 vs 128`** | ① 纯通道级 `o_proj` 头内 $\Delta D$ 累计分布；② `Qwen3-8B` & `8B` 对比 `b_h=32` vs `128` | `✅` | **全部完成！** ① 纯通道分布已出（top-25% 占 `37.6%–40.5%`, 头间 `3.0×–3.7×`）；② `Qwen3-8B` 3 点 + `8B` 4 点 `b_h=128` 全完 |
| **A7** | 校准种子稳定性 + 开销/显存表（表 7） | `3B @ r=0.125` 3 个 seed（`0, 1, 2`）+ 单副本显存/磁盘字节 & 离线耗时汇总 | `✅` | **3/3 全完！** `Wiki=8.257±0.013` (`8.267/8.242/8.263`), `MMLU=53.72%±0.43%` (`53.57/53.38/54.21%`) |

---

## 跟踪表 E — 异常排查与记录日志

| 时间 | 事件 | 处理与验证 |
|---|---|---|
| 12-08 09:57 | `Qwen3-32B` 在 `pack_all_targets` 阶段因持有 128 GiB float32 `W_deq` 触发 OOM | 新增逐层流式打包 `wire_real_kernel_inplace`（`cb5ec367`），448/448 层零 OOM 通过 |
| 12-08 09:57 | EXP4 `3b_b64` 遇 HF Hub 瞬断加载 `allenai/c4` 失败 | 重跑全部 6/6 点通过（`EXP4_ALL_DONE`） |
| 12-08 12:20 | `Qwen3-32B r=0.0` 在 MMLU 首 batch（`bs=8`）超显存 234 MiB | 降为 `--batch_size 2`，已零 OOM 跑完全量 `14,042` MMLU（`80.17%`） |
| 12-08 12:20 | GPU 4 脚本里 1B 配置文件名写错 `llama-3.2-1b-instruct` | 改为 `llama-3.2-1b-mxfp8-nvfp4.yaml`，1B/3B/8B BF16 锚点全部跑通 |
| 12-08 18:00 | `/tmp/promix_rk_ext_t213` 被 `$PY_LLAMA`（torch 2.11）覆写导致 `$PY_VLLM`（torch 2.13）符号冲突 | 严格隔离扩展目录：`$PY_VLLM` 专用 `/tmp/promix_rk_ext_vllm213`，`$PY_LLAMA` 专用 `/tmp/promix_rk_ext_llama211`，并已用干净 `vllm213` 覆写修复 `/tmp/promix_rk_ext_t213` 保护 GPU 1 |
| 12-08 19:13 | Table 5 Row 1 (`PROMIX_NAIVE_TWO_LAUNCH=1`) 在 CUDA graph 捕获期间因每次创建 CPU→CUDA LUT tensor 报错 | 在 `quant_utils.py`/`weight_pack.py` 缓存每设备 FP8/FP4 LUT 并用 `torch.exp2`（`61e142d`），CUDA graph 捕获立即通过 |
