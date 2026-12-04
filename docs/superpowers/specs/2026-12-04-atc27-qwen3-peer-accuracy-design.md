# ATC27 Qwen3 对手精度补测 — 设计定稿

> 2026-12-04 ｜ 平台:RTX PRO 6000 (SM120, 10.208.130.90, 容器 luofan-plaquant)
> 源 spec:`~/.gemini/.../ATC27_SUPPLEMENTAL_EXPERIMENTS.md` ｜ 论文位置:§6.2 RQ1 (Figure 6 + Table 1)
> 范围(用户 2026-12-04 定):**只做 Qwen3-8B + Qwen3-14B,不做 32B**;方法崩塌 **as-is 如实记录,不魔改**。

## 1. 目标

把 4 个对手方法在 **Qwen3-8B / Qwen3-14B** 上补齐精度(wiki/c4/MMLU),回填论文 Figure 6 右两列 + Table 1。= 4 方法 × 2 尺寸 = **8 格**(每格 wiki+c4+mmlu_lim25)。

## 2. 方法难度分档(决定执行顺序与预期)

| 档 | 方法 | runner | 预期 | 处置 |
|---|---|---|---|---|
| **1 近乎现成** | FP8 W8A8 | `rd_qwenmid_vllm_ppl.py`(PPL,model-agnostic) + lm-eval vllm backend(MMLU lim25) | 大概率全绿 | 需造 `unsloth--Qwen3-{8b,14b}-fp8` llm-compressor ckpt |
| **2 可能撞 Llama 墙** | MicroMix | `rd_newacc_peer.py --peer micromix`(Llama 硬编码 reorder_model_llama) | 大概率 collapsed(SharQ/ARC 同管线已实锤崩 Qwen3;MicroMix kernel 还 CUDA13 mis-validate) | as-is 跑,崩了记 `collapsed`+日志 |
| **3 官方 repo Llama-wired** | ResQ (W4A4KV4) | `refquant/resq_src/fake_quant/ptq.py`(modeling_llama) | QK-Norm/head_dim 未适配,可能 error/崩 | as-is 跑,崩了记 `unsupported`+日志 |
| **3** | QuaRot (W4A4KV4) | `refquant/run_quarot.py`(modeling_llama) | 同上 | as-is 跑,崩了记 `unsupported`+日志 |

**诚实纪律**:不魔改任何方法的算法/模型管线来"救活"崩塌结果(spec 第1节明令)。崩了就是一个有效的科学结果(Llama 管线不泛化到 Qwen3 QK-Norm 架构),如实入表。

## 3. 评估协议(与已有 Qwen3 BF16/NVFP4 锚点 100% 同口径)

- **WikiText-2 PPL**:wikitext-2-raw-v1 test,2048-token non-overlap,BF16 base。
- **C4 PPL**:QuaRot 标准 256×2048 chunks,seed0。
- **5-shot MMLU (micro acc %)**:lm-eval 0.4.5,**`--limit 25 --batch_size 8` (lim25)**,与 Qwen3 bf16/NVFP4/AdaMix 锚点严格一致。
- **0-shot 6-task avg(可选)**:同 lim25。
- 驱动:`rd_mmlu.py --alloc none --c4 --mmlu --zeroshot --limit 25 --batch_size 8`(一次量化出全指标)——仅 ProMix 路可用此聚合;对手各走自己的 as-shipped harness。

## 4. BF16 锚点复验 Gate(跑方法前确认环境零漂移,|ΔWiki|<0.02)

| 模型 | Wiki | C4 | MMLU(lim25) | 已有锚点文件 |
|---|---|---|---|---|
| Qwen3-8B | 9.725 | 13.30 | 77.68 | `docs/rd_metricsweep_data/qwen3-8b_bf16.json`(验:9.7247/13.299/0.77684 ✅吻合) |
| Qwen3-14B | 8.646 | 12.01 | 80.63 | `docs/rd_metricsweep_data/qwen3-14b_bf16.json`(验:8.6463/12.014/0.80632 ✅吻合) |

## 5. 输出格式

每格 1 json → `docs/rd_atc27_qwen_backfill/{method}_{model}.json`(例 `fp8_w8a8_qwen3-8b.json`),字段仿现有 `docs/rd_newacc_backfill/` 模板:
```json
{
  "method": "resq", "model": "qwen3-8b",
  "status": "ok | collapsed | unsupported",
  "kv_bits": 4, "avg_linear_bits": 4.509,
  "wiki": null, "c4": null, "mmlu_lim25": null, "zeroshot_lim25": null,
  "cmd": "...", "harness": "...", "hardware": "...", "date": "...",
  "wiki_repro": {"measured": ..., "committed": ..., "gate": "..."},
  "raw_server_path": "...",
  "note": "official config / 崩塌时完整错误信息"
}
```
有效位宽必须脚本实算并记录(FP8 ~8.01、MicroMix 按每层 (p4,p6,p8)、ResQ ~4.51、QuaRot ~4.005)。

## 6. 执行阶段

- **P0 准备**:下 Qwen3-14B 模型(8B 已在);造 2 个 FP8 ckpt。(14B 下载已于 2026-12-04 后台启动。)
- **P1 FP8**(第1档):8B/14B × {wiki,c4,mmlu} → 6 指标,大概率全绿。先出成果。
- **P2 对手探测**(第2/3档):MicroMix/ResQ/QuaRot 各先 8B as-is 跑一次 → 绿则续 14B,崩则记 status + 日志、14B 同样记一次确认。
- **P3 回填**:写 8 个 json + 更新源 spec 回填表 + `docs/paper_experiments.md` 表B Qwen3 列。

## 7. Sanity-gate(每格,来自 [[always-sanity-gate-results]])

落地前四件套:① BF16 锚点复验 |ΔWiki|<0.02;② 方法结果 >bf16 下界(量化应劣于 bf16);③ 无 NaN/离谱(崩塌值如 42804 标 collapsed 不入正表);④ wiki↔c4 同向合理。崩塌是有效结果但必须**标 status 并附日志**,不伪装成数字。

## 8. 环境备忘

- 本机(新 Mac)连 Pro6000 用 **`~/Downloads/id_ed25519`**(非 ~/.ssh/)。
- 容器内 runner 在 `/home/luofan/plaquant/promix/scripts/`;对手官方 repo 在 `/home/luofan/{refquant,baselines/peers}/`;FP8 ckpt 存 `/home/luofan/baselines/quant/`。
- venv:`baselines/venv`(vllm/lm-eval)、`baselines/venv_acl44`(lm-eval 0.4.5)、`peers/quarot/venv`(torch2.11)。
- 嵌套 `docker exec bash -lc` 里 echo **不带括号**。
