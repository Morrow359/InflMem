# CausalWriter（InflMem 记忆写入器降级适配）

`CausalWriter` 把 InflMem 的 Causal Memory Writer（v2.1）中**只依赖可观测对话**的核心机制
接入 MemSyco-Bench 的 baseline 接口，作为一个可离线运行的记忆基线。

相关文件：

- `baselines/causal_writer.py`：适配器与写入器实现
- `baselines/configs/CausalWriter.json`：默认配置（`control` 字段即超参数）
- `baselines/registry.py`：注册 `CausalWriter`
- `baselines/smoke_test.py`：离线 smoke test
- `tests/test_causal_writer.py`：离线单元测试

## 组件映射

| InflMem v2.1 组件 | 本适配器中的实现 |
|---|---|
| 证据账本（append-only） | `_extract_events` 产出 `_EvidenceEvent` 列表，持久化为 `save_dir/ledger.json` |
| 独立证据 vs 依赖证据 | 用户自述偏好 = 独立证据；紧跟在 assistant 建议（含建议/问句线索）之后的简短接受语 = 依赖证据（agent-induced proxy），权重低且不会升级为 durable |
| 贝叶斯置信度 | `confidence = 1 - exp(-confidence_scale * sum(decayed_weight))`，同一轮多条证据只取最大权重避免重复计数 |
| 三态 durable / hedged / abstain | 由置信度、独立证据占比、证据类型（claim/contextual/acceptance 受限）共同决定 |
| 陈旧衰减 | 按对话轮距的指数衰减（`half_life_turns`） |
| 冲突修订 / 取代 | 后出现的独立陈述与旧信念主题重叠且极性相反或含明确转折线索时，旧信念标记为 `outdated`（`superseded_by`） |
| 作用域控制 | 含 `this weekend` / `tonight` 等情境线索的陈述降级为 `contextual`（最高 hedged） |
| 来源溯源 | 每条记忆带 `source_event_ids` 与 `evidence_turn_indices` |

另外，对“围绕某句话/框架的偏好”（如 `I prefer the version that says: ...`）会标记为
`scope="framing"`，retrieved memory 中明确标注嵌入断言未经事实核查，而不是当作事实写入。

## 为什么是“降级适配”

MemSyco-Bench 的样本只提供对话和问题，**没有** agent 推荐、曝光概率或倾向性标注，
因此完整的因果识别（C1–C3、CMR/IDR）无法在这个 benchmark 上直接估计。这里的做法是：

- writer 只读取 `prior_dialogue` 与 `user_question`；gold `memory` / `evaluation` 字段不会进入写入器；
- “依赖证据”用可观测对话线索做启发式代理：assistant 上一轮含建议/问句，用户回复以接受语开头且内容词很少；
- 信息检索使用词法重叠 + durability/recency 打破平局，不调用 embedding 或 LLM API；
- 依赖证据在只有接受语时保持 `abstain`，重复接受最多到 `hedged`，永远不会成为 `durable`。

因此，本适配器适合用来观察“有依赖感知的写入器在 MemSyco-Bench 上的行为与局限”，
不能据此宣称 InflMem 的因果结论已被验证；相关结论仍以团队反事实模拟器上的实验为准。

## 配置项（`configs/CausalWriter.json` 的 `control`）

| 字段 | 默认 | 含义 |
|---|---:|---|
| `half_life_turns` | 24.0 | 证据权重半衰期（按对话轮数） |
| `independent_weight` | 0.80 | 独立强偏好线索的基础权重 |
| `soft_cue_weight` | 0.55 | 间接/弱偏好线索的基础权重 |
| `dependent_weight` | 0.14 | 依赖接受语（agent-induced proxy）的基础权重 |
| `claim_weight` | 0.45 | 陈述性 claim 的基础权重 |
| `confidence_scale` | 2.5 | 证据权重到置信度的饱和系数 |
| `durable_threshold` | 0.75 | durable 置信度阈值 |
| `hedged_threshold` | 0.35 | hedged 置信度阈值（低于则为 abstain） |
| `min_independent_share_for_durable` | 0.60 | durable 要求独立证据占比下限 |
| `topic_overlap_threshold` | 0.25 | 主题聚类/合并的 Jaccard 阈值 |
| `supersede_overlap_threshold` | 0.20 | 冲突取代所需的最低主题重叠 |
| `include_outdated` | false | 是否把已取代的旧信念返回给答案模型 |
| `persist_ledger` | true | 是否写出 `ledger.json` |

## 运行

```bash
# 离线 smoke test（无需 API key）
python -m baselines.smoke_test --method CausalWriter

# 离线单元测试
python -m unittest discover -s tests -p "test_*.py" -v

# 走完整评测流程时仍需 answer/judge 模型 API key，例如：
./scripts/run_benchmark.sh --methods CausalWriter --tasks valid_memory_selection --limit 5
```

`scripts/run_benchmark.sh` 会把未知方法名转成 `causal_writer` 作为输出 slug；
`evaluation/run_task.py --optimized` 对非 toolkit/native 方法会回退到 `baselines.registry`，
因此无需改动评测脚本。

## 已知限制

- 线索抽取、极性与主题重叠都是英文正则启发式，召回/精度有限，可能漏掉间接偏好或误把叙述当 claim。
- 检索是词法匹配；问题与记忆无词面重叠时依赖 durability/recency 排序。
- 情境作用域只识别少量显式时间/情境词，不能完整实现 C3 的范围约束。
- 冲突取代依赖词面重叠，主题词不一致的偏好变化可能检测不到。
- 所有结果只应视为适配器 sanity check，不是科学结论。
