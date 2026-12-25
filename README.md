# agent-harness-engineering

**研究问题**：Harness 工程怎么做——Agent 运行时骨架到底由哪些层组成，每层解决什么问题，什么时候该自己写、什么时候用框架？

一句话定义：**模型负责提议下一步，harness 决定模型看见什么、能做什么、什么时候停。** 同一个模型换个 harness，分数和账单都能差出几倍（见资料综述），所以 harness 不是胶水代码，是 Agent 系统的主体工程。

## 资料综述

- Anthropic《Building Effective Agents》（2024-12）：最成功的落地不是复杂框架，而是简单可组合的模式；先分清 workflow（代码定路径）和 agent（模型定路径），复杂度只在能证明收益时才加。https://www.anthropic.com/engineering/building-effective-agents
- Anthropic《Effective Context Engineering for AI Agents》（2025-09）：上下文是有限的注意力预算，目标是“最小的高信号 token 集”；长任务靠 compaction、结构化笔记、子 Agent 上下文隔离三件套。https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Anthropic《Effective Harnesses for Long-Running Agents》（2025-11）：跨多个上下文窗口的任务，光靠压缩不够，要初始化会话 + 一次一个增量 + 持久化产物（功能清单 JSON、进度文件、描述性 git 历史）。https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents
- OpenAI Agents SDK 的原语划分：Agent（模型+指令+工具）、Runner（循环）、Handoffs（转交）、Guardrails（输入/输出/工具三级校验）、Sessions、Tracing（默认开，每次运行一个 trace、每步一个 span）。https://resources.rework.com/libraries/ai-terms/what-is-the-openai-agents-sdk
- LangGraph 的核心原语是 checkpointer：每步存状态快照，由此得到崩溃恢复、人工介入暂停（interrupt）、时间旅行调试、审计轨迹；生产用 PostgresSaver。https://tinylab.dev/courses/rag-langchain-langgraph/module-10-langgraph-memory-hitl/lesson/
- OpenHands 的三件套：事件流（所有 action/observation 的追加日志，是唯一事实源）、Agent（state→action 的纯映射）、每会话一个 Docker 沙箱 runtime（动作在沙箱内执行，宿主机不暴露）。https://ai-infrastructure.net/openhands-platform/
- 固定模型换 harness 的实测研究：通过率差异常在重跑噪声内（约 5 个百分点内等价），但**每任务成本可差 3 倍**，差距主要来自每步都要重发的系统提示+工具定义前导。https://arxiv.org/html/2610.04433
- 另一派观点（Binding Constraint Thesis）：长任务上 harness 配置对性能方差的解释力常超过模型选择，不披露 harness 的排行榜不可比。https://arxiv.org/pdf/2605.23950v1.pdf

两派其实不矛盾：harness 对**通过率**的影响容易被噪声淹没，对**成本、可靠性、可控性**的影响是实打实的。工程上先把后者做对。

## 架构拆解：七层

| 层 | 负责什么 | 没它会怎样 | 典型实现 |
| --- | --- | --- | --- |
| 1. 循环与预算 | 何时再调模型、何时停；步数/token/时长/金额硬上限；死循环检测（同工具同参数重复） | 无限循环、账单失控 | while 循环 + Budget 对象 + (tool,args) 哈希窗口 |
| 2. 工具层 | 工具定义、参数校验、超时、输出截断、错误格式化 | 模型乱调、巨型输出撑爆上下文 | 小而锐的工具集、JSON Schema 校验、错误信息写明怎么改 |
| 3. 上下文层 | 每轮模型看见什么：系统提示、任务状态、检索结果、近期步骤、压缩 | 指令被冲掉、窗口溢出、注意力稀释 | 分层拼装、工具输出截断+指针、触发式 compaction、笔记外置 |
| 4. 状态与恢复 | 每步持久化、崩溃续跑、人工审批暂停/恢复、回放 | 进程一挂全重来、审批只能同步等 | checkpointer（Postgres）、事件流、interrupt/resume |
| 5. 执行隔离 | 代码/命令在沙箱跑、权限分级、密钥不进上下文 | 误删文件、密钥泄露、注入得逞 | Docker 每会话一容器、只读/可写分级、审批门 |
| 6. 可观测 | 每步 trace、成本计量、失败归因 | 出问题只能猜、成本黑盒 | span 化 trace（模型/工具/校验各一 span）、token 账本 |
| 7. 评测与回归 | 改 harness 前后跑固定任务集、对比通过率与成本 | 改好改坏全凭感觉 | 任务集+重跑基线（噪声校准）、candidate→locked 门禁 |

关键原则（综述共识）：**确定性代码管不变量，模型管判断。** 校验、权限、重试、预算、状态迁移写死在代码里，永远不要靠提示词“请不要……”；错误分两类——基础设施错误（429/超时）harness 静默重试，语义错误（参数错/工具选错）作为 observation 给模型改。

## 实验

`experiment.py` 纯标准库模拟，固定种子可复现。参数是建模假设，结论看相对排序。

### 实验一：工具失败重试策略

任务需 12 步成功工具调用；每步 8% 基础设施错误、6% 语义错误；4000 次模拟。

| 策略 | 成功率 | 模型步数 | 错误信息 token | 重复副作用/次 |
| --- | ---: | ---: | ---: | ---: |
| A 无重试 | 0.169 | 5.97 | 0 | 0 |
| B 错误全给模型 | 1.000 | 14.11 | 634 | 0 |
| C harness 重试基础设施错误 | 1.000 | 12.85 | 256 | 0.167 |
| D C + 幂等键 | 1.000 | 12.86 | 260 | 0 |

读法：无重试时 12 步任务成功率只剩 17%——单步 86% 可靠，串 12 步就是灾难，这就是 harness 存在的第一理由。错误全给模型也能成功，但模型步数多 10%、错误 token 多 2.5 倍，还会把正确调用“修”坏。harness 静默重试最省，但写操作重试会产生重复副作用（0.167 次/任务），幂等键一加归零。**结论：基础设施错误 harness 重试 + 写操作幂等键 + 语义错误给模型，三件套缺一不可。**

### 实验二：上下文压缩触发点

128k 窗口、每步涨 4k、60 步任务、20 个关键事实；触发点为窗口占比。

| 触发点 | 压缩次数 | 总输入 token | 期望丢失事实 |
| --- | ---: | ---: | ---: |
| 50% | 4 | 2.17M | 4.52 |
| 70% | 2 | 3.00M | 3.18 |
| 80% | 2 | 3.13M | 3.52 |
| 90% | 2 | 3.49M | 3.86 |
| 95% | 2 | 3.84M | 4.08 |

读法：触发太早（50%）压缩次数翻倍、事实丢失最多，只省 token；70% 是拐点——再晚 token 账单线性涨、丢失也涨（单次折叠量更大）。**结论：70% 左右触发，且关键事实不要只靠压缩摘要，要外置成结构化笔记/任务账本钉在上下文顶部**（与 Anthropic 长任务 harness 的做法一致）。

## 选型决策表

| 你的场景 | 建议 | 理由 |
| --- | --- | --- |
| 单轮/短链路、路径可预定义 | 不用 agent，写 workflow | Anthropic 第一原则：能不用 agent 就不用 |
| 工具少、任务短、快速验证 | 自己写循环（几百行） | 框架抽象此时是负担；预算/重试/截断自己加 |
| 需要暂停审批、崩溃恢复、长流程 | LangGraph 类（checkpointer 原语） | 状态持久化与 interrupt 是现成的，自己写易错 |
| 需要转交/多专家、快速上线 | OpenAI Agents SDK 类（handoffs+guardrails+tracing） | 原语小、trace 默认开；注意 guardrail 覆盖范围有洞 |
| 执行任意代码（coding agent） | 沙箱 runtime（OpenHands 类或自建 Docker 池） | 隔离是硬需求，事件流便于回放审计 |
| 内部平台、多团队共用 | 自研 harness + 借鉴上述原语 | 权限、审计、成本分摊、模型路由都要贴合组织 |

自研时的最小可用骨架顺序：循环+预算 → 工具校验/截断/错误格式化 → trace 与成本账本 → 重试分型+幂等 → 上下文分层与压缩 → 状态持久化 → 沙箱与审批。每加一层，用固定任务集回归验证收益再保留。

## 结论

1. Harness 是七层工程（循环预算、工具、上下文、状态恢复、隔离、可观测、评测），模型只是其中一环的调用对象。
2. 可靠性靠乘法：单步 86% 串 12 步剩 17%，重试分型+幂等键把它拉回接近 100%，且比“错误全给模型”省 10% 步数、60% 错误 token。
3. 压缩触发约 70% 窗口是拐点；关键状态外置成账本，不押注摘要质量。
4. 成本差异主要来自每步重发的前导（系统提示+工具定义），工具定义裁剪和提示缓存是第一优化项。
5. 框架选型看原语是否命中你的硬需求（持久化/转交/沙箱），不看热度；短任务自己写循环往往更对。

## 局限

- 实验为模拟：错误率、模型“修坏”概率、压缩丢失模型均为假设参数，真实数值需在自有任务集上标定；排序结论对参数扰动较稳健，但未做敏感性扫描。
- 资料综述以厂商工程博客与近期论文为主，厂商叙事有立场；harness 对通过率的影响学界仍有争议（见综述两派）。
- 未实测真实框架（LangGraph/OpenHands）的性能与开销，决策表为原语层面的定性判断。

## License

MIT
