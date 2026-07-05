# Long Video Understanding 中 Agent 技术路线近两年调研

> 调研时间：2026-07-05  
> 范围：重点覆盖 2024—2026 年以 LLM/VLM Agent、工具调用、记忆、检索/定位、多智能体协作为核心的 long video understanding / long-form video QA / very long egocentric video understanding 工作。

## 1. 结论先行

近两年，long video understanding 方向引入 Agent 技术路线，通常不是为了“让模型一次性看完更长视频”，而是把长视频理解问题改写为一个**可规划、可检索、可局部感知、可反思的交互式求解过程**。它主要解决以下问题：

1. **上下文窗口与视频长度不匹配**：长视频可能持续几十分钟、数小时甚至多天，直接把均匀采样帧、字幕和音频全部塞进 MLLM 会受到 token、帧数和算力限制。Agent 路线用规划、检索、工具调用和分段访问，只读取与问题相关的片段。
2. **长视频信息密度低、冗余高**：多数帧与问题无关。Agent 通过 query-adaptive sampling、temporal grounding、tree search、curiosity/self-exploration 等方式，减少无效帧访问。
3. **时间定位与因果/顺序推理困难**：许多问题需要找到关键时刻、比较前后事件或跨片段多跳推理。Agent 将“先定位，再观察，再推理”显式拆开，改善 temporal grounding 和可解释性。
4. **细粒度视觉细节容易在压缩摘要中丢失**：单纯 caption/RAG/摘要会漏掉物体状态、动作细节、空间关系。Agent 借助 VQA、object memory、visual search 等工具在需要时回看局部片段。
5. **长程记忆与全局一致性不足**：Agent 架构常引入结构化记忆、事件图、实体场景图、层级索引或 episodic memory，用于保存事件、人物、地点、物体和关系，支撑长期依赖与多跳查询。
6. **成本、速度与准确率之间的权衡**：Agent 不是无脑增加模型能力，而是通过“少看但看对”的策略，用更少帧/片段达到或接近 SOTA，并让推理轨迹更可审计。

## 2. 背景：为什么 long video understanding 需要 Agent

长视频理解相比短视频 VQA 的难点在于：

- **输入序列极长**：视频帧、音频、字幕、ASR、OCR、镜头切分和对象轨迹共同构成超长多模态序列。
- **关键信息稀疏**：答案可能只依赖几秒钟，但模型不知道在哪里。
- **问题依赖任务目标**：同一个视频，针对不同问题需要关注不同时间段、人物或物体。
- **多模态互补**：字幕可能告诉“说了什么”，画面告诉“做了什么”，音频可提供环境和说话者线索。
- **推理链长**：很多问题需要事件排序、状态变化、人物意图、跨场景引用和因果关系。

因此，近两年的 Agent 路线通常把系统设计成：

```text
用户问题
  -> Planner / Master Agent 分解问题、选择工具
  -> 检索/定位工具找到候选片段
  -> VLM/VQA/ASR/OCR/对象追踪等工具抽取局部证据
  -> 记忆模块或图结构保存中间观察
  -> Agent 反思是否证据充分，必要时继续探索
  -> 汇总证据并回答
```

## 3. 代表性工作与它们试图解决的问题

### 3.1 VideoAgent：用 LLM 作为中心 Agent 进行交互式长视频 QA

Stanford 的 **VideoAgent: Long-form Video Understanding with Large Language Model as Agent**（ECCV 2024）强调，人类理解长视频并不是平均看所有帧，而是围绕问题迭代定位和收集关键证据。该方法让 LLM 作为中心 Agent，调用视觉-语言基础模型工具，把视觉信息翻译、检索并汇总；论文报告在 EgoSchema 和 NExT-QA 上分别以平均约 8.4/8.2 帧取得较强 zero-shot 表现。来源：[arXiv:2403.10517](https://arxiv.org/abs/2403.10517)、[ECCV PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10325.pdf)。

**解决的问题**：

- 不再依赖“处理超长视觉上下文”的单体模型能力，而是用 Agent 规划与工具调用降低输入规模。
- 将长视频 QA 变成迭代的信息收集过程，显式寻找关键帧/片段。
- 提升效率：只访问少量关键帧，减少冗余采样。

### 3.2 Memory-augmented VideoAgent：结构化记忆 + 工具交互

另一篇 ECCV 2024 **VideoAgent: A Memory-augmented Multimodal Agent for Video Understanding** 提出先构建统一结构化记忆，保存时间事件描述和 object-centric tracking states；推理阶段让 LLM 通过视频片段定位、对象记忆查询和视觉基础模型等工具与记忆交互。论文称在 NExT-QA 与 EgoSchema 上相对基线有明显提升。来源：[arXiv:2403.11481](https://arxiv.org/abs/2403.11481)、[项目页](https://videoagent.github.io/)、[GitHub](https://github.com/YueFan1014/VideoAgent)。

**解决的问题**：

- 长视频中的对象、人物和事件跨片段出现，单次摘要难以保持一致。
- 结构化记忆让 Agent 可以按时间、对象或事件查询，而不是只依赖原始帧序列。
- 适合处理“某个物体什么时候出现/状态如何变化/与谁交互”这类对象中心问题。

### 3.3 Adaptive Video Understanding Agent：动态帧采样与自反思

**Adaptive Video Understanding Agent**（2024）将 LLM 的工具调用能力用于 query-adaptive frame sampling，并用 self-reflective verbal reinforcement 改善推理。来源：[arXiv:2410.20252](https://arxiv.org/abs/2410.20252)。

**解决的问题**：

- 固定间隔采样容易采到大量无关帧，错过关键瞬间。
- 不同问题需要不同证据，动态采样可按问题选择帧。
- 自反思机制用于判断当前证据是否充分、是否需要继续访问视频。

### 3.4 VCA：好奇心驱动的自探索视频 Agent

**VCA: Video Curious Agent for Long Video Understanding**（ICCV 2025）认为长视频具有低信息密度和复杂时间结构，直接采样大量帧或调用复杂外部工具成本高。VCA 使用 tree-search 结构探索视频片段，并通过 VLM 自生成的 intrinsic reward 引导探索。来源：[arXiv:2412.10471](https://arxiv.org/abs/2412.10471)、[ICCV 2025 PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Yang_VCA_Video_Curious_Agent_for_Long_Video_Understanding_ICCV_2025_paper.pdf)。

**解决的问题**：

- 在没有外部 reward/人工反馈的情况下，Agent 需要知道“下一步看哪里”。
- Tree search 让探索从粗到细，避免全视频密集扫描。
- 好奇心奖励让系统优先访问信息量高、对理解有帮助的片段。

### 3.5 VideoDeepResearch / VideoExplorer：把长视频理解做成“深度研究式”工具使用

2025 年的 **VideoDeepResearch / VideoExplorer** 类工作提出 agentic tool using / thinking with video：Agent 迭代生成子问题、定位相关时刻、执行面向任务的可扩展感知，逐步收集证据并最终回答。来源：[arXiv HTML: VideoDeepResearch / VideoExplorer](https://arxiv.org/html/2506.10821v4)。

**解决的问题**：

- 复杂问题通常不能一次检索命中，需要多轮子问题和证据补全。
- 将 planning、temporal grounding 和 scalable perception 交织到同一循环中，提高可解释性。
- 相比静态 RAG，Agent 能根据中间证据改变下一步搜索策略。

### 3.6 GraphVideoAgent / EGAgent：图结构支撑组合式、多跳、跨模态推理

**GraphVideoAgent**（2025）用图式对象跟踪和 LLM 能力解决长视频关键时刻识别与时间关系建模不足的问题。来源：[arXiv HTML: Understanding Long Videos via LLM-Powered Entity Relation Graphs](https://arxiv.org/html/2501.15953v1)。

**EGAgent: Agentic Very Long Video Understanding**（2026）面向更长的 egocentric/longitudinal video stream，使用 entity scene graph 表示人物、地点、物体及其随时间变化的关系，并让 planning agent 调用 visual search、audio transcript search、entity graph search 等工具进行多跳跨模态推理。来源：[arXiv:2601.18157](https://arxiv.org/abs/2601.18157)、[GitHub](https://github.com/facebookresearch/egagent)。

**解决的问题**：

- 仅用文本摘要或向量检索难以回答组合式问题，例如“某人第一次把物体放在哪里，之后谁拿走了”。
- 图结构能显式表示实体、关系和时间，支持结构化搜索与多跳推理。
- 对多天/多周级别视频，图和索引比长上下文更可扩展。

### 3.7 LongVideoAgent：多智能体协作解决小时级视频 QA

**LongVideoAgent: Multi-Agent Reasoning with Long Videos**（2025/2026）提出 Master Agent 协调 Grounding Agent 和 Vision Agent：Grounding Agent 定位与问题相关的片段，Vision Agent 抽取目标视觉观察，Master Agent 规划和整合；开放模型版本还用 GRPO 强化学习鼓励准确、简洁和高效协作。来源：[arXiv:2512.20618](https://arxiv.org/abs/2512.20618)、[项目页](https://longvideoagent.github.io/)、[GitHub](https://github.com/longvideoagent/LongVideoAgent)。

**解决的问题**：

- 单 Agent 同时负责规划、定位、视觉抽取和最终推理，能力边界不清，容易出错。
- 多 Agent 分工让 temporal grounding 与 fine-grained visual perception 更专业化。
- 通过 step limit 和强化学习控制协作成本，避免工具调用失控。

### 3.8 GCAgent / HAVEN：全局上下文、层级索引与 episodic memory

**GCAgent**（2025）提出 schematic and narrative episodic memory，把事件及其因果/时间关系建模为简洁组织化上下文，并在 perception-action-reflection 循环中检索相关记忆。来源：[arXiv:2511.12027](https://arxiv.org/abs/2511.12027)。

**HAVEN**（2026）强调长视频中 naïve chunking + RAG 会导致信息碎片化和全局一致性缺失，因此结合 audiovisual entity cohesion、hierarchical video indexing 和 agentic search。来源：[arXiv HTML: HAVEN](https://arxiv.org/html/2601.13719v1)。

**解决的问题**：

- 视频切块后，跨块实体一致性和事件连续性容易丢失。
- 层级索引和 episodic memory 有助于从全局到局部检索，兼顾粗粒度故事线和细粒度证据。
- 适合需要全局剧情理解、因果链和人物关系演化的问题。

## 4. Agent 技术路线通常对应的问题类型

| 问题类别 | 传统痛点 | Agent 方案 | 典型组件 |
| --- | --- | --- | --- |
| 超长上下文 | 帧/字幕/token 超限 | 分段访问、工具调用、按需检索 | Planner、retriever、segment locator |
| 低信息密度 | 均匀采样浪费算力 | 动态采样、tree search、好奇心探索 | query-adaptive sampler、VCA |
| 关键时刻定位 | 只知道答案可能在视频某处 | temporal grounding，先定位后感知 | Grounding Agent、timestamp search |
| 细粒度视觉证据 | 摘要丢失动作/物体状态 | 局部 VQA、object query、visual search | VLM/VQA tool、object memory |
| 长程依赖 | 跨片段关系难维护 | 结构化记忆、episodic memory | memory manager、event memory |
| 多跳组合推理 | RAG 命中单片段但无法组合 | 子问题分解、图搜索、反思循环 | LLM planner、entity graph search |
| 多模态互补 | 字幕/画面/音频割裂 | 跨模态工具与统一证据池 | ASR/OCR/audio/visual tools |
| 可解释性 | 黑盒端到端难审计 | 显式行动轨迹和证据链 | action-observation traces |
| 成本控制 | 大模型密集处理昂贵 | step budget、少量关键帧、RL 控制 | tool budget、GRPO/feedback |

## 5. 常见系统架构模式

### 5.1 Planner + Tools

这是最基本模式：LLM 作为 Planner，根据问题选择工具，例如视频检索、帧抽取、VQA、字幕搜索、OCR、对象检测、音频检索等。

**适用**：问题目标明确，但相关片段未知。  
**风险**：工具选择错误会导致后续推理偏离；需要良好的工具 schema 和观察格式。

### 5.2 Memory-first Agent

先离线或半离线构建视频记忆：事件摘要、对象轨迹、人物关系、时间戳、字幕索引等；在线阶段 Agent 查询记忆并在必要时回看视频。

**适用**：同一长视频会被多次查询，或视频很长、预处理成本可接受。  
**风险**：记忆构建阶段的信息遗漏会成为上限；需要支持从记忆回溯到原始证据。

### 5.3 Search / Exploration Agent

Agent 不预设均匀采样，而是以树搜索、层级索引或迭代检索逐步缩小范围，从粗片段到细片段定位关键时刻。

**适用**：信息稀疏、关键时刻短的问题。  
**风险**：探索策略可能陷入局部最优；需要停止条件和置信度判断。

### 5.4 Graph-augmented Agent

将视频表示为实体、关系、事件和时间边组成的图，Agent 通过图查询和视觉/音频搜索进行多跳推理。

**适用**：人物/物体长期出现、关系变化、因果链和组合问题。  
**风险**：图构建成本高，实体消歧、关系抽取和时间对齐误差会传播。

### 5.5 Multi-Agent

将规划、定位、视觉观察、字幕理解、验证等职责拆分给不同 Agent，由 Master Agent 协调。

**适用**：小时级视频、复杂 QA、需要多种工具专业化协作。  
**风险**：通信成本高，Agent 间可能重复工作或冲突；需要 step budget、角色边界和训练/约束机制。

## 6. 对研发落地的启示

如果要在业务中做 long video understanding，Agent 路线的价值通常体现在以下决策上：

1. **先明确查询分布**：如果大多数问题是检索关键片段，优先做 temporal grounding + local VQA；如果是全局总结，优先做层级摘要/记忆。
2. **建立可回溯证据链**：每个答案都应保存时间戳、工具调用、局部观察和引用帧，避免只输出无来源结论。
3. **不要只做纯文本摘要 RAG**：字幕和 caption 很有用，但对动作、物体状态、空间关系问题不够，应保留回看原视频的 VQA/视觉搜索工具。
4. **记忆要结构化**：至少包含时间、实体、事件、地点、对象状态；更复杂场景可上 entity/event graph。
5. **从单 Agent 到多 Agent 渐进演化**：初期用 Planner + tools 即可；当定位、感知、推理互相干扰明显时，再拆 Grounding Agent、Vision Agent、Verifier Agent。
6. **控制工具预算**：Agent 需要 step limit、最大帧数、最大片段数、缓存和早停机制，否则成本不可控。
7. **评估要覆盖效率指标**：除准确率外，记录访问帧数、调用次数、平均延迟、证据命中率和时间定位误差。

## 7. 未来趋势判断

1. **从“长上下文 MLLM”转向“长上下文 + Agentic retrieval”混合**：长上下文模型能提升粗理解，但关键证据仍需要可控检索和局部高分辨率感知。
2. **结构化记忆会成为标配**：event memory、object memory、entity scene graph、hierarchical index 会逐渐替代单层 caption 向量库。
3. **多 Agent 会用于复杂任务，但需要训练和约束**：LongVideoAgent 这类方法显示，多 Agent 分工有效，但必须解决协作成本和稳定性。
4. **视频 Agent 会更强调可解释与可验证**：业务场景需要给出时间戳证据，而不是只给自然语言答案。
5. **从 QA 扩展到主动视频分析任务**：例如自动剪辑、异常检测、会议/课程知识库、个人可穿戴记忆、影视剧情检索等。

## 8. 参考资料

- Wang et al., **VideoAgent: Long-form Video Understanding with Large Language Model as Agent**, ECCV 2024. [arXiv](https://arxiv.org/abs/2403.10517), [PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10325.pdf)
- Fan et al., **VideoAgent: A Memory-augmented Multimodal Agent for Video Understanding**, ECCV 2024. [arXiv](https://arxiv.org/abs/2403.11481), [Project](https://videoagent.github.io/), [GitHub](https://github.com/YueFan1014/VideoAgent)
- Jeoung et al., **Adaptive Video Understanding Agent: Enhancing efficiency with dynamic frame sampling and feedback-driven reasoning**, 2024. [arXiv](https://arxiv.org/abs/2410.20252)
- Yang et al., **VCA: Video Curious Agent for Long Video Understanding**, ICCV 2025. [arXiv](https://arxiv.org/abs/2412.10471), [PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Yang_VCA_Video_Curious_Agent_for_Long_Video_Understanding_ICCV_2025_paper.pdf)
- **VideoDeepResearch / VideoExplorer: Think With Videos For Agentic Long-Video Understanding**, 2025. [arXiv HTML](https://arxiv.org/html/2506.10821v4)
- **Understanding Long Videos via LLM-Powered Entity Relation Graphs / GraphVideoAgent**, 2025. [arXiv HTML](https://arxiv.org/html/2501.15953v1)
- Liu et al., **LongVideoAgent: Multi-Agent Reasoning with Long Videos**, 2025/2026. [arXiv](https://arxiv.org/abs/2512.20618), [Project](https://longvideoagent.github.io/), [GitHub](https://github.com/longvideoagent/LongVideoAgent)
- **EGAgent: Agentic Very Long Video Understanding**, 2026. [arXiv](https://arxiv.org/abs/2601.18157), [GitHub](https://github.com/facebookresearch/egagent)
- Yeo et al., **GCAgent: Long-Video Understanding via Schematic and Narrative Episodic Memory**, 2025. [arXiv](https://arxiv.org/abs/2511.12027)
- **HAVEN: Hierarchical Long Video Understanding with Audiovisual Entity Cohesion**, 2026. [arXiv HTML](https://arxiv.org/html/2601.13719v1)
