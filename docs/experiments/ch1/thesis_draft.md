# 第一章 引言

本章首先介绍知识图谱增强大语言模型多跳问答的研究背景和现实意义，并结合实际应用场景指出当前大语言模型面临的事实性与忠实性幻觉困境；然后系统综述传统知识图谱多跳问答、大语言模型图谱增强问答、推理忠实性以及神经—符号协同等领域的国内外研究现状；在此基础上，深入剖析当前技术面临的核心科学问题，引出本文的研究内容、技术框架与创新点；最后对全文的组织结构进行介绍。

## 1.1 研究背景及意义

随着移动互联网、物联网与大数据技术的飞速发展，人类社会沉淀的信息量呈现爆炸式增长。视频、文本以及结构化网络等海量、异构且动态演进的多源数据，已成为现代智能系统的核心知识源。在开放域知识问答中，人们对于智能系统的需求早已不满足于单条事实的简单查询，而是迫切期望系统能够理解复杂意图，从海量知识中推导出跨越多个实体与因果关系的深度结论。以智能医疗诊断、法律法规咨询、金融风险风控以及企业智能知识中台为代表的高价值业务场景，对问答系统的答案准确性与推理可解释性提出了近乎严苛的标准。

知识图谱（Knowledge Graph, KG）以结构化三元组 $(h, r, t)$ 的形式形式化表征物理世界的客观概念、实体及其关联，构成了高置信、可验证的权威外部知识库。然而，现实场景中的复杂咨询极少能通过单条三元组直接匹配解答，而必须沿知识图谱的拓扑关系连续转移多个推理步骤、跨越多个中间实体节点才能最终到达目标答案，这类问题被称为多跳知识图谱问答（Multi-hop KGQA）。多跳问答面临着多重本质挑战：首先是**证据检索空间的组合爆炸**，随着推理跳数增加，局部子图内的连通路径以指数级迅速膨胀，如何精准剪除无关分支并检索出覆盖完备且互补的有效路径成为首要瓶颈；其次是**多跳逻辑推理的连续因果依赖**，中间任一环节产生语义偏离将导致整条推理链全盘崩溃；最后是**复杂约束与多样化答案形态**，问题常涉及多实体答案集合、属性交集乃至数值比较约束，极大增加了推理难度。

近年来，以 GPT-4、LLaMA 系列以及 Qwen 为代表的大语言模型（Large Language Model, LLM）通过在海量语料上的自回归预训练，展现出了前所未有的通用语义理解与交互生成能力。然而，直接利用大语言模型解决多跳事实问答，往往面临两大学术界与工业界公认的“双重困境”：
1. **事实性幻觉（Factuality Hallucination）**：大模型的知识隐式编码于千亿级参数权重中，缺乏外部显式事实锚定，在面对特定领域或细粒度事实时极易出现事实不一致或无中生有的事实捏造。例如，询问模型“第一个在月球上行走的人是谁”，模型可能会言之凿凿地回复“查尔斯·林德伯格于 1951 年在月球先驱任务中登月”，而客观真实历史是尼尔·阿姆斯特朗于 1969 年完成登月。这种看似合乎语法但违背客观真实的幻觉在严肃场景中是致命的。
2. **忠实性幻觉（Faithfulness Hallucination）**：大语言模型在多步长链推理中极易因注意力衰减或长上下文位置偏置导致逻辑断裂，使得输出内容与用户指令、给定上下文或前序推导发生脱节。例如，在要求模型严格依据特定参考文档提取信息时，模型常常脱离输入事实，盲目依据自身内部参数化记忆进行推导，甚至生成与输入证据相悖的虚假因果解释。

针对上述瓶颈，将知识图谱的客观事实严密性与大语言模型的强大语义表达力深度融合，构建“图模互补”的新范式，已成为当前知识问答领域的核心研究方向。然而，现有的知识图谱增强方法大多局限于浅层特征拼接或单次文本检索，难以充分挖掘图谱的拓扑语义，导致**知识覆盖盲区**（如问题询问“姚明的女儿是谁”，图谱中若不存在直接关系，必须通过“姚明—配偶—叶莉”与“叶莉—女儿—姚沁蕾”挖掘隐式多跳路径）与**推理路径僵化**（如“苹果”一词兼具科技公司、水果与电影等多重语义，依赖静态模板极易导致路径偏离）。

深入开展知识图谱增强大语言模型多跳问答算法研究，具备突出的理论探索价值与现实应用意义：在理论层面，有助于深入揭示可微图推理得分向离散符号路径的转化机制，探索大模型对抗长上下文位置偏置的对齐规律，构建神经感知与符号执行双向互促的协同推理范式；在应用层面，能够为智能知识中台、复杂装备故障辅助诊断、政务法律辅助等提供高准确率、高忠实度且有据可查的落地技术支撑。

## 1.2 国内外研究现状

围绕如何实现精准、透明且鲁棒的多跳事实推理，国内外学者开展了广泛而深入的研究。本节以大语言模型的兴起为关键节点，系统综述传统知识图谱多跳推理、大语言模型图谱增强问答、以及知识推理忠实性与神经—符号协同等三大领域的研究现状与演进脉络。

### 1.2.1 传统知识图谱多跳推理技术

在引入大语言模型之前，基于知识图谱的多跳问答算法主要沿着符号逻辑与神经网络两条主线演进，形成了三种代表性技术路线：

（1）**基于语义解析的方法**：该路线将自然语言问题转化为图谱可执行的离散查询语句（如 SPARQL）或逻辑表达式。早期代表工作如 Yih 等人[7]提出的 STAGG 模型，将语义解析表述为查询图生成问题，通过识别主题实体并分阶段向外扩展关系与属性约束；Lan 等人[2]进一步在多跳路径搜索中引入集束搜索与状态剪枝，以缓解搜索空间随跳数增加而急剧上升的难题。语义解析方法具有因果推理透明、结果确定且可解释性强的优点；然而，该类方法对非规范表达极其脆弱，容错空间低，极易在复杂语义或图谱存在缺失时解析失败。其典型流程如图 1-1 所示。

![图1-1 语义解析类方法的典型流程](images/fig1-1-sp.drawio.svg)

<p align="center">图1-1　语义解析类方法的典型流程</p>

（2）**基于信息检索与图神经网络的方法**：该路线根据问题中的主题词在图谱中提取局部候选子图，并利用神经网络对实体与关系进行表征打分。早期工作如 Dong 等人[8]采用多列卷积神经网络联合编码实体路径与上下文；随后，EmbedKGQA[9]、ReaRev[10] 与 UniKGQA[11] 引入知识表示学习（KRL）与图神经网络（GNN）的消息传递机制，通过在子图拓扑上有向迭代传播实体匹配信息更新状态分布。此类方法对图谱缺失与噪声具有较好的鲁棒性，但其中间推理过程始终被高度封装在稠密连续向量中，呈黑盒状态，难以提供由明确事实构成的离散证据链。其典型流程如图 1-2 所示。

![图1-2 信息检索类方法的典型流程](images/fig1-2-ir.drawio.svg)

<p align="center">图1-2　信息检索类方法的典型流程</p>

（3）**基于路径与可微图推理的方法**：该路线旨在从知识图谱中显式探索关系跳变路径。早期的强化学习模型通过智能体在图上游走探索路径，但存在奖励稀疏与训练方差大的缺陷；Shi 等人[12]提出的 TransferNet 创造性地通过矩阵乘法将离散的路径跳转松弛为连续的实体激活向量传播，实现了文本注意力驱动的可微多跳推理。TransferNet 兼具端到端可训练性与单步透明性，但其原生输出是实体节点上的连续概率分布，未能显式输出由实体和关系序列构成的离散可读路径，导致其宝贵的逐跳推理信号难以直接被外部下游系统调用。其典型流程如图 1-3 所示。

![图1-3 基于路径的方法的典型流程](images/fig1-3-path.drawio.svg)

<p align="center">图1-3　基于路径的方法的典型流程</p>

### 1.2.2 大语言模型知识图谱增强问答

随着以自回归为核心的大语言模型在通用自然语言处理任务上取得突破，将检索增强生成（RAG）拓展至结构化图谱领域的 Graph-RAG 技术成为研究热点：

（1）**交互式图探索与先规划后检索范式**：以 Think-on-Graph (ToG)[14] 为代表的工作将大语言模型作为智能体，在每一跳向大模型展示当前候选关系与节点，由大模型交互式决策下一步探索分支。该方法推理灵活，但每推进一步均需发起 API 调用，带来了极大的财务成本与推理时延。与之相对，Reasoning-on-Graphs (RoG)[15] 提出了“先规划后检索”框架，利用大语言模型预先生成高层抽象关系路径规划，再在图谱中进行路径实例化。然而，RoG 极度依赖对大模型的全量参数微调以建立对关系模式的先验记忆，训练成本高昂，且难以泛化到未登录的关系组合。

（2）**图神经检索与大语言模型协同范式**：以 GNN-RAG[16] 为代表的方法首先利用轻量级图神经网络筛选高置信度的候选答案节点，随后提取主题实体至候选节点之间的拓扑最短路径，将路径序列化为文本作为证据增强大模型。然而，该类方法提取的路径完全依赖拓扑最短距离假设，忽略了多跳推理逐跳语义转移的因果性，容易陷入无意义的图拓扑最短捷径。

（3）**证据检索与生成推理的解耦评估趋势**：近年来多篇综述与系统性研究[17-20]深刻指出，在评测知识图谱增强大模型的问答能力时，必须严格解耦“证据检索质量”与“模型生成质量”。若不单独衡量路径检索的覆盖率与信息冗余度，系统评测往往无法区分下游答题失败究竟源于外部检索未覆盖，还是源于语言模型未有效利用证据。

### 1.2.3 知识推理忠实性与神经—符号协同

当结构化候选路径作为上下文输入注入大语言模型后，模型能否忠实依据事实进行因果归因并应对复杂环境，引发了学术界对推理忠实性与神经—符号协同的深度探索：

（1）**上下文位置偏置与事实外推幻觉**：Liu 等人[21]深入揭示了大语言模型在长上下文处理中存在的“中间迷失”（Lost in the Middle）现象——模型对输入两端（首部与尾部）的信息高度敏感，而极易忽略处于上下文中间区域的关键证据。在候选路径数量较多时，模型表现出严重的“首位偏好”捷径学习偏置。同时，未经适配的模型在遇到检索证据不足或干扰噪声时，倾向于盲目调用自身参数化记忆生成路径之外的实体，造成严重的脱水幻觉。

（2）**证据引用归因与忠实性微调困境**：归因问答（Attributed QA）[22]要求模型在给出答案的同时明确标注文中引用的支撑证据编号。然而研究表明，通用大模型生成的自然语言解释与真实决策存在严重脱节（Unfaithful Explanations）[23]。要引导模型建立真正的因果归因，必须对模型施加严格的指令微调；但在多跳问答基准中，训练集普遍仅提供“问题—答案”对，严重缺乏中间多跳因果推理过程的标注，构建高保真的微调监督信号成为横亘在前的巨大障碍。

（3）**复杂题型挑战与神经—符号协同决策机制**：在迈向现实复杂多跳问答（如 ComplexWebQuestions）时，问答系统面临三大系统性瓶颈：一是局部子图抽取深度受限导致的大量深层答案拓扑不可达；二是离散数值比较与时间约束下大模型概率生成的代数计算幻觉[24]；三是有限输入预算下多实体枚举答案的召回不完备。认知科学中的“双系统理论”为解决上述困境提供了指引：将大语言模型的泛化语义理解（System 1 直觉系统）与确定性离散符号求解器、动态知识图谱扩展机制（System 2 审慎系统）深度协同，结合选择性分类理论中的最优拒绝决策机制[25,26]，在模型证据不足时主动拒答并触发符号或子图级联修复，成为突破复杂多跳问答性能天花板的前沿发展方向。

综上所述，当前知识图谱增强大语言模型多跳问答研究面临着三个层层递进的核心科学挑战：**证据检索层面如何实现高相关与抗同质化冗余的多样化路径召回（找不全）**；**指令微调层面如何在缺乏过程监督时消除位置偏置与幻觉并实现可信拒答（用不好）**；**复杂推理层面如何突破拓扑不可达、数值计算幻觉与多实体截断的系统天花板（算不对、跨不过、采不齐）**。本文后续章节正是围绕上述挑战展开针对性的深入研究。

## 1.3 论文研究内容

针对上述三个层层递进的核心科学问题，本文构建了面向复杂知识图谱问答的完整推理技术体系，技术框架与论文结构如图 1-4 所示。本文的主要研究内容如下：

![图1-4 本文研究内容与论文结构](images/fig1-4-research-framework.drawio.svg)

<p align="center">图1-4　本文研究内容与论文结构</p>

（1）**针对候选路径检索阶段组合爆炸与高分同质化关系垄断导致召回受限的问题，提出基于模型推理得分引导的多样化路径检索方法（第三章，RSDPR）**。
该方法以可微图推理模型 TransferNet 为推理骨干，深入解析其在单步前向传播中的关系注意力分布、实体转移状态以及全局预测置信度，构建了逐跳因果转移评分与全局路径评价方程，通过束搜索自适应生成与图推理因果过程高度契合的候选路径池；在此基础上，设计带位置信息的符号化关系集合，提出具有尺度不变性的自适应关系冗余抑制策略，随路径相关性得分自适应缩放惩罚强度，打破了单一高分关系对检索预算的垄断，在有限候选数量下显著提升了拓扑结构互补的候选路径覆盖率。

（2）**针对大语言模型在利用图谱证据时存在的位置偏置、虚假解释与路径外实体幻觉问题，提出面向知识图谱问答的路径忠实指令微调方法（第四章，PFIT）**。
该方法设计基于启发式答案匹配的弱监督训练数据自动构造策略，在无人工中间标注的前提下，利用底层图谱拓扑自动将候选路径解耦划分为正向支持路径与负向干扰路径，并显式构造高质量的无解拒答负样本；引入候选路径序列随机置换与全量负向干扰路径保留的双重抗偏置机制，彻底瓦解模型对检索靠前位置的注意力捷径；基于 QLoRA 范式实施参数高效微调，训练模型联合生成“支持路径引用编号—目标答案实体”，实现了路径外实体率（OPER）降为 0.00% 的绝对忠实推理与高精度的主动显式拒答能力。

（3）**针对复杂问答中深层拓扑不可达、数值比较计算幻觉与多实体枚举完备性受限的问题，提出面向复杂知识图谱问答的神经—符号协同推理框架（第五章，NSCR）**。
该方法以第四章微调模型的有效初答与拒答状态为双重决策探针，构建包含“初答安全保护—题型分类路由—拒答级联挽救”的多层次动态调度中枢；面向数值比较与交集约束，提出无监督双塔语义检索对齐与确定性符号求解机制，将问句精确映射为代数算子并硬掩码绑定图谱属性，在离散符号层执行严格的代数极值排序与区间过滤，彻底根除数值计算幻觉；面向深层拓扑不可达样本，以拒答信号为门控触发局部紧凑子图动态重检索（DeepRescuer），有效跨越拓扑断裂鸿沟；面向多实体枚举样本，逆向解析胜出路径主干关系实施同构拓扑遍历展开与相对分差剪枝，在不增加输入长度的前提下大幅提升多答案的召回完备性。

综上所述，本文的三项研究工作紧扣核心技术链条，形成了**“检索证据找得全（第三章） $\to$ 大模型证据用得好（第四章） $\to$ 复杂推理算得准与跨得过（第五章）”**的层层递进、逻辑闭环的技术体系，为知识图谱增强大模型在复杂现实场景中的高可信应用提供了系统性解决方案。

本文的主要学术创新点归纳如下：
1. **提出模型推理得分联合引导与自适应尺度不变冗余抑制的多样化路径检索机制**。突破了传统方法依赖高频大模型交互或退化为拓扑最短连通路径的假设局限，首次将骨干可微图推理模型的逐跳隐式状态转移与全局置信分布转化为显式路径评分，结合具有尺度不变性的自适应关系冗余抑制，在有限上下文预算下达成了候选路径高相关性与拓扑互补性的统一。
2. **提出双重抗偏置与弱监督拒答构造的路径忠实指令微调方法**。突破了多跳因果推理中间过程监督标注匮乏的瓶颈，提出基于启发式匹配的弱监督正负路径自动化划分与无解拒答构造机制；通过序列随机置换与负样本对比，消除了大模型在长上下文下的注意力位置偏置，在消费级硬件微调下实现了路径外实体率 0.00% 的绝对忠实推理与可靠拒答。
3. **提出解耦复杂题型约束与动态图扩展的神经—符号协同推理框架**。打破了静态单次“检索—生成”范式的能力天花板，构建了融合题型路由、确定性离散代数求解、拒答引导紧凑子图扩展以及主干同构展开的神经—符号双向闭环系统，在复杂基准上实现了极高救回误改比与全题型性能的大幅突破。

## 1.4 论文组织结构

本文共分为六章，各章节的具体内容概述如下：

- **第一章：引言**。阐明知识图谱增强大语言模型多跳问答的研究背景与现实意义，剖析大模型在复杂问答中的幻觉困境与图谱利用瓶颈；系统综述传统知识图谱问答、大语言模型图谱增强、推理忠实性与神经—符号协同的国内外研究现状；深入剖析核心科学挑战，阐述本文的主要研究内容、技术框架、核心创新点以及全文组织结构。
- **第二章：相关理论基础**。系统梳理支撑全文方法的数学与算法基石，包括多跳知识图谱问答任务形式化定义（分散式、组合式与推断式推理分类）、基于神经跳跃的图谱推理模型 TransferNet 原理、最大边际相关性（MMR）多样化排序理论、因果大语言模型自回归生成机理与 QLoRA 参数高效微调原理、神经—符号协同推理与选择性决策理论，并系统介绍本文实验所采用的公共基准数据集与综合评价准则。
- **第三章：基于模型推理得分引导的多样化路径检索方法研究**。详细介绍 RSDPR 检索算法的设计与实现，包括逐跳对数转移评分、全局得分归一化、尺度不变自适应关系冗余抑制以及束搜索候选生成算法；在 WebQSP 基准上进行消融实验与参数敏感性分析，验证该方法在提升路径覆盖率与下游问答准确率上的显著有效性。
- **第四章：面向知识图谱问答的路径忠实指令微调方法研究**。详细阐述 PFIT 微调方法，包括基于启发式答案匹配的弱监督数据集自动构建、训练期拓扑置换与干扰负样本保留的双重抗偏置机制、基于 QLoRA 的轻量化联合微调；通过跨模型架构对比、输出格式消融、置换鲁棒性验证以及引用因果干预实验，验证模型绝对的忠实推理与主动拒答能力。
- **第五章：面向复杂知识图谱问答的神经—符号协同推理框架**。详细阐述 NSCR 协同框架的设计原理，包括多层次动态路由调度中枢、确定性离散符号求解机制（解构对齐、代数比较、属性交集事实富化与逆向拓扑救援）、拒答引导紧凑子图扩展以及主干同构展开补全机制；在 ComplexWebQuestions 基准上开展全题型系统评测、消融实验与深度误差案例分析，验证其突破深层不可达与计算盲区的系统性突破。
- **第六章：总结与展望**。全面总结本文取得的主要研究成果与核心学术结论，客观指出当前方法存在的局限性，并对未来知识图谱与大模型深度协同推理的发展方向进行展望。

---

**参考文献**

[1] 杜会芳, 王昊奋, 史英慧, 等. 知识图谱多跳问答推理研究进展、挑战与展望[J]. 大数据, 2021, 7(3): 60-79.  
[2] 陈子睿, 王鑫, 王林, 等. 开放领域知识图谱问答研究综述[J]. 计算机科学与探索, 2021, 15(10): 1843-1869.  
[3] 黄勃, 吴申奥, 王文广, 等. 图模互补：知识图谱与大模型融合综述[J]. 武汉大学学报(理学版), 2024, 70(4): 397-412.  
[4] 舒文韬, 李睿潇, 孙天祥, 等. 大型语言模型：原理、实现与发展[J]. 计算机研究与发展, 2024, 61(2): 351-361.  
[5] 刘知远, 孙茂松, 林衍凯, 等. 知识表示学习研究进展[J]. 计算机研究与发展, 2016, 53(2): 247-261.  
[6] 刘泽垣, 王鹏江, 宋晓斌, 等. 大语言模型的幻觉问题研究综述[J]. 软件学报, 2025, 36(3): 1152-1185.  
[7] YIH W, CHANG M W, HE X, et al. Semantic parsing via staged query graph generation: question answering with knowledge base[C]//Proceedings of the 53rd Annual Meeting of the Association for Computational Linguistics and the 7th International Joint Conference on Natural Language Processing (Volume 1: Long Papers). Stroudsburg, PA: Association for Computational Linguistics, 2015: 1321-1331.  
[8] DONG L, WEI F, ZHOU M, et al. Question answering over Freebase with multi-column convolutional neural networks[C]//Proceedings of the 53rd Annual Meeting of the Association for Computational Linguistics and the 7th International Joint Conference on Natural Language Processing (Volume 1: Long Papers). Stroudsburg, PA: Association for Computational Linguistics, 2015: 260-269.  
[9] SAXENA A, TRIPATHI A, TALUKDAR P. Improving multi-hop question answering over knowledge graphs using knowledge base embeddings[C]//Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics. Stroudsburg, PA: Association for Computational Linguistics, 2020: 4498-4507.  
[10] MAVROMATIS C, KARYPIS G. ReaRev: adaptive reasoning for question answering over knowledge graphs[C]//Findings of the Association for Computational Linguistics: EMNLP 2022. Stroudsburg, PA: Association for Computational Linguistics, 2022: 2447-2458.  
[11] JIANG J, ZHOU K, ZHAO W X, et al. UniKGQA: unified retrieval and reasoning for solving multi-hop question answering over knowledge graph[C]//Proceedings of the 11th International Conference on Learning Representations (ICLR). 2023.  
[12] SHI J, CAO S, HOU L, et al. TransferNet: an effective and transparent framework for multi-hop question answering over relation graph[C]//Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing. Stroudsburg, PA: Association for Computational Linguistics, 2021: 4149-4158.  
[13] LEWIS P, PEREZ E, PIKTUS A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems 33. Red Hook, NY: Curran Associates, 2020: 9459-9474.  
[14] SUN J, XU C, TANG L, et al. Think-on-graph: deep and responsible reasoning of large language model on knowledge graph[C]//Proceedings of the 12th International Conference on Learning Representations (ICLR). 2024.  
[15] LUO L, LI Y F, HAFFARI G, et al. Reasoning on graphs: faithful and interpretable large language model reasoning[C]//Proceedings of the 12th International Conference on Learning Representations (ICLR). 2024.  
[16] MAVROMATIS C, KARYPIS G. GNN-RAG: graph neural retrieval for efficient large language model reasoning on knowledge graphs[C]//Findings of the Association for Computational Linguistics: ACL 2025. Stroudsburg, PA: Association for Computational Linguistics, 2025: 16682-16699.  
[17] MA C, CHEN Y, WU T, et al. Large language models meet knowledge graphs for question answering: synthesis and opportunities[C]//Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP). Stroudsburg, PA: Association for Computational Linguistics, 2025: 1102-1125.  
[18] PAN S, LUO L, WANG Y, et al. Unifying large language models and knowledge graphs: a roadmap[J]. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(7): 3560-3579.  
[19] ZHANG J, HUANG X, LI Z, et al. A survey of graph retrieval-augmented generation for customized large language models[J]. arXiv preprint arXiv:2501.13143, 2025.  
[20] PENG B, LIU C, DING K, et al. Graph retrieval-augmented generation: a survey[J]. arXiv preprint arXiv:2408.08921, 2024.  
[21] LIU N F, LIN K, HEWITT J, et al. Lost in the middle: how language models use long contexts[J]. Transactions of the Association for Computational Linguistics, 2024, 12: 157-173.  
[22] GAO T, YEN H, YU J, et al. Enabling large language models to generate text with citations[C]//Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing. Stroudsburg, PA: Association for Computational Linguistics, 2023: 6465-6488.  
[23] LYU Q, HAVALDAR S, STEIN A, et al. Faithful chain-of-thought reasoning[C]//Proceedings of the 13th International Joint Conference on Natural Language Processing and the 3rd Conference on Asia-Pacific Chapter of the Association for Computational Linguistics (Volume 1: Long Papers). Stroudsburg, PA: Association for Computational Linguistics, 2023: 305-329.  
[24] PAL K, WANG L, JHA S, et al. Large language models know more about numbers than they can say[C]//Findings of the Association for Computational Linguistics: ACL 2024. Stroudsburg, PA: Association for Computational Linguistics, 2024: 11090-11107.  
[25] GEIFMAN Y, EL-YANIV R. Selective classification for deep neural networks[C]//Advances in Neural Information Processing Systems 30. Red Hook, NY: Curran Associates, 2017: 4878-4887.  
[26] CHOW C. On optimum recognition error and reject tradeoff[J]. IEEE Transactions on Information Theory, 1970, 16(1): 41-46.  
[27] DETTMERS T, PAGNONI A, HOLTZMAN A, et al. QLoRA: efficient finetuning of quantized LLMs[C]//Advances in Neural Information Processing Systems 36. Red Hook, NY: Curran Associates, 2023.  
[28] CARBONELL J, GOLDSTEIN J. The use of MMR, diversity-based reranking for reordering documents and producing summaries[C]//Proceedings of the 21st Annual International ACM SIGIR Conference on Research and Development in Information Retrieval. New York: ACM, 1998: 335-336.
