# 第二章 相关理论基础

本文围绕知识图谱增强大语言模型的多跳问答展开研究，所提出的理论体系与算法涵盖知识图谱多跳推理、大语言模型生成与参数高效微调、检索增强与多样性重排、以及神经—符号协同推理等多个技术维度。为了使全文各章节的方法推导与实验分析具备坚实的理论支撑，本章对核心理论基础进行系统梳理：第 2.1 节形式化界定知识图谱与多跳问答任务，提出多跳推理任务类型分类；第 2.2 节介绍知识图谱上的多跳推理方法，深入解析本文第三章所依托的可微图推理骨干模型 TransferNet 的状态传播机理；第 2.3 节介绍信息检索中的最大边际相关性（MMR）重排理论与多样性选择准则；第 2.4 节介绍大语言模型架构、自回归生成原理及第四章所依托的 QLoRA 参数高效微调技术；第 2.5 节系统阐述支撑第五章的神经—符号协同推理、约束代数求解、图拓扑可达性与选择性分类拒答理论；第 2.6 节系统介绍本文实验所采用的公共基准数据集与综合评价准则；第 2.7 节对本章进行小结。

## 2.1 多跳知识图谱问答任务形式化

知识图谱以结构化的符号网络表征客观世界中的事实，是支撑符号推理与认知智能的核心数字基础设施。形式上，一个知识图谱可定义为有向多重关系图：

$$
\mathcal{G} = (\mathcal{V}, \mathcal{R}, \mathcal{E})
\tag{2-1}
$$

其中，$\mathcal{V}$ 表示实体（节点）的集合，总数记为 $N = |\mathcal{V}|$；$\mathcal{R}$ 表示关系（边类型）的集合，总数记为 $M = |\mathcal{R}|$；$\mathcal{E} \subseteq \mathcal{V} \times \mathcal{R} \times \mathcal{V}$ 表示已确立的事实三元组集合。三元组通常记为 $(h, r, t)$，其中 $h \in \mathcal{V}$ 为头实体（Head Entity），$t \in \mathcal{V}$ 为尾实体（Tail Entity），$r \in \mathcal{R}$ 为连接两者的有向语义关系。

在大规模知识图谱中，Freebase 是多跳知识图谱问答研究中最为广泛使用的基准知识库（本文实验所采用的 WebQSP 与 ComplexWebQuestions 均构建于 Freebase 之上）。Freebase 具有鲜明的工程与拓扑组织特征：
1. **全局唯一机器标识符（MID）**：Freebase 内部并不直接以自然语言实体名作为主键，而是采用形如 `m.02mjmr` 的机器标识符（Machine Identifier, MID）唯一索引客观实体，实体显示名称（Label）通过多语言映射表获取。
2. **复合值类型（Compound Value Type, CVT）机制**：在现实世界中，大量事实属于多元复合事件（如“奥巴马在某年与某人在某地结婚”或“某官员在特定任期内担任特定职务”）。Freebase 采用引入中间虚拟 CVT 节点的方法，将多元关系转化为多个二元关系的星形连通。这使得知识图谱中的多跳路径常呈现出“实体 $\to$ CVT $\to$ 实体”的特殊结构，极大地增加了图遍历与路径语义建模的跳数与拓扑复杂度。
3. **关系逆向对称性**：为支持任意方向的语义查询，图谱通常为每条正向关系 $r$ 显式或隐式引入对应的逆关系 $r^{-1}$，三元组 $(h, r, t)$ 等价于 $(t, r^{-1}, h)$。

知识图谱多跳问答（Multi-hop KGQA）要求模型能够通过多步推理整合来自图谱中多个局部信息源的拓扑证据，推导实体间的潜在语义链条，最终给出正确的答案集合。根据任务性质，使用 $\mathcal{Q}$ 表示所有可能问题的集合，$\mathcal{C}$ 表示所有上下文事实的集合，$\mathcal{A}$ 表示所有可能答案的集合。多跳问答的目标是逼近一个映射函数：

$$
f: \mathcal{Q} \times 2^{\mathcal{C}} \to \mathcal{A} \cup \{\mathrm{ABSTAIN}\}
\tag{2-2}
$$

当给定上下文证据不足以支持推导时，函数输出主动拒答符号 $\mathrm{ABSTAIN}$。面对大规模复杂图谱，该任务在工程上通常被解耦为两个核心子阶段：证据信息检索 $g: \mathcal{Q} \times 2^{\mathcal{C}} \to 2^{\mathcal{C}}$ 与阅读推理理解 $h: \mathcal{Q} \times 2^{\mathcal{C}} \to \mathcal{A}$，使得最终预测满足 $a = h(q, g(q, \mathcal{C}))$。

在图拓扑上，给定通过实体链接识别出的主题实体 $e_0 \in \mathcal{V}_0 \subseteq \mathcal{V}$，一条长度为 $L$（$1 \le L \le H$，$H$ 为最大推理跳数）的知识推理路径可形式化定义为实体与关系的交替序列：

$$
p = (e_0, r_1, e_1, r_2, e_2, \dots, r_L, e_L)
\tag{2-3}
$$

其中 $(e_{h-1}, r_h, e_h) \in \mathcal{E}$，尾实体 $e_L$ 对应潜在答案候选。

例如，对于问题“奥巴马的女儿就读于哪所大学？”，系统需先由主题实体 Barack Obama 经 children 关系到达其女儿实体 Malia Obama，再经 education 关系到达对应的哈佛大学实体，构成一条典型的两跳因果推理链。图 2-1 给出了该问题对应的图谱局部拓扑片段：若仅沿主题实体自身的 education 关系推理一跳，得到的是奥巴马本人就读的大学而非问题所求；只有沿两跳关系链连续推进才能到达正确答案，这正是多跳问答区别于单跳问答的难点所在。

![图2-1 知识图谱多跳问答示例](images/fig2-1-kgqa-example.png)

<p align="center">图2-1　知识图谱多跳问答示例</p>

根据问句语义与推理结构的不同，多跳问答任务可进一步细分为以下三类典型推理模式：
（1）**分散式推理（Dispersed Reasoning）**：答案依赖图谱中多个相互独立的局部事实片段，需要系统分别检索各分支并加以数值比较或逻辑归纳。例如，“上海和北京哪个城市人口更多？”，系统需要分别从图谱中获取“上海—人口数量”与“北京—人口数量”两个分散的三元组，进而通过代数比较输出人口规模更大的实体。
（2）**组合式推理（Compositional Reasoning）**：需要沿着知识图谱中的因果链条依次获取多个中间事实，并进行逻辑级联组合。例如，“《三国演义》作者所在的朝代是哪个？”，系统必须首先在图谱中沿第一跳查出“《三国演义》—作者—罗贯中”，再以此中间实体为锚点沿第二跳查出“罗贯中—朝代—元末明初”，将多跳信息组合得到终极答案。
（3）**推断式推理（Inferential Reasoning）**：目标事实在图谱中缺乏直接二元关系相连，必须依赖其他关联路径隐式推导。例如，图谱中缺失“小乔的姐夫”这一直接关系，但存在“小乔—姐姐—大乔”以及“大乔—配偶—孙策”，系统需据此推断出小乔与孙策之间的隐式连通路径。

在底层表征层面，图神经网络（Graph Neural Network, GNN）通过迭代式的局部消息传递（Message Passing）与特征聚合学习节点的拓扑表征。对于多关系知识图谱，关系图卷积网络（R-GCN）在第 $l$ 层的节点更新公式为：

$$
\mathbf{h}_v^{(l)} = \sigma\left( \sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{N}_v^r} \frac{1}{c_{v, r}} \mathbf{W}_r^{(l)} \mathbf{h}_u^{(l-1)} + \mathbf{W}_0^{(l)} \mathbf{h}_v^{(l-1)} \right)
\tag{2-4}
$$

其中 $\mathcal{N}_v^r$ 为节点 $v$ 在关系 $r$ 下的邻居节点集，$c_{v, r}$ 为归一化常数，$\mathbf{W}_r^{(l)}$ 为特定于关系的变换矩阵。图神经网络能够充分聚合多跳子图拓扑，但其中间状态始终表现为高维连续向量，无法显式追踪具体的离散推理跳变路径。

## 2.2 基于神经跳跃的图谱推理模型 TransferNet

TransferNet 是一种兼具神经网络端到端可微训练优势与符号跳变过程透明性的多跳图推理模型，也是本文第三章路径检索方法所依托的核心骨干底座。TransferNet 将多跳问答建模为在知识图谱全图实体状态分布上的连续得分传播。设知识图谱包含 $N$ 个实体与 $M$ 个关系，每个关系 $r \in \mathcal{R}$ 对应一个预构建的静态稀疏邻接矩阵 $\mathbf{M}_r \in \{0, 1\}^{N \times N}$，其中 $(\mathbf{M}_r)_{u, v} = 1$ 当且仅当 $(u, r, v) \in \mathcal{E}$。

### 2.2.1 逐跳问题语义编码与关系激活

给定自然语言问题 $q$ 与主题实体 $e_0$。模型通过语言编码器解析问句，并在第 $h$ 个推理跳数（$1 \le h \le H$）通过多步注意力机制生成面向当前推理步的语义表征 $\mathbf{q}^{(h)}$。随后，利用前馈网络打分并通过 Sigmoid 激活函数映射为非互斥的关系激活向量：

$$
\mathbf{w}^{(h)} = \sigma\left(\phi\left(\mathbf{q}^{(h)}\right)\right) \in (0, 1)^M, \quad w_r^{(h)} = [\mathbf{w}^{(h)}]_r
\tag{2-5}
$$

与传统的 Softmax 归一化不同，TransferNet 采用独立的 Sigmoid 激活，允许在同一推理步骤中同时激活多个语义相关的并列关系分支。

### 2.2.2 实体激活状态传播与跳数融合预测

模型将初始主题实体 $e_0$ 表征为全图实体空间上的初始 One-hot 激活分布 $\mathbf{z}^{(0)} \in \mathbb{R}^N$。在第 $h$ 步推理中，实体激活状态沿被激活关系的拓扑邻接矩阵执行矩阵乘法线性传播：

$$
\mathbf{z}^{(h)} = \sum_{r \in \mathcal{R}} w_r^{(h)} \cdot \mathbf{M}_r^\top \mathbf{z}^{(h-1)} \in \mathbb{R}^N
\tag{2-6}
$$

该公式从形式上保证了：只有当源实体在上一跳具有高激活得分（$z_u^{(h-1)}$ 较高），且连接两者的关系在当前跳被高度激活（$w_r^{(h)}$ 较高）时，目标实体 $v$ 才能获得显著的状态激活值。

由于实际问题的推理跳数事先未知，TransferNet 通过跳数注意力网络学习一个关于推理跳数的归一化权重向量 $\boldsymbol{\gamma} = \operatorname{Softmax}(\operatorname{MLP}(\mathbf{q})) \in \Delta^{H-1}$，将各跳的实体激活向量线性加权，输出全图实体的最终置信预测得分：

$$
\hat{\mathbf{y}} = \sum_{h=1}^H \gamma_h \cdot \mathbf{z}^{(h)} \in \mathbb{R}^N
\tag{2-7}
$$

其中 $\hat{\mathbf{y}}[v]$ 反映了骨干模型综合多跳全图状态后，对实体 $v$ 属于正确答案的最终置信度。深入分析 TransferNet 的内部机制可知：模型在推理过程中虽然产生了丰富的过程信号——逐跳关系权重 $\mathbf{w}^{(h)}$、实体激活分布 $\mathbf{z}^{(h)}$ 以及全局实体置信得分 $\hat{\mathbf{y}}$，但其最终的直接输出仅仅是实体节点上的连续实数向量 $\hat{\mathbf{y}}$，并未显式输出任何由三元组离散交织而成的因果路径。如何将这些连续隐式推理信号解码并还原为高精度、多样化的显式推理路径集合，构成了本文第三章的核心研究任务。

## 2.3 基于最大边际相关性的多样化检索理论

在多跳路径检索中，直接根据相关性得分取 Top-$K$ 往往会导致严重的同质化问题：多条得分极高的路径可能包含完全相同的关系序列，仅仅在个别实体上存在微小差异。这类高分冗余路径不仅挤占了宝贵的上下文窗口预算，而且一旦首选方向有误，将导致正确分支全军覆没。

最大边际相关性（Maximal Marginal Relevance, MMR）旨在相关性（Relevance）与多样性（Diversity）之间建立权衡。设查询为 $Q$，候选集合为 $\mathcal{R}$，已选集合为 $\mathcal{S}$，MMR 的贪心选择准则定义为：

$$
\operatorname{MMR} \triangleq \arg\max_{D_i \in \mathcal{R} \setminus \mathcal{S}} \left[ (1 - \lambda) \operatorname{Sim}_1(D_i, Q) - \lambda \max_{D_j \in \mathcal{S}} \operatorname{Sim}_2(D_i, D_j) \right]
\tag{2-8}
$$

其中 $\lambda \in [0, 1]$ 为多样性调节系数。当 $\lambda=0$ 时退化为标准相关性排序，$\lambda=1$ 时追求极大正交多样性。经典 MMR 主要针对欧式连续向量空间设计，如何将其推广至离散符号交织的知识图谱多跳路径空间，并建立具有尺度不变性的自适应关系冗余抑制机制，构成了本文第三章的理论推导重点。

## 2.4 因果大语言模型与参数高效指令微调

### 2.4.1 自回归因果语言模型生成机理

现代生成式大语言模型（如 LLaMA、Qwen）主要采用基于自注意力机制（Self-Attention）的仅解码器（Decoder-Only）架构。给定输入词元序列 $\mathbf{x} = (x_1, x_2, \dots, x_n)$，模型的核心训练目标为标准自回归下一个词元预测（Next Token Prediction），即最大化联合概率的对数似然：

$$
\mathcal{L}_{\mathrm{LM}}(\theta) = -\sum_{t=1}^{n} \log P_\theta\left(x_t \mid x_{<t}\right)
\tag{2-9}
$$

模型接收输入文本并自回归生成目标序列的完整推理过程如图 2-2 所示。输入文本首先经过分词器（Tokenizer）划分为词元序列并转换为离散词表索引；词元嵌入层将词表索引映射为连续高维向量并融入位置编码；随后经过多层 Transformer 解码器块执行带因果掩码的多头自注意力与前馈神经网络计算；最终由线性输出层映射为词表大小的非归一化对数概率（Logits），并通过贪婪搜索或核采样确定当前步生成的词元。生成的词元被即时追加至输入序列末尾，循环迭代直至触发终止符。

![图2-2 大语言模型自回归生成过程示意](images/fig2-2-llm-autoregressive.drawio.svg)

<p align="center">图2-2　大语言模型自回归生成过程示意</p>

模型在数万亿多源语料上预训练后，权重参数中沉淀了海量的语言句法模式、世界通用常识与上下文学习潜能。上下文学习（In-Context Learning, ICL）利用模型的上下文窗口，仅在提示词中放置任务说明与少样本示例即可引导输出。然而，直接利用通用提示词引导大模型解决多跳问答时，由于缺乏针对图谱拓扑的因果约束，模型极易产生脱离证据的臆造答案与虚假解释。

### 2.4.2 QLoRA 低秩量化适配原理

直接对参数量达数十亿的大语言模型进行全量参数微调不仅需要更新全部权重矩阵，而且会消耗惊人的显存资源。低秩适配（Low-Rank Adaptation, LoRA）通过冻结预训练权重 $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$，引入两个低秩可训练矩阵 $\mathbf{B} \in \mathbb{R}^{d \times r}$ 与 $\mathbf{A} \in \mathbb{R}^{r \times k}$（秩 $r \ll \min(d, k)$）来参数化权重增量：

$$
\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \Delta \mathbf{W} \mathbf{x} = \mathbf{W}_0 \mathbf{x} + \mathbf{B} \mathbf{A} \mathbf{x}
\tag{2-10}
$$

其中 $\Delta \mathbf{W} = \mathbf{B} \mathbf{A}$ 为低秩权重增量；实现中常对其施加恒定缩放 $\alpha_{\mathrm{lora}}/r$，为符号简洁本文将该缩放并入 $\mathbf{B}$。LoRA 低秩适配与 QLoRA 量化微调架构对比如图 2-3 所示。在训练过程中，预训练底座权重 $\mathbf{W}_0$ 保持绝对冻结，仅对低秩矩阵 $\mathbf{A}$（降维）与 $\mathbf{B}$（升维）进行梯度反向传播更新，在保证与全参数微调相当性能的同时，将可训练参数量削减至原模型的 1% 以下。

![图2-3 LoRA 低秩适配与 QLoRA 量化微调示意](images/fig2-3-lora-qlora.drawio.svg)

<p align="center">图2-3　LoRA 低秩适配与 QLoRA 量化微调示意</p>

QLoRA（Quantized Low-Rank Adaptation）在 LoRA 基础上进一步引入了极低精度的权重模型量化，使得在消费级单卡 GPU 上微调数十亿参数的模型成为可能。

QLoRA 依赖以下三大核心技术：
（1）**NormalFloat 4 (NF4) 4-bit 量化数据类型**：预训练神经网络权重普遍服从正态分布 $W_{i, j} \sim \mathcal{N}(0, \sigma^2)$。NF4 基于信息论构建了 16 个理论最优分位数格点 $q_i \in [-1, 1]$（$i \in \{0, 1, \dots, 15\}$），使得每个量化区间内的高斯概率质量严格相等：

$$
q_i = \frac{1}{2}\left(Q_X\left(\frac{i}{2^k}\right) + Q_X\left(\frac{i+1}{2^k}\right)\right)
\tag{2-11}
$$

相比于标准均匀定点量化，NF4 彻底消除了分位数间的信息熵损失，在 4-bit 压缩下实现了与 16-bit 浮点数几乎无损的表达精度。
（2）**双重量化（Double Quantization, DQ）**：对量化常数本身进行第二次 8-bit FP8 压缩，将量化常数的显存开销从 0.5 bit/param 大幅削减至 0.127 bit/param。
（3）**分页优化器（Paged Optimizers）**：利用 CUDA 统一内存机制，在训练遭遇长上下文显存骤增时自动换页至 CPU 内存，杜绝显存溢出崩溃。

## 2.5 神经—符号协同推理与选择性决策理论

根据认知科学中的“双过程理论”（Dual-Process Theory），人类的高级认知由两套协同机制构成：**系统 1（直觉感知系统）**基于联想与模式匹配，反应迅速，对应于**深度神经网络与大语言模型**的语义理解力；**系统 2（逻辑演算系统）**基于离散规则与严密推演，运算确定，对应于**符号执行引擎与代数求解器**。两者的优劣势呈现鲜明的互补性：大模型擅长非规范自然语言语义解析，但在精确数值计算与长链拓扑上具有局限；符号执行在代数计算与图遍历上绝对精准，但难以理解自然语言歧义。

针对复杂问答中的特定场景，本节系统阐明四项支撑第五章的理论基石：

（1）**数值与逻辑约束的一阶关系代数求解**：对于涉及数值比较与极值排序的问题，可将其形式化为一阶关系代数与约束满足问题（CSP）。极值排序算子形式化为一阶选择投影：

$$
\mathcal{A}_{\mathrm{sup}} = \pi_{\mathrm{entity}}\left( \sigma_{v(e) = \operatorname{opt}_{e' \in \mathcal{E}_{\mathrm{cand}}} v(e')} (\mathcal{E}_{\mathrm{cand}}) \right), \quad \operatorname{opt} \in \{\max, \min\}
\tag{2-12}
$$

数值不等式区间过滤形式化为带基数上限约束的代数过滤集合：

$$
\mathcal{A}_{\mathrm{comp}} = \pi_{\mathrm{entity}}\left( \sigma_{v(e) \operatorname{op} v_q} (\mathcal{E}_{\mathrm{cand}}) \right) \cap \mathcal{B}_{|\mathcal{A}_{\mathrm{base}}|}
\tag{2-13}
$$

通过将代数运算剥离出大模型的自由文本解码过程，交由符号引擎确定性求解，从根本上消除了“数值计算幻觉”。

（2）**局部子图拓扑可达性上界定理**：在图谱问答工程中，为控制搜索规模，通常基于主题实体抽取局部子图 $\mathcal{G}_{\mathrm{sub}} \subset \mathcal{G}$。设问题的真实答案集合为 $\mathcal{A}^*$。若存在答案实体 $a \in \mathcal{A}^*$ 其在全图到主题实体的拓扑最短路距离 $\operatorname{dist}(e_0, a) > k$，则答案在静态子图内的可达概率严格受限于截断半径：

$$
P(\mathcal{A}^* \subseteq \mathcal{V}(\mathcal{G}_{\mathrm{sub}})) \le \prod_{a \in \mathcal{A}^*} \mathbb{I}(\operatorname{dist}_{\mathcal{G}}(e_0, a) \le k)
\tag{2-14}
$$

该定理从数学上揭示了静态子图在深层多跳基准上必然遭遇不可达壁垒。

（3）**主干关系模式同构展开理论**：在多实体枚举问题中，同组正确答案通常在图谱中共享同构的多元依存关系模式。设初始推导出的胜出主干关系链为 $g^* = (r_1, r_2, \dots, r_k)$，在全局图谱上执行模式同态匹配：

$$
\mathcal{A}_{\mathrm{exp}} = \left\{ t \in \mathcal{V} \ \middle|\ \exists p = (e_0, r_1, \dots, r_k, t) \in \mathcal{G} \right\}
\tag{2-15}
$$

能够在不膨胀大模型输入上下文的前提下，实现多实体答案集合的完备性补全。

（4）**选择性预测与拒答风险控制理论**：在严肃问答中，盲目猜测导致的错误代价极高。Chow 选择性决策框架将模型形式化为决策对 $(f, g)$，其中 $f(x)$ 为预测函数，$g(x) \in \{0, 1\}$ 为选择/拒答门控：

$$
(f, g)(x) = \begin{cases} f(x), & g(x) = 1 \ (\text{接受并作答}) \\ \text{ABSTAIN}, & g(x) = 0 \ (\text{触发主动拒答}) \end{cases}
\tag{2-16}
$$

系统的选择性风险 $\mathcal{R}(f, g)$ 与覆盖率 $\Phi(g)$ 满足权衡关系：

$$
\mathcal{R}(f, g) = \frac{\mathbb{E}_{(X, Y)}[\ell(f(X), Y) \cdot g(X)]}{\mathbb{E}_{X}[g(X)]}, \quad \Phi(g) = \mathbb{E}_X[g(X)]
\tag{2-17}
$$

在本文第五章中，该理论被创新性地推广为“级联式安全分流”：大模型的显式拒答信号并不直接终结系统，而是作为高置信度的问题诊断探针，自动触发底层外部图谱的动态子图扩展重推理（DeepRescuer），将“被动认输”转化为“主动救回”。

## 2.6 多跳问答公共基准数据集与评价准则

高质量的基准数据集与客观公允的评价指标是衡量多跳知识图谱问答算法综合性能的基石。本节系统介绍本文全篇研究所采用的公共基准数据集与多维度评价指标。

### 2.6.1 公共基准数据集

本文实验涵盖以下四个广泛公认的大规模知识图谱问答基准数据集，各数据集的核心统计特征如表 2-1 所示：

表 2-1 本文实验所采用的公共知识图谱问答基准数据集统计

| 数据集名称 | 底层知识图谱 | 训练集样本数 | 验证集样本数 | 测试集样本数 | 主要推理跳数 | 典型核心题型特征 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **WebQSP** | Freebase | 2,848 | 250 | 1,581 | 1~2 跳 | 开放域多跳、自然问句、含多实体答案集合 |
| **ComplexWebQuestions** | Freebase | 27,624 | 3,518 | 3,531 | 2~4 跳 | 复杂复合题型、数值比较、时间约束、交集求解 |
| **MetaQA (1-hop)** | 电影领域 KG | 96,106 | 9,992 | 9,947 | 1 跳 | 领域多实体查询、单步关系转移 |
| **MetaQA (2-hop)** | 电影领域 KG | 118,980 | 14,872 | 14,872 | 2 跳 | 链式因果跳转、中间实体语义传递 |
| **MetaQA (3-hop)** | 电影领域 KG | 114,196 | 14,274 | 14,274 | 3 跳 | 深层拓扑传递、搜索空间指数膨胀 |

（1）**Freebase 通用知识库**：Freebase 是本文第三、四、五章实验所依托的超大规模结构化底层知识库。其全库包含数千万实体与上万种语义关系。在实际实验中，遵循业界通行标准构建紧凑全图子集，包含约 8.8 万个核心实体与 5,900 余种关系，涵盖了丰富的实体属性、机器标识符（MID）及 CVT 复合节点拓扑。
（2）**WebQuestionsSP (WebQSP)**：由 Yih 等人基于真实搜索引擎日志清洗构建而成，包含 4,737 个真实自然语言问题。该数据集的问题表达灵活自然，每个问题均人工标注了精确的 SPARQL 语义解析查询语句和权威答案实体集合，主要考察 1~2 跳的拓扑因果关系推理。
（3）**ComplexWebQuestions (CWQ)**：由 Talmor 等人在 WebQSP 基础上通过语法组合与复杂约束生成的超大规模复杂多跳基准，包含 34,673 个问题。CWQ 是目前 KGQA 领域最具挑战性的评测集之一，涵盖四大复杂题型：组合式（Composition）、连接交集式（Conjunction）、数值比较式（Comparative）以及极值排序式（Superlative），其平均推理跳数达 2~4 跳，对系统的拓扑可达性与数值推理提出了严峻考验。
（4）**MetaQA**：由 Zhang 等人构建的涵盖电影领域的大规模多跳基准，包含 1-hop、2-hop 和 3-hop 三种子数据集。MetaQA 具有规范的语言模板和明确的跳数阶梯，常用于考察多跳图推理模型在长链传递下的基础鲁棒性与参数可微学习能力。

### 2.6.2 综合评测准则与指标定义

针对多跳知识图谱问答的完整链条，本文从推理准确性、忠实归因性以及系统决策效能三个维度建立系统评价指标体系：

（1）**推理与问答准确性指标**：
- **Hits@1（首位命中率）**：衡量模型预测的第一个（或最高置信度）实体是否属于标准答案集合 $\mathcal{A}^*$：

$$
\mathrm{Hits@1} = \frac{1}{|\mathcal{D}|} \sum_{i=1}^{|\mathcal{D}|} \mathbb{I}\left( \hat{a}_i^{(1)} \in \mathcal{A}_i^* \right)
\tag{2-18}
$$

- **Macro-F1 指标**：针对包含多个目标实体的复杂答案集合，全面衡量预测答案集 $\hat{\mathcal{A}}$ 与标准答案集 $\mathcal{A}^*$ 之间的精确率（Precision）与召回率（Recall）的调和平均值：

$$
\mathrm{Precision} = \frac{|\hat{\mathcal{A}} \cap \mathcal{A}^*|}{|\hat{\mathcal{A}}|}, \quad \mathrm{Recall} = \frac{|\hat{\mathcal{A}} \cap \mathcal{A}^*|}{|\mathcal{A}^*|}, \quad \mathrm{Macro}\text{-}\mathrm{F1} = \frac{2 \times \mathrm{Precision} \times \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}
\tag{2-19}
$$

（2）**证据忠实性与事实归因指标**：
- **Cite-P（引用精确率）**：衡量大模型在输出答案时所显式引用的支撑路径编号 $[i]$ 是否确实连接并导向了真实标准答案：

$$
\mathrm{Cite\text{-}P} = \frac{\sum_{i \in \mathcal{D}_{\mathrm{valid}}} \mathbb{I}\left( \operatorname{tail}(p_{c_i}) \in \mathcal{A}_i^* \right)}{|\mathcal{D}_{\mathrm{valid}}|}
\tag{2-20}
$$

- **OPER（路径外实体率）**：衡量大语言模型在多跳推理中产生脱水外在幻觉的严重程度。其定义为模型预测出的答案实体中，完全脱离输入候选路径实体集合（即 $\hat{a} \notin \mathcal{V}(\mathcal{P}_{\mathrm{input}})$）的样本比例：

$$
\mathrm{OPER} = \frac{1}{|\mathcal{D}_{\mathrm{ans}}|} \sum_{i \in \mathcal{D}_{\mathrm{ans}}} \mathbb{I}\left( \hat{a}_i \notin \mathcal{V}(\mathcal{P}_i) \right)
\tag{2-21}
$$

OPER 严格反映了模型对抗内部参数化记忆诱惑、忠实依赖图谱外部证据的能力，当 $\mathrm{OPER} = 0.00\%$ 时代表实现了绝对的证据闭环。

（3）**系统决策效能与开销指标**：
- **拒答准确率与改错率**：在引入主动拒答的评测中，统计模型对无解样本触发拒答的精准性，以及级联救回模块对初始错误/拒答样本的成功挽救比例；
- **计算成本与推理时延**：统计单次问答推理所消耗的 GPU 算力开销、平均单题耗时（Latency）以及大语言模型 API 调用 Token 数量，全面评估工业落地的经济性。

## 2.7 本章小结

本章系统梳理了支撑全文各章算法体系的数学模型、理论推导与评测准则：
1. 形式化定义了多跳知识图谱问答任务，提出了分散式、组合式与推断式推理三分法，解析了 Freebase 知识库的 CVT 拓扑与机器标识符；
2. 深入推导了可微图推理模型 TransferNet 的关系激活与实体前向概率流传递公式，指出了连续隐式得分与离散路径还原之间的理论鸿沟；
3. 阐明了最大边际相关性（MMR）的多样性检索准则与关系冗余抑制原理；
4. 解析了自回归因果语言模型生成原理，推导了 QLoRA 的 NormalFloat 4 理论最优分位数量化与低秩更新机制；
5. 建立了神经—符号协同推理理论大厦，涵盖双系统认知协同机理、数值与逻辑的一阶代数求解、图拓扑可达性定理、主干模式同构展开以及 Chow 最优拒绝决策理论；
6. 前置统一了本文全篇研究所采用的 Freebase、WebQSP、CWQ、MetaQA 等公共基准数据集及 Hits@1、Macro-F1、Cite-P、OPER 等综合评测指标体系。

本章建立的理论模型与评测基准体系结构严密、逻辑完整，为后续第三章多样化路径检索（RSDPR）、第四章路径忠实指令微调（PFIT）以及第五章神经—符号协同推理（NSCR）的具体算法设计与实验分析奠定了坚实的理论前提。

---

**参考文献**

[1] 徐增林, 盛泳潘, 贺丽荣, 等. 知识图谱技术综述[J]. 电子科技大学学报, 2016, 45(4): 589-606.  
[2] 刘知远, 孙茂松, 林衍凯, 等. 知识表示学习研究进展[J]. 计算机研究与发展, 2016, 53(2): 247-261.  
[3] 徐冰冰, 岑科廷, 黄俊杰, 等. 图卷积神经网络综述[J]. 计算机学报, 2020, 43(5): 755-780.  
[4] 舒文韬, 李睿潇, 孙天祥, 等. 大型语言模型：原理、实现与发展[J]. 计算机研究与发展, 2024, 61(2): 351-361.  
[5] 刘泽垣, 王鹏江, 宋晓斌, 等. 大语言模型的幻觉问题研究综述[J]. 软件学报, 2025, 36(3): 1152-1185.  
[6] BORDES A, USUNIER N, GARCIA-DURÁN A, et al. Translating embeddings for modeling multi-relational data[C]//Advances in Neural Information Processing Systems 26. Red Hook, NY: Curran Associates, 2013: 2787-2795.  
[7] YANG B, YIH W, HE X, et al. Embedding entities and relations for learning and inference in knowledge bases[C]//Proceedings of the 3rd International Conference on Learning Representations (ICLR). 2015.  
[8] TROUILLON T, WELBL J, RIEDEL S, et al. Complex embeddings for simple link prediction[C]//Proceedings of the 33rd International Conference on Machine Learning. New York: PMLR, 2016: 2071-2080.  
[9] KIPF T N, WELLING M. Semi-supervised classification with graph convolutional networks[C]//Proceedings of the 5th International Conference on Learning Representations (ICLR). 2017.  
[10] SCHLICHTKRULL M, KIPF T N, BLOEM P, et al. Modeling relational data with graph convolutional networks[C]//The Semantic Web - 15th International Conference (ESWC). Cham: Springer, 2018: 593-607.  
[11] VELIČKOVIĆ P, CUCURULL G, CASANOVA A, et al. Graph attention networks[C]//Proceedings of the 6th International Conference on Learning Representations (ICLR). 2018.  
[12] SHI J, CAO S, HOU L, et al. TransferNet: an effective and transparent framework for multi-hop question answering over relation graph[C]//Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing. Stroudsburg, PA: Association for Computational Linguistics, 2021: 4149-4158.  
[13] VASWANI A, SHAZEER N, PARMAR N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems 30. Red Hook, NY: Curran Associates, 2017: 5998-6008.  
[14] WEI J, WANG X, SCHUURMANS D, et al. Chain-of-thought prompting elicits reasoning in large language models[C]//Advances in Neural Information Processing Systems 35. Red Hook, NY: Curran Associates, 2022: 24824-24837.  
[15] HU E J, SHEN Y, WALLIS P, et al. LoRA: low-rank adaptation of large language models[C]//Proceedings of the 10th International Conference on Learning Representations (ICLR). 2022.  
[16] DETTMERS T, PAGNONI A, HOLTZMAN A, et al. QLoRA: efficient finetuning of quantized LLMs[C]//Advances in Neural Information Processing Systems 36. Red Hook, NY: Curran Associates, 2023.  
[17] LEWIS P, PEREZ E, PIKTUS A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems 33. Red Hook, NY: Curran Associates, 2020: 9459-9474.  
[18] MA C, CHEN Y, WU T, et al. Large language models meet knowledge graphs for question answering: synthesis and opportunities[C]//Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP). Stroudsburg, PA: Association for Computational Linguistics, 2025: 1102-1125.  
[19] PENG B, LIU C, DING K, et al. Graph retrieval-augmented generation: a survey[J]. arXiv preprint arXiv:2408.08921, 2024.  
[20] GAO T, YEN H, YU J, et al. Enabling large language models to generate text with citations[C]//Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing. Stroudsburg, PA: Association for Computational Linguistics, 2023: 6465-6488.  
[21] LYU Q, HAVALDAR S, STEIN A, et al. Faithful chain-of-thought reasoning[C]//Proceedings of the 13th International Joint Conference on Natural Language Processing and the 3rd Conference on Asia-Pacific Chapter of the Association for Computational Linguistics (Volume 1: Long Papers). Stroudsburg, PA: Association for Computational Linguistics, 2023: 305-329.  
[22] CARBONELL J, GOLDSTEIN J. The use of MMR, diversity-based reranking for reordering documents and producing summaries[C]//Proceedings of the 21st Annual International ACM SIGIR Conference on Research and Development in Information Retrieval. New York: ACM, 1998: 335-336.  
[23] PAL K, WANG L, JHA S, et al. Large language models know more about numbers than they can say[C]//Findings of the Association for Computational Linguistics: ACL 2024. Stroudsburg, PA: Association for Computational Linguistics, 2024: 11090-11107.  
[24] CHOW C. On optimum recognition error and reject tradeoff[J]. IEEE Transactions on Information Theory, 1970, 16(1): 41-46.  
[25] GEIFMAN Y, EL-YANIV R. Selective classification for deep neural networks[C]//Advances in Neural Information Processing Systems 30. Red Hook, NY: Curran Associates, 2017: 4878-4887.  
[26] YIH W, RICHARDSON M, MEEK C, et al. The value of semantic parse labeling for knowledge base question answering[C]//Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers). Stroudsburg, PA: Association for Computational Linguistics, 2016: 201-206.  
[27] TALMOR A, BERANT J. The web as a knowledge-base for answering complex questions[C]//Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers). Stroudsburg, PA: Association for Computational Linguistics, 2018: 641-651.  
[28] ZHANG Y, DAI H, SONG L, et al. Variational reasoning for question answering on knowledge graphs[C]//Proceedings of the 32nd AAAI Conference on Artificial Intelligence. 2018: 6035-6042.  
