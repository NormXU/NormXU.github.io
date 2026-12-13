---
layout: post
inkling: true
cover: loop
title: "Loop Transformer 真的能替代 CoT 吗？"
description: "对着 Goodfire 的 48 帧动图，逐层拆解 Inkling 2 Mini 的 Attention Residual、跨轮消息和门控，再聊聊 Loop 到底能不能缩短 CoT。"
date: 2026-12-13 10:00:00 +0800
lang: zh-CN
tags: [LLM]
pair: /loops-and-cot/
permalink: /zh/loops-and-cot/
---
最近大模型圈里，**Loop（循环架构）** 的热度明显起来了——不少新模型都在往这个方向靠，也陆续听说像 Astra、Fable 这些模型内部都用上了 Loop。闭源模型看不到内部细节，真想弄明白这套架构到底是怎么跑的，好在现在有 **Inkling 2 Mini** 这样一个实力很强的开源 Loop 模型，配合 Goodfire 的分析，刚好可以拿它当样本，把 Loop 从头到尾拆明白。

第一次看 [Goodfire 那张动图](https://www.goodfire.com/research/interpreting-inkling-2-mini/) 时，我在第 18 帧和第 19 帧之间来回切了好几遍：明明刚算完第 18 层（L18），下一步怎么又跳回 L7 了？那第二遍跑 L7，跟第一遍到底有什么不一样？

这其实是整个架构里最容易想岔的地方。很多人会下意识觉得，所谓循环就是把 L18 的输出直接塞回 L7 再算一遍——但 Inkling 2 Mini 并不是这么干的。**第二轮跑 L7 时，它一边会重新去读第一轮也看过的 embedding 和 Prelude，另一边还会去读第一轮算完留下来的两个 Block。** 想把这两路信息怎么汇合的彻底理顺，最直观的办法就是盯住同一个 token，把这一层的 Attention 和 MoE 拆开算一遍。

- [逐帧看前向](#trace) · [48 步怎么数](#inkling) · [换轮时保留什么](#boundary) · [最后怎样得到 logits](#coda)
- [三种 Attention](#residual) · [手算第二轮 L8](#worked) · [完整伪代码](#forward) · [图里的 52% 怎么算](#attribution) · [第 2027 维](#goodfire)
- [训练与消融](#training) · [可变轮数实验](#passes) · [Loop 能替代 CoT 吗](#cot) · [MoR 补记](#routing)

## Goodfire 逐帧讲解
{: #trace}

看下面这张交互图时，先认准几个标记：黑框圈出来的，是这一步正在读输入的层；黑色箭头连的是本轮已经算好的来源，青色和橙色箭头连的则是上一轮的 B2 和 B3；蓝色格子里的数字，表示对应层的输出对当前输入平均贡献了多少。要注意，箭头旁边标的是**整块**的份额，里面已经把块里各层的贡献包进去了，千万别把整块和单层的数字再加一遍。

原版动图每半秒就自动切一帧，根本来不及细看。这里我默认设成了暂停，你可以自己拖进度条，或者用方向按钮一帧一帧走，每一帧都配了读图笔记。顺带一提，图里标着 Q 的帧只展示了 Query 这一路的读取情况；实际上 K、V 和 MoE 各有各的 reader，图上的百分比不能直接套到它们头上。

图下面的读写表，是按 Goodfire 附录里的公式整理出来的。符号含义很简单：`E` 是 embedding，`B` 是已经算完的 Block，`S` 是当前 Block 算到一半攒出来的局部和，`S′` 则是本层刚写完 Attention、还没轮到 MoE 写时的状态。图上的百分比取自原文，表格列的是这一步所有能读到的来源——所以如果某个来源在图里标着 `0%`，多半只是四舍五入后太小，不代表这条连线不存在。

{% include inkling.html %}

## Inkling 2 Mini 的一次前向
{: #inkling}

[Goodfire 的动图](https://www.goodfire.com/research/interpreting-inkling-2-mini/) 画的是 Mini，整张图一共 48 帧，刚好对应 48 次层计算。因为中间部分要循环三遍，所以第 19 帧算的其实是第二轮的 L7，真正的 L19 要等到第 43 帧才出场。

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/inkling-loop.png' | relative_url }}"><img src="{{ '/assets/images/loop/inkling-loop.png' | relative_url }}" width="1320" height="1042" alt="Inkling 2 Mini 的中间两组层重复执行三次，每轮都能读到 Prelude。"></a>
  <figcaption>Inkling 2 Mini 的中间两组层重复执行三次，每轮都能读到 Prelude。 图源：<a href="https://thinkingmachines.ai/news/inkling-2-mini/">Thinking Machines Lab, Introducing Inkling 2 Mini</a></figcaption>
</figure>

| 部分 | 层号 | 执行次数 |
| --- | --- | ---: |
| Prelude | 1–6 | 1 |
| Block 2 | 7–12 | 3 |
| Block 3 | 13–18 | 3 |
| Coda | 19–24 | 1 |

模型本身只有 24 层权重，展开之后变成 6 + 12 × 3 + 6 = 48 层计算。它的总参数量是 26.4B：如果只从头到尾过一遍，每个 token 大约激活 3.4B 参数；把中间层重复跑的那两遍算上，等效的权重激活量是 5.4B。每层的 MoE 都是 128 个专家里选 8 个，序列上的 attention 则混用了局部窗口和全局两种形式。

第一次看这 48 帧容易眼花，建议重点停在这几个节点上：

| 帧 | 先找哪里 | 接下来发生什么 |
| --- | --- | --- |
| [1](#mini-1) → [6](#mini-6) | 左下角 B1 | 先把前六层算完，后面三轮循环都能直接读这份结果 |
| [7](#mini-7) → [18](#mini-18) | 左列从下到上 | 第一次算 B2、B3，这时还没有上一轮的消息 |
| [19](#mini-19) → [20](#mini-20) | 中列 L7、L8 | L7 刚拿到上轮消息，到了 L8 又多了本轮 L7 的结果 |
| [25](#mini-25) → [30](#mini-30) | 中列 B3 | 同时能读本轮完整的 B2，以及上一轮的 B2、B3 |
| [31](#mini-31) → [42](#mini-42) | 右列 | 复用 L7–18 的权重，跨轮消息换成第二轮的结果 |
| [43](#mini-43) → [48](#mini-48) | 右上角 B4 | 直接读第三轮的 B2、B3，退出循环 |

想直观感受「同一套权重多跑几轮到底有什么区别」，可以连着切看 [第 8 帧](#mini-8)、[第 20 帧](#mini-20) 和 [第 32 帧](#mini-32)。这三帧算的都是 L8，但本轮 L7 占到的份额依次从 84% 降到了 52% 和 50%。原因很简单，后两轮多了来自上一轮的输入，把份额分摊掉了（注意这只是相对占比的变化，不代表 L7 自己输出的数值真的减半了）。

这里顺便把 [Mini 模型卡](https://thinkingmachines.ai/model-card/inkling-2-mini/) 和 [Goodfire 附录](https://www.goodfire.com/research/interpreting-inkling-2-mini/) 里查实现时常用的配置列在一起，方便对照：

| 项目 | 正式版 |
| --- | --- |
| 发布时间和许可 | 2026 年 11 月 20 日，Apache 2.0 |
| 隐藏维度 | 2,304，每个 Block 含 6 层，每层依次执行 Attention 和 MoE |
| 输入和输出 | ViT 编码图像，图文投到同一隐藏空间，decoder 联合处理，输出文本 |
| 上下文上限 | 1M token |
| 权重文件 | 约 20 GB，混合 NVFP4 和 MXFP8（运行时显存另算 KV cache 和临时激活） |

### 第 18 → 19 帧：换轮时保留什么？
{: #boundary}

先看 [第 18 帧](#mini-18)。黑框框在 L18 上，表示它正准备读输入。此时它能看到 `E`、`B1`、本轮已经算完的 `B2`，以及 L13–17 攒下来的局部和 `S3`。换句话说，第一轮的 `B3` 这会儿还差最后两笔，得等 L18 的 Attention 和 MoE 各自写完，第一轮的 `(B2, B3)` 才算真正成型、打包存好。

再往后走一步，到了 [第 19 帧](#mini-19)。新一轮开始，用来攒当前块局部和的 `S2`、`S3` 会全部清空，但上一轮打包存下来的那对 `(B2, B3)` 保持不动。于是第二轮的 L7 面前就有了两条读取路径：

| 路径 | 能读到什么 | 这一帧特别在哪 |
| --- | --- | --- |
| 黑色（沿深度读） | E、B1 | L7 还没开始写，第二轮的 B2 里暂时是空的 |
| 青色和橙色（跨轮读） | 第一轮的 B2、B3 | 两个块都已经算完，连上一轮 L18 的输出也在里面 |

这里顺便避个坑：图上橙色箭头标的 69% 已经把第一轮 L18 那一行的 40% 包含进去了，要是把 69%、17% 和 40% 直接加起来，就把 L18 重复算了两遍。更清楚的看法是把上一轮的两路先合起来，大约占 86%，剩下约 14% 来自本轮沿深度的读取。

### 第 20 → 25 帧：上一轮的 B2 什么时候能换掉？

到了 [第 20 帧](#mini-20) 的第二轮 L8，因为刚才 L7 已经写了一笔，黑色路径里就多出了一份 `S2`，而跨轮路径读的依然是第一轮的 `B2` 和 `B3`。等一路算完 [第 24 帧](#mini-24) 的 L12，第二轮的 `B2` 也完整了。

自己写代码复现时，走到这儿最容易顺手把旧的 `B2` 给覆盖掉——但千万别这么干。看一眼 [第 25 帧](#mini-25) 就明白了：L13 走黑色路径读的是**第二轮的 B2**，走青色路径读的却是**第一轮的 B2**，两份 B2 在这一步是同时在场的。虽然这一帧青色旁边标着 `0%`（说明平均贡献非常小），计算图里这条边依然还在。要一直等到 [第 30 帧](#mini-30) 的 L18 写完，模型才会把供下一轮读取的 `(B2, B3)` 一起换新。

### 第 42 → 48 帧：怎么从循环里出来？
{: #coda}

等 [第 42 帧](#mini-42) 把第三轮 L18 算完，下一帧 [第 43 帧](#mini-43) 就进入 Coda 部分的 L19 了。到这儿就退出循环了：深度读取直接拿第三轮的 `B2`、`B3`，跟 `E`、`B1` 摆在一起读；既然没有第四轮，跨轮门控也就功成身退了。

最后停在 [第 48 帧](#mini-48)。别忘了黑框标的是 L24 的**输入**——L24 还得把 Attention 和 MoE 这两笔写完，才算拼出完整的 `B4`。接着，模型会在最后再做一次包含全部五个来源的 depth-wise read，然后才出 logits：

$$
h_{\rm out}=\operatorname{DepthRead}(E,B_1,B_2^{[3]},B_3^{[3]},B_4),\qquad
\mathrm{logits}=\operatorname{Unembed}(\operatorname{RMSNorm}(h_{\rm out})).
$$

最后强调一句，上面这整整 48 帧，干的全是**预测同一个下一个 token** 的活。动图每切一帧，变化的只是层号和循环轮数，序列长度并没有跟着变长。

## Attention Residual 和跨轮消息
{: #residual}

常规 Transformer 里，每一层的输出都是直接往同一条 residual stream 里加；而 Inkling 2 Mini 把这事改成了「分块累加 + 主动按需读取」。[Goodfire 的分析](https://www.goodfire.com/research/interpreting-inkling-2-mini/) 把这套机制拆得很细，我们也盯住同一个 token，假设现在正要算第二轮 L8 的 Query，把里面的细节走一遍。

先把 Block 的记号约定好：归一化之后的 embedding 当作 Block 0；后面每个 Block 都从零开始，只累加自己这六层内部的输出。公式里用圆括号里的 ℓ 表示**正要算第 ℓ 层时的状态**，用方括号里的 r 表示**第 r 轮全部算完后的结果**：

$$
v_0=\operatorname{RMSNorm}(e_x),\qquad
v_i^{(\ell)}=\sum_{\substack{j\in B_i\\j<\ell}}
(o_{\rm attn}^{(j)}+o_{\rm moe}^{(j)}).
$$

按这个定义，刚进 L8 时，Block 2 里只攒了 L7 的 Attention 和 MoE 两项——L8 还没算，L9 就更不可能在里面了。等换到下一轮，这个局部和会清零重算，而上一轮攒完的完整结果会另存一份，专门留给跨轮读取用。

把当前时刻能读到的 Block 集合记作 S。所谓的 **Depth-wise attention**，就是用一个学出来的查询向量 q，给这些候选 Block 逐个打分、做加权平均：

$$
\hat v_j=\frac{v_j}{\operatorname{RMS}(v_j)},\qquad
\alpha_j=\operatorname{softmax}_{j\in S}
\left(\frac{q^\top\hat v_j}{\sqrt{d}}\right),\qquad
x=\sum_{j\in S}\alpha_j\hat v_j.
$$

注意，这里的 softmax 是沿着 Block 维做的，而不是沿着 token 序列。哪怕上下文长到 1M token，一个 token 走到 L8 时，可选的来源也永远只有三个。另外，这个 q 是 reader 自己学出来的参数，跟后面做序列自注意力时算出来的 Q 不是一回事。

把这一步里的两次「按块读取」放在一起对比，结构就很清楚了：

- **Depth-wise attention**：沿深度读**本轮**的结果。走到第二轮 L8 时，能读到的是 embedding、Prelude 的完整结果，以及本轮 Block 2 刚算完 L7 攒下的局部和。
- **Cross-loop attention**：往**上一轮**读。因为第一轮的 Block 2 和 Block 3 都已经全部算完，第二轮的 L8 就能直接拿到包含第一轮 L18 贡献的结果。而且 Q、K、V 和 MoE 四个分支各有各的读取权重。

把当前分支记作 s，带帽子的向量表示归一化后的 Block 表示。省掉层号下标，跨轮读取写出来非常对称：

$$
\beta_{j,s}=\mathrm{softmax}_{j\in\{2,3\}}
\left(\frac{u_s^\top\hat v_j^{[r-1]}}{\sqrt d}\right),
\qquad m_s=\sum_{j=2}^3\beta_{j,s}\hat v_j^{[r-1]}.
$$

到这一步，我们手里有了两份 2,304 维的向量：本轮读出来的 x，和上一轮读出来的消息 m。怎么把它们合到一起？Inkling 用了一个低秩门控：先把 x 和 m 各自做一次 RMSNorm，拼成 4,608 维，先压缩到一个 64 维的瓶颈向量 z，再分别映射回 2,304 维，算出逐维的 `keep`（κ）和 `gain`（γ）：

$$
\begin{aligned}
z &= P[\mathrm{RMSNorm}(x);\mathrm{RMSNorm}(m)],\\
\kappa &= 1-\tanh(Fz),\quad \gamma=\tanh(Gz),\\
x' &= \kappa\odot x+\gamma\odot m.
\end{aligned}
$$

这个门控设计得挺有意思：`keep` 落在 0 到 2 之间，`gain` 落在 −1 到 1 之间，两者并不要求加起来等于 1——这意味着模型不仅能把上一轮的信息叠加上来，还能放大、衰减，甚至直接把上一轮的某个分量**减掉**。TML 在刚把循环接进模型时，会先把 `gain` 初始化成 0，让模型起步时退化成普通前向，训练中再慢慢学会把跨轮消息用起来。

如果按列向量来算形状，P 是 64 × 4,608，F 和 G 各是 2,304 × 64——中间瓶颈只有 64 维，最后却控制着 2,304 个维度的门控。第一轮因为还没有上一轮的消息，就直接拿本轮的 x 往下走；从第二轮开始，哪怕刚进 L7，也能通过这套机制看到上一轮 L18 算出来的信息。

### 手算一下第二轮 L8 的 Q
{: #worked}

光看公式容易飘，我们把隐藏维度降到 2 维，随手挑几组数实际算一遍（假设下面这几个向量都已经归一化，前三行和后两行分别做完了 softmax）：

| 来源 | 向量 | 读取权重 |
| --- | --- | --- |
| Embedding | [1, 1] | 0.50 |
| Prelude | [1, −1] | 0.20 |
| 本轮 Block 2 的局部累积 | [−1, 1] | 0.30 |
| 上轮 Block 2 | [1, −1] | 0.25 |
| 上轮 Block 3 | [−1, 1] | 0.75 |

先分别做加权和，算出本轮输入 x 和上一轮消息 m：

$$
\begin{aligned}
x_Q &= 0.5[1,1]+0.2[1,-1]+0.3[-1,1]=[0.4,0.6],\\
m_Q &= 0.25[1,-1]+0.75[-1,1]=[-0.5,0.5].
\end{aligned}
$$

假设门控算出来的 `keep` 是 [1, 0.8]，`gain` 是 [0.4, 0.2]，逐维乘完相加：

$$
\begin{aligned}
x'_Q&=[1,0.8]\odot[0.4,0.6]+[0.4,0.2]\odot[-0.5,0.5]\\
&=[0.2,0.58].
\end{aligned}
$$

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/message.svg' | relative_url }}"><img src="{{ '/assets/images/loop/message.svg' | relative_url }}" width="680" height="485" alt="第二轮 L8 的 Q 分支。左右两路分别加权读出 x 和 m，再逐维乘上 keep 和 gain，最后相加。图中省略了根据 x 和 m 计算门值的过程。"></a>
  <figcaption>第二轮 L8 的 Q 分支。左右两路分别加权读出 x 和 m，再逐维乘上 keep 和 gain，最后相加。图中省略了根据 x 和 m 计算门值的过程。</figcaption>
</figure>

拆开看每一维发生了什么：第一维原样保留了本轮的 0.4，又从上一轮里扣掉了 0.2；第二维把本轮的 0.6 打了个八折，再加上上一轮的 0.1。注意，**算出来的 `[0.2, 0.58]` 只是投影前的输入**，它既还不是最终的 Q，也不能直接加回 Block 2 里去。

把序列里每个 token 算出来的输入按行叠起来记作 X′，K 和 V 分支也按同样流程各自读消息、过门，之后才进入大家最熟悉的序列自注意力（下面只写单头，省掉位置编码，用 M 代表因果和局部窗口掩码）：

$$
\begin{aligned}
Q &= \operatorname{RMSNorm}(X'_Q) W_Q,\quad
K = \operatorname{RMSNorm}(X'_K) W_K,\quad
V = \operatorname{RMSNorm}(X'_V) W_V,\\
O_{\rm attn} &= \operatorname{softmax}\left(
\frac{QK^\top}{\sqrt{d_k}}+M\right)V W_O.
\end{aligned}
$$

到了这里，softmax 才真正沿着 token 序列维来做。算完 Attention，把当前 token 的输出立刻加进 Block 2 得到新的局部和 s。接下来轮到 MoE：MoE 会拿着 embedding、Prelude 和**这个刚更新过的 s** 重新做一次 depth-wise read，再读上一轮的 MoE 消息、过门，得到下面的 x′：

$$
\begin{aligned}
s &= v_2^{(8)} + o_{\rm attn}^{(8)},\\
v_2^{(9)} &= s + \operatorname{MoE}_8(\operatorname{RMSNorm}(x'_{\rm MoE})).
\end{aligned}
$$

这里藏着一个特别隐蔽的坑：哪怕都在同一层 L8 里，Attention 和 MoE 看到的 Block 2 其实已经差了一项。写代码时要是顺手把刚进 L8 时的旧值直接传给了 MoE，张量维度完全对得上，程序连个报错都不会打，但算出来的结果其实早就错了。

### 从 Embedding 到 logits 的伪代码
{: #forward}

把上面这套依赖顺序写成一段完整伪代码，脉络会更一目了然。这里只保留跨轮通信和 Block 累加的主干，位置编码、专家路由和 KV cache 管理都收在各自函数里。另外，下面按分支调用 `read`，只是为了写着清楚，不意味着每个分支的 depth-wise 参数都完全独立。

~~~python
def read(layer, branch, sources, previous):
    x = depth_read(layer, branch, sources)
    if previous is not None:
        m = cross_read(layer, branch, previous)
        x = keep_gain(layer, branch, x, m)
    return rmsnorm(x)


def run_block(layers, completed, previous):
    acc = None  # no partial sum to read on entry
    for layer in layers:
        sources = completed if acc is None else [*completed, acc]
        q, k, v = (read(layer, s, sources, previous)
                   for s in ("Q", "K", "V"))
        a = attention_with_projections(layer, q, k, v)
        acc = a if acc is None else acc + a

        # The current attention output is already in acc.
        h = read(layer, "MoE", [*completed, acc], previous)
        acc = acc + run_moe(layer, h)
    return acc


v0 = rmsnorm(embedding(tokens))
v1 = run_block(layers_1_to_6, [v0], None)
previous = None
for r in range(3):
    v2 = run_block(layers_7_to_12, [v0, v1], previous)
    v3 = run_block(layers_13_to_18, [v0, v1, v2], previous)
    previous = (v2, v3)

v4 = run_block(layers_19_to_24, [v0, v1, v2, v3], None)
h = final_depth_read([v0, v1, v2, v3, v4])
logits = unembed(rmsnorm(h))
~~~

看这段代码时可以顺手核对几个边界：进 L7 算 Attention 时只有 `v0` 和 `v1`，等算到 L7 的 MoE 时，`acc` 里就已经有了刚才 Attention 写进去的第一项；L13 也一样，进门时多了本轮算完的 `v2`，但还没有本轮 `v3`；要一直等到 L18 彻底算完，才统一更新 `previous`，提前把 `v2` 覆盖掉会让同一轮后半段读错消息；最后六层只跑一遍，送进输出头之前还会对 Block 0 到 4 整体做最后一次 depth-wise read。

### 图里 52% 是怎么算的？
{: #attribution}

回头看 [第 20 帧](#mini-20)（第二轮 L8 的 Q 分支），蓝色格子里标着：**本轮 L7 占 52%**；而另一边，上轮 B3 整体占 34%，其中光 L18 一层就占了 22%。这几个百分比到底怎么算出来的？

先说最关键的一点：**52% 并不是 depth-wise attention 给的原始 softmax 权重**，而是经过 RMS 归一化、读取权重和 `keep`/`gain` 门控之后，这一层在最终输入向量 x′ 里占到的**实际投影份额**。具体拆成三步：

1. **算出这一层混进 x′ 里的向量 c**：对第 20 帧的本轮 L7 来说，它走了「本轮路径」（下面公式第一行）——把 L7 写进块里的向量 o，乘上所在块的 RMS 倒数 ρ、本轮读取权重 α，再逐维乘上门控的 `keep`（κ），就得到了 L7 真正贡献给 x′ 的向量（L7 的 Attention 和 MoE 两次写入各自算完相加，就是整个 L7 的贡献）。
2. **算它在最终输入 x′ 方向上占多少比例**：拿向量 c 跟最终合成好的输入 x′ 做点积，再除以 x′ 长度的平方，得到投影份额 s。直觉上，它衡量的就是「x′ 这个最终向量里，有多少分量是由这一层撑起来的」。
3. **跨 token 取平均**：把 400 篇 FineWeb 文档里 13,233 个 token 算出来的 s 取均值再四舍五入，本轮 L7 算出来就是图里的 **52%**。

顺着这套算法，另一个反直觉的问题也迎刃而解：跨轮读取时，模型看到的其实是打包好的**整块 B3**（上一轮 L13 到 L18 六层输出加在一起的总和），只给了 B3 一个统一权重，那 Goodfire 怎么能把 B3 的 34% 里「光 L18 就占 22%」单独拆出来？

靠的就是小学学过的**乘法分配律**。因为 B3 本身是六层输出直接相加得到的，模型把整块 B3 统一乘上跨轮系数（读取权重 β × RMS 倒数 ρ × 门控 `gain` γ），在数学上完全等价于把这个系数**分别乘到 L13–L18 每一层各自的输出上再相加**。只要跑前向时把每层写进去的向量单独记下来，事后固定住这一步实际算出来的权重和门控，就能把整块的 34% 按层拆开。至于为什么六层共享同一个块级系数，光 L18 一家就能拿走 22%，是因为各层自己写出来的向量**大小（范数）和方向不同**——L18 的输出幅值更大，或者方向跟 x′ 最对齐，投影份额自然高出一大截。

把本轮和跨轮两条路径合写成公式（o 为某次写入，j 为所在块，ρ 为该块 RMS 的倒数）：

$$
c_w=\begin{cases}
\kappa\odot(\alpha_j\rho_j o_w)&\text{current pass},\\
\gamma\odot(\beta_j\rho_j o_w)&\text{previous pass},
\end{cases}
\qquad s_w=\frac{c_w^\top x'}{\|x'\|^2}.
$$

如果把 embedding 也算作一个来源，所有写入的 c 加起来刚好就等于 x′，所以所有份额 s 加起来正好等于 100%（方向和 x′ 相反的写入也会贡献负值）。图上显示的整数百分比因为四舍五入，加起来偶尔会差一两个百分点。

把这套算法放回前面 [手算的二维例子](#worked) 里走一遍，数字的来龙去脉就彻底清楚了：

- **本轮过门后的贡献**：本轮读出来的 `[0.4, 0.6]` 乘上 `keep = [1, 0.8]`，得到 `[0.4, 0.48]`。
- **上轮过门后的贡献**：上一轮读出来的消息 `[−0.5, 0.5]` 乘上 `gain = [0.4, 0.2]`，得到 `[−0.2, 0.1]`。
- **两路相加就是最终输入 x′**：`[0.4, 0.48] + [−0.2, 0.1] = [0.2, 0.58]`。

现在把两路各自往最终方向 `x′ = [0.2, 0.58]` 上做投影，看它们各占多少份额（分母都是 `0.2² + 0.58² = 0.3764`）：

$$
\begin{aligned}
s_{\text{prev}} &= \frac{(-0.2)(0.2)+(0.1)(0.58)}{0.2^2+0.58^2}
=\frac{-0.04+0.058}{0.3764}
=\frac{0.018}{0.3764}\approx 4.8\%,\\
s_{\text{curr}} &= \frac{(0.4)(0.2)+(0.48)(0.58)}{0.2^2+0.58^2}
=\frac{0.08+0.2784}{0.3764}
=\frac{0.3584}{0.3764}\approx 95.2\%.
\end{aligned}
$$

一眼就能看出为什么上一轮消息最后只占 **4.8%**（本轮占剩下的 **95.2%**，两项刚好凑满 100%）：
1. 它先被较小的门控 `gain = [0.4, 0.2]` 缩了一圈；
2. 更关键的是，它在第一维是 `−0.2`，而最终向量 `x′` 第一维是 `+0.2`，相当于在第一维**往反方向拽了一把**（贡献 `−0.04`），几乎把第二维往正方向推的 `+0.058` 抵消掉了，净贡献只剩 `0.018`。

这样也就不会把表里的 **75%** 和这里的 **4.8%** 混为一谈了：**75%** 只是「上一轮那两块里，B3 占 B2 和 B3 的权重比例」（好比一道配菜里某样食材占了 75%）；而 **4.8%** 是「整个上一轮消息（B2 和 B3 合在一起）过了门控后，在最终输入 x′ 里实际占到的贡献比例」（好比整道配菜只占这顿饭总热量的 4.8%），两者的分母完全不是一回事。

最后补一句：这种拆解本质上是「事后算账」——先把这一次前向实际算出来的读取权重和门控锁死，再把各来源的贡献摊开。它不能直接等价于「把 L18 从模型里删掉，输出只会变 22%」：因为真把 L18 删掉，B3 的 RMS、softmax 权重和门控值全都会跟着变，必须老老实实重跑一次前向才能看到真实影响。

### Goodfire 在权重里看到了什么
{: #goodfire}

[Goodfire](https://www.goodfire.com/research/interpreting-inkling-2-mini/) 在模型里数出了 56 组 depth-wise reader（Attention 31 组、MoE 24 组、最后输出 1 组）和 48 组跨轮 reader（中间 12 层每层各有 Q、K、V、MoE 四组）。因为循环是复用的同一套权重，展开后虽然算了 48 步，可别把 reader 数量也顺手乘三。

从统计结果看，本轮读取普遍偏爱离得近的层；而到了第二、三轮的每个 Block 开头，跨轮读取则明显偏向了上一轮的 Block 3。既然跨轮读取只有 B2 和 B3 两个候选，直接拿它们的 softmax 权重做个比值，分母就自然消掉了：

$$
\log\frac{\beta_{3,s}}{\beta_{2,s}}
=\frac{u_s^\top(\hat v_3-\hat v_2)}{\sqrt d}.
$$

顺着这个式子，把右边的点积按维度拆开，就能直接揪出到底是哪几个维度把注意力拉向了 Block 3。Goodfire 在那 400 篇 FineWeb 文档的 13,233 个 token 上一查，发现**第 2027 维**特别扎眼——它在前两轮的 L18 会突然飙高。到了第二轮 L13，光这一维自己，就分别贡献了 Q、K、V、MoE 四个 reader 打分差的约 17%、11%、19% 和 6%（当然，这是对打分差的贡献，不能直接等同于对最终模型准确率的贡献）。

另一个大家很关心的问题是：能不能在每一轮中途偷看一眼，知道模型已经想到哪儿了？Goodfire 对比了三种常见的「偷看」方式：

| 读法 | 怎么把中间状态翻译成词表分布 |
| --- | --- |
| Logit Lens | 直接套上最后一层的词表投影 |
| Tuned Lens | 先学一层仿射变换，尽量把中间状态对齐到最终分布 |
| Coda Lens | 让中间状态先过一遍模型自带的末尾六层，再进输出头 |

他们统计了最终要输出的那个 token 有没有挤进前 50、分到了多少概率。结果很符合直觉：直接硬投（Logit Lens）要到每轮快收尾时才比较看得清，后两种经过「翻译」的方法则能更早把答案读出来。不过，能提前把答案读出来，跟真正证明模型在每一轮里执行了某一步具体算法，中间还是隔着一段距离的。

## 训练过程和消融实验
{: #training}

在 [官方报告](https://thinkingmachines.ai/news/inkling-2-mini/) 里，跟 Loop 最直接相关的消融实验，是把同样的 12 层分别放在不同位置循环三次——一组循环中间层（L7–18），另一组循环靠后的层（L13–24）。花同样的训练算力，28 项评测里有 27 项都是循环中间层赢了。

训到第 2,000 步时，作者估算了一下：普通不循环的模型要想追到同样的 loss，对照循环 L7–18 需要花 **1.51–1.91 倍**的训练算力，对照循环 L13–24 则需要 **1.24–1.36 倍**（区间来自三项评测）。不过这里算的是训练算力收益，推理时到底划算不划算还得单算。

另一组实验对比的是裁减专家之前的两个版本：无循环版本实际少花了 7.5% 的训练算力，但如果拿无循环模型的 scaling law 往外推，要追平循环版本的验证损失，预计得花后者的 1.5 倍以上。一个说的是实际花了多少，一个说的是追平得花多少，别把这两个数混着减。

梳理整个训练流程时，有个细节很容易搞混——里面其实做了**两次蒸馏**，但干的事完全不同，一次是为了给剪枝「疗伤」，另一次是在后训练做对齐：

- **专家裁剪（Pruning）**：一开始每层有 384 个专家，每次选 8 个。Midtraining 期间按各层专家的实际使用频率，只留下最常用的 128 个，依然是每次选 8 个。
- **恢复训练（Healing）**：砍完专家后，用更大的 Inkling 教师模型生成的蒸馏数据再训 1T token。按作者的说法，性能恢复到了剪枝前的水平（具体的蒸馏损失形式报告里没细说）。
- **后训练**：先做 SFT，再跑 2,000 步、共 2.2T token 的 RL。这一阶段也用到了 on-policy distillation 做对齐，和前面剪枝后的恢复蒸馏是两码事。
- **低精度前向**：从预训练一直到 RL，专家层的前向都直接跑在低精度下——前 20 层用 NVFP4，最后 4 层用 MXFP8（注意这里说的只是专家层前向，不代表反向传播和梯度累积也全用 FP4）。

按 TML 的定义，剪枝把稀疏度从 384/8 = 48 降到了 128/8 = 16。因为每次激活的还是 8 个专家，这一步省下的主要是存权重的空间，单次前向的 MoE 计算量并不会跟着砍成三分之一。我觉得更值得留意的反而是长尾小众任务：按频率裁掉的专家，说不定刚好就是负责冷门知识的，总体指标恢复了，并不保证这些边角任务全都救回来了。

对精度实现感兴趣的，可以对照看 [4-bit 训练说明](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/) 和 [公开权重配置](https://huggingface.co/thinkingmachines/Inkling-2-Mini)。不过 Mini 还有不少关键细节没公开，比如预训练总 token 数、具体从哪一步开始引入 Loop、不同任务的 RL 权重，以及蒸馏时 KL 散度的方向。

### 正式版的几项成绩
{: #bench}

从 [发布文章](https://thinkingmachines.ai/news/inkling-2-mini/) 里摘几行代表性的成绩。前两项代码评测用的是 `mini-swe-agent v2.4.6`，BrowseComp 和 DeepSearchQA 则注明 Mini 在评测时开了上下文压缩（这当然不代表训练时也用了同一套压缩流程）。

| Benchmark | Inkling 2 Mini | Qwen3.8-27B |
| --- | ---: | ---: |
| DeepSWE v1.1 | 48.2% | 42.2% |
| SWE-bench Pro v2 Hard | 77.9% | 73.8% |
| BrowseComp | 79.0% | 61.6% |
| DeepSearchQA | 85.3% | 79.7% |
| MRCR v2 · 8 needles · 256K–512K | 46.4% | 38.0% |
| MMMU Pro | 74.9% | 76.3% |

不过拿这张表直接做减法，其实是算不出 Loop 本身带来多少收益的——两个模型的训练数据、工具链和评测配置都不一样。要想尽量控制变量，还是得看下面这个「同一套权重跑不同轮数」的实验。

## 同一份权重跑不同轮数
{: #passes}

正式版 Mini 锁死了只跑三轮。想看多跑或少跑几轮有什么变化，得看 TML 放出的另一个研究版 checkpoint：[TML-d24-varloop-research](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/)。它和 Mini 共享预训练以及第一阶段 midtraining，之后按 `1∶2∶6∶2∶1` 的比例把 1 到 5 轮混在一起训，最后的 RL 后训练则固定只跑 3 轮。也就是说，**3 轮在 midtraining 里就占了一半权重，RL 更是全在 3 轮下训的**——读后面所有曲线时，脑子里最好一直挂着这个前提。

先看「不让模型写 CoT」时的表现。Think Fast 这个基准用「人类做这道题要花多少秒」来刻画难度。在部分任务上，模型能有五成把握答对的题目难度，从跑 1 轮时的 16 秒拉高到了跑 3 轮时的 37 秒；再往后加轮数，整体提升就不太明显了。

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/n-hop.png' | relative_url }}"><img src="{{ '/assets/images/loop/n-hop.png' | relative_url }}" width="1320" height="944" alt="N-Hop Lookup。横轴是查表次数，颜色越深，模型执行的轮数越多。"></a>
  <figcaption>N-Hop Lookup。横轴是查表次数，颜色越深，模型执行的轮数越多。 图源：<a href="https://thinkingmachines.ai/news/inkling-2-mini/">Thinking Machines Lab, Introducing Inkling 2 Mini</a></figcaption>
</figure>

所有测试里我最喜欢这道多跳查表题（N-Hop Lookup）：给模型几张映射表，从 A 出发，拿每次查到的值当作下一次查询的 key，顺着一路往下追，比如：

~~~text
A → F → C → H → D → B
~~~

盯住图里横轴等于 4（连查 4 次）的位置，差距一眼就能看出来：只跑 1 轮时正确率已经跌到接近瞎猜，跑 3 轮还能稳在六成多，跑 5 轮直接拉到将近九成。再往右看 6 跳，跑 10 轮甚至还能比 5 轮再高出一截——别忘了，这个模型训练时最多只见过 5 轮，推理时硬让它多转几圈，在这类规整的串行推理题上居然真的泛化出去了。

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/token-efficiency.png' | relative_url }}"><img src="{{ '/assets/images/loop/token-efficiency.png' | relative_url }}" width="1984" height="834" alt="GPQA Diamond 和 DeepSWE。横轴是平均推理 token 数，采用对数刻度。"></a>
  <figcaption>GPQA Diamond 和 DeepSWE。横轴是平均推理 token 数，采用对数刻度。 图源：<a href="https://thinkingmachines.ai/news/inkling-2-mini/">Thinking Machines Lab, Introducing Inkling 2 Mini</a></figcaption>
</figure>

放开让模型写 CoT 之后，读上面这两张图得同时看横纵坐标。横轴是平均消耗的推理 token 数，纵轴是正确率；蓝线代表同一个研究版模型在不同轮数下的表现，红色菱形是正式版 Mini。要看多跑几轮有没有用，得在几条蓝线之间比：曲线整体往上抬，说明**在差不多的 token 预算下，模型能答对更多题**。

举个具体的例子：如果硬性规定每道题都写满 2,000 个 token，正确率从 60% 涨到 70%，说明模型把同样的预算用得更值了，但并不等于它自己就会少写字——至于放手让它自由发挥时会写多长，报告里是分开统计的。分任务来看，TML 在 GraphWalks BFS、MRCR v2 这类多跳和长上下文任务上看到了很明显的收益，而在 SimpleQA Verified 这种纯考死记硬背的闭卷事实题上，多循环几遍几乎没太大变化。

## 关于 Loop 缩短 CoT 的疑问
{: #cot}

还是拿查表来举例：查 A 得 F，查 F 得 C，查 C 得 H。现在问从 A 开始连查三次，最后是谁？

如果允许模型写思维链（CoT），它可以老老实实地把 F 和 C 写到草稿纸上，每次拿刚写下的字接着往下查。那如果我让 Transformer 中间那几层连着跑三遍、每遍查一次，是不是就能把中间那两个草稿 token 省掉，直接吐出 H？

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/lookup.svg' | relative_url }}"><img src="{{ '/assets/images/loop/lookup.svg' | relative_url }}" width="680" height="270" alt="三次查表的两种做法。上面把 F、C 写进序列，下面假设模型能把它们存在隐状态里，只输出 H。这是一个可能的算法。"></a>
  <figcaption>三次查表的两种做法。上面把 F、C 写进序列，下面假设模型能把它们存在隐状态里，只输出 H。这是一个可能的算法。</figcaption>
</figure>

| 指标 | 1 轮 | 3 轮 | 5 轮 |
| --- | ---: | ---: | ---: |
| 平均推理 token | 3,703 | 1,731 | 1,661 |
| 每句平均词数 | 8.9 | 8.7 | 8.7 |
| 英语词典覆盖率 | 94.6% | 94.5% | 94.4% |
| 犹豫或修正标记次数 | 9.7 | 3.9 | 3.6 |
| 每千 token 的标记次数 | 2.62 | 2.25 | 2.17 |

这张表摘自 [TML 的 CoT 分析](https://thinkingmachines.ai/news/inkling-2-mini/)，只统计了 GPQA Diamond 上 **1 到 5 轮全都答对**的那批题（最后一行是我拿上面两行的均值顺手除出来的）。

从 3,703 个 token 掉到 1,661 个，确实砍掉了一半还多。但看到这个数字，我心里一直有个问号：**凭什么多跑几轮，模型就会「自觉」把中间步骤省掉不写呢？**

从表达能力上讲，这当然做得到——[Reasoning with Latent Thoughts](https://arxiv.org/abs/2502.17416) 就给过构造，说明 T 轮循环理论上可以模拟 T 步 CoT。放到查表题里也很直观，隐状态记住当前走到哪儿，每轮查一步，最后直接写答案就行。**问题出在训练目标上**：如果训练数据里每一步都写得清清楚楚，我们照常做 next-token prediction，模型一旦胆敢「跳步」，反而会被 loss 狠狠扣分。

比如标准答案是 `F、C、H、D、B`。刚写完 F，下一个标准标签就是 C。就算模型在内部循环里早就一口气算到了 H，只要它因此把输出 C 的概率从 0.9 降到 0.1，当前这一步的交叉熵损失就会凭空多出 ln 9。

### 把训练目标写出来

把这件事写进公式里看得更明白。记前缀为 c，循环次数为 K，把中间那堆循环层连同跨轮消息更新打包简写成 F：

$$
h^{(0)}=E(c),\quad h^{(k+1)}=F_\theta(h^{(k)},c),\quad
p_K=\mathrm{softmax}(W_o h^{(K)}).
$$

假设训练时循环次数按分布 π 随机抽，x 是题目，y 是带完整推导过程的标准答案：

$$
\mathcal L=-\mathbb E_{(x,y)}\mathbb E_{K\sim\pi}
\sum_t\log p_K(y_t\mid x,y_{<t}).
$$

只要抽到的轮数和样本本身无关，那么面对同一个前缀 c，不管今天抽到跑几轮，训练数据里下一个 token 的目标分布 q 都是完全一样的。把交叉熵拆开，这一步的期望损失就是：

$$
\mathcal L_c=H(q)+\sum_k\pi_k\,D_{\mathrm{KL}}(q\Vert p_k).
$$

如果模型容量足够大，最优解其实是让**每一个深度 k 都去拟合同一个 q**。当然，实际模型是共享参数的，不同轮数拟合得肯定有好有坏；但我想指出的核心很简单：**光在训练时把循环轮数随机化，目标函数里并没有凭空多出一条「多跑一轮就可以少写一步」的指令。**

顺便说一句，中间那几轮当然是有梯度的。就算只在最后一轮后面接预测头，共享参数收到的梯度也是每一轮贡献的累加：

$$
\nabla_\theta\ell=\sum_{k=0}^{K-1}
\left(\frac{\partial F_\theta(h^{(k)},c)}{\partial\theta}\right)^\top
\nabla_{h^{(k+1)}}\ell.
$$

式子里对参数求偏导时固定当轮输入，后面的状态梯度已经把后续各轮的传导都包进去了。这套梯度确实能教会模型怎么把最后的预测做准——但具体到查表题，到底该在第几轮算出 C、要不要把 C 藏进隐状态里，普通的 NTP loss 压根没管。

### RL 有没有惩罚长度？
{: #reward}

那后训练的 RL 呢？如果只看最终答案对不对给分，写 500 个 token 答对跟写 2,000 个 token 答对，拿到的任务奖励其实是一样的。当然，实际跑 RL 时还有最大长度截断、采样分布这些因素，而且写得越啰嗦越容易在半路算错，这些都会间接把长度往短里压。因为 TML 没把奖励函数的每一项都公开，我也没法一口咬定他们完全没加长度偏好。

如果训练时本来就想让模型按 `effort` 档位来控制回答长短，奖励函数大概会长成下面这样（e 是 effort，L 是推理长度，系数仅作示意）：

$$
R(y,e)=R_{\rm task}(y)-\lambda(e)\,L_{\rm CoT}(y).
$$

这就说得通了：同样答对拿 1 分，少写 100 个 token 就能多保住 100λ 的奖励。这时候两边正好配成一对——**Loop 给模型提供了「每个 token 多算几步」的能力，而长度惩罚给了它「尽量少写废话」的动机**。只不过 Mini 和研究版到底有没有上这个惩罚、系数给了多大，目前公开资料里都没写明。

### 到底少写了些什么

重新盯着上面那张 GPQA Diamond 的表看，会发现一个很耐人寻味的数字：从 1 轮到 5 轮一共省下了 2,042 个 token，但其中 **1,972 个在 1 轮到 3 轮之间就已经省完了，整整占了 96.6%**——别忘了，3 轮刚好就是后训练做 RL 时的固定轮数！从 3 轮再加到 5 轮，平均只多省了 70 个 token（大约 4%）。很可惜表里只给了均值，看不到这 70 个 token 在不同题目上到底是怎么分布的。

TML 给的解释是模型「少走了弯路」。报告里举了一道算星期几的题，中间要算 80 除以 7 的余数：1 轮模型第一次就给算错了，后面自己回头验算才改回 3；如果 5 轮模型上来一次就蒙对了，后面那一大段自我纠错自然就省掉了。这个解释听上去非常合理——哪怕模型根本没打算「压缩 CoT」，光是每一步算得更准、少犯低级错误，写出来的草稿就会短一大截。

不过我顺手拿表里的数字算了一笔账：像 “wait”、“actually”、“hmm” 这类犹豫和修正词，绝对出现次数确实少了约 63%，但因为整段草稿本身就短了一半多，折算成**每千 token 的出现频率，其实只降了大约 17%**。而且光数这几个词，也没法知道一次算错究竟拖累模型多写了几行字。

这还牵扯到另一个很现实的问题：CoT 变短之后，我们还能不能靠读草稿看懂模型是怎么想的？表里句长和词典覆盖率几乎没变，说明文字读起来还是挺正常的人话；至于模型有没有把关键推理步骤藏进隐状态里没写出来，光看这两项表面统计是查不出来的。

再补一个采样偏差的细节。那道日期题的原题是「平年 3 月 1 日星期二，求 5 月 20 日星期几」（相隔 31 + 30 + 19 = 80 天，余 3，答案星期五），1 轮用了 582 个 token，5 轮只用了 240 个。但前面那张统计表的前提是「1 到 5 轮全都答对」——也就是说，那些多跑几轮才做对、或者多跑反而做错的题，已经被悄悄筛掉了。

另外，TML 还在 LinuxArena 上测过监督模型漏掉异常行为的比例，在他们那套设置下，并没有观察到「轮数越多越难监控」的单调趋势。不过模型毕竟是在 3 轮下做的 RL，换个训练深度或者换个奖励函数还会不会这样，现有实验还回答不了。

### 有哪些工作直接给了监督

如果不想指望模型在标准 NTP 或 RL 里「自发」把步骤藏进隐状态，学术界也有几条直接给监督的路子：

- [LOTUS](https://arxiv.org/abs/2606.31779)：先预留出一组 latent 位置反复循环更新，再拿标准 CoT 里的 token 对这些位置算交叉熵。注意它对齐的是预留出来的「位置」，别简单理解成第 k 轮循环就对应第 k 步推理。
- [LLoCoT](https://arxiv.org/abs/2610.11472)：从显式 CoT 里抽出连续表示，直接拿去监督多轮更新后的隐状态，同时联合训练最终答案的预测。
- [Step Dropout](https://arxiv.org/abs/2612.01625)：思路特别直接，就是把完整 CoT 和随机挖掉几步的 CoT 混在一起训。拿前面的查表题来说，有时候 F 后面直接就是 H，逼着模型学会中间没写出 C 的时候怎么接着往后算。这个招数其实跟 Loop 架构本身是解耦的，完全可以分开研究。

## 想做的实验和参考资料
{: #reading}

### 把轮数和长度惩罚拆开
{: #ablation}

如果让我自己补实验，我最想跑的是下面这个 2×2 矩阵——关键是 **1 轮和 3 轮要各自配对做 RL**，别只训一个 3 轮模型然后推理时硬改轮数：

| 训练和推理轮数 | 无长度惩罚 | 有长度惩罚 |
| --- | --- | --- |
| 1 | A | B |
| 3 | C | D |

- **比 A 和 C**：完全不给长度惩罚时，多跑 3 轮到底能不能在同等正确率下把 CoT 写短？
- **比 B 和 D**：明确把 token 成本写进奖励后，3 轮多出来的内部计算能不能帮上大忙？
- **比 (A vs B) 和 (C vs D)**：分别看 1 轮和 3 轮对长度惩罚有多敏感，两组差值再一减，就能看出循环本身到底有没有放大省 token 的效果。

做这四组时，预训练和 midtraining 数据、采样方式和 RL 任务得尽量对齐，而且最好按「等训练 FLOPs」和「等训练 token 数」各跑一套；推理评测也分「等准确率」和「等计算预算」两个口径。汇报结果时别只报全部答对的交集，把全量结果以及「都对 / 只有 1 轮对 / 只有 3 轮对 / 都错」四类拆开，顺手把回溯次数、单 token 和总 FLOPs、KV 峰值和延迟一并记下来。

要是抽得出空，我想先拿前面那个查表题做三个轻量小实验（下面这些目前都还只是想法，还没跑）：

1. **拆解查表草稿**：随机打乱节点名和表格顺序，固定同一个 checkpoint 跑 1、2、3、5 轮。把草稿里的正常查表、回头重查、直接跳步分开计数；除了总准确率，再在共同答对的题上算逐题长度差和配对置信区间。
2. **对照训练配方和纯加深网络**：在同一个骨干上，分别试完整 CoT、随机删步、只给答案，以及给中间轮加辅助预测头，RL 阶段再对照加不加长度惩罚。同时对齐训练算力，拉一个展开深度一样但**不共享权重**的普通深层模型作对照，看看是不是单纯把网络做深了也能省掉这么多字。
3. **跨轮消息干预（Patching）**：构造两条不相交的查表路径，在某一轮把作答位置的跨轮消息（message）互换，看模型后面会不会顺着另一条路查下去；再试两条中途汇合的路径，分别在汇合前和汇合后交换——如果隐状态只存了「当前节点」，汇合后再换影响应该小得多（顺便换一下无关位置作对照）。

最后还有一笔很现实的算力账。按研究版模型卡的数据，跑 1、3、5 轮时每个 token 的等效激活参数量分别大约是 3.4B、5.4B 和 7.4B。乘上前面那张表里的平均推理长度，跟 1 轮比一比总权重激活量：

$$
\frac{1731\times5.4}{3703\times3.4}\approx0.74,\qquad
\frac{1661\times7.4}{3703\times3.4}\approx0.98.
$$

单按推理阶段的权重激活量粗算，5 轮省下来的 token 几乎全被多跑的那几轮给吃回去了，反倒是 3 轮最划算（约省 26%）。当然，真实部署快不快还得把 prefill、attention、访存带宽和并行效率都算进去，实测首 token 延迟、解码吞吐和端到端总耗时才作数。

### 还想查的几个问题
{: #open-questions}

- 随着模型规模和任务类型变化，最划算的轮数会跟着变吗？能不能像 MoR 那样学一个自适应停止条件，把多跑几轮的算力留给真正难的 token？
- 按输入长度和 reasoning effort 分组，把每个 reader 的权重、`keep` 和 `gain` 录下来；把上一轮 Block 2 的消息单独掐掉，看看有哪些层其实光靠 Block 3 就能照常工作。
- 对比剪枝前、刚剪枝完和 1T token 恢复训练后的长尾任务表现；解码时同步记下每轮的激活峰值和 KV 占用，看清真正的显存瓶颈在哪。
- 留意 Mini 后续会不会公开 SFT/RL 配比、StableReinforce、OPSD，以及上下文压缩训练的具体实现。

回到标题的问题：Loop Transformer 真的能替代 CoT 吗？目前能确定的是，多跑几轮确实能让模型在不打草稿时查更长的表，也能在固定 token 预算下把部分任务的正确率抬高。但至于 GPQA 上省掉的那 2,042 个 token，到底有多少是因为算得更准、少走了弯路，又有多少是真的把必要步骤压缩进了隐状态里——靠现在公开的数据，我还分不出来。

### 其他几篇放在一起看的论文

- [Universal Transformers](https://arxiv.org/abs/1807.03819)：早期沿深度共享参数和自适应停止（ACT）的代表作。
- [Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171)：固定权重，推理时动态增加循环深度来扩展测试时算力。
- [Internalizing Chain-of-thought into Looped Transformers](https://arxiv.org/abs/2610.25998)：分析有限精度下，循环次数、上下文长度和输出 token 数之间的理论权衡。
- [Inkling 2 Mini 模型卡](https://thinkingmachines.ai/model-card/inkling-2-mini/) 和 [可变轮数研究版模型卡](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/)：查参数和配置时注意分清这两个版本。

## 补记：MoR 怎么决定跑几轮
{: #routing}

Inkling 2 Mini 给所有 token 都固定跑 3 轮，而 [Mixture-of-Recursions (MoR)](https://arxiv.org/abs/2507.10524) 更进一步，允许不同的 token 跑不同的轮数。这里顺手记一下它给 token 分配轮数的两种方式：

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/routing.svg' | relative_url }}"><img src="{{ '/assets/images/loop/routing.svg' | relative_url }}" width="680" height="276" alt="每列是一个 token，下标表示轮数。沿着一列往下看，就知道这个位置跑了几轮。"></a>
  <figcaption>每列是一个 token，下标表示轮数。沿着一列往下看，就知道这个位置跑了几轮。</figcaption>
</figure>

<span id="hierarchical-filtering"></span>

- **Expert-choice（逐轮淘汰）**：第一轮所有 token 都跑；到第二轮时，从里面挑出 b、c、e、f 继续跑；第三轮再只给这四个打分，最后留下 c 和 f。像 a 这样第一轮就被筛掉的，后面就不会再复活，直接保留它第一轮算完的结果。
- **Token-choice（进门定死）**：一进循环就直接决定每个 token 总共要跑几轮。图里六个 token 一开始就被分别标上了 `[1, 2, 3, 1, 2, 3]`。虽然两种方法最后画出来的图可以长得一模一样，但只有 Expert-choice 会在下一轮开始前重新审视中间状态。

### 参数共享的几种写法
{: #sharing}

假设手里有 3 层 Transformer 权重，叫作 A、B、C，每层复用 3 次，展开都是 9 层计算。按复用顺序不同，常见有这四种排法（表里的 I 和 O 是额外留出来的首尾输入/输出层，各只用一次）：

| 共享方式 | 前向顺序 |
| --- | --- |
| Cycle | ABC ABC ABC |
| Sequence | AAA BBB CCC |
| Middle-Cycle | I · ABC ABC ABC · O |
| Middle-Sequence | I · AAA BBB CCC · O |

平时大家聊的 Loop 一般指第一和第三种。[MoR](https://arxiv.org/html/2507.10524v3) 把这四种都比了一遍，后面的主力实验选的是 **Middle-Cycle**。Inkling 2 Mini 走的也是这个思路，把首尾单独留了出来，只不过它前后各留了 6 层。

### 第六次计算，用的是哪一层？
{: #sharing-example}

顺着上面的例子稍微写实一点：模型里只存了 A、B、C 三份权重，每份用 3 次，一共算 9 次。把这 9 次计算排成一排，同一个字母出现三次，代表三次都复用同一套权重，只不过每次吃进去的是上一步刚算出来的新结果：

| 第几次计算 | 1 | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 从 0 开始的编号 ℓ | 0 | 1 | 2 | 3 | 4 | **5** | 6 | 7 | 8 |
| Cycle | A | B | C | A | B | **C** | A | B | C |
| Sequence | A | A | A | B | B | **B** | C | C | C |

看第 6 次计算就能分清两种排法：**Cycle** 是按 `A → B → C` 一圈一圈绕，第 6 次正好绕到第二圈末尾，用的是 **C**；**Sequence** 是先把 A 连用三遍、再把 B 连用三遍，所以第 6 次还在用 **B**，直到第 7 次才换到 C。

写成代码索引也非常直白：把 A、B、C 编号成 `0、1、2`。如果有 N 份独立权重、每份用 R 次，展开后一共算 L = N × R 次。第 6 次计算对应的 0-based 下标是 ℓ = 5：

- **Cycle 看的是「这一圈走到第几个」**：每 N 步绕回开头，直接取余就行。这里 `5 % 3 = 2`，对应 C。
- **Sequence 看的是「已经用完几份权重了」**：每 R 步换下一份，直接整除就行。这里 `5 // 3 = 1`，前面只用完了 A，所以对应 B。

这里因为 N 和 R 碰巧都是 3，容易把除数搞混。换个不对称的例子就清楚了：假如 A、B、C 各只用 **2** 次，Cycle 是 `ABC ABC`，每 **3** 步回一次 A，代码是 `ℓ % 3`；Sequence 是 `AA BB CC`，每 **2** 步换一份权重，代码是 `ℓ // 2`。

至于 **Middle-Cycle**，就是在原来 9 次计算的前后各包一层，变成 `I → ABC ABC ABC → O`。I 和 O 各有独立权重、各只算一次，所以总共存了 **5 份权重**，前向一共算 **11 次**。给中间循环部分算下标时，跳过开头的 I，从第一个 A 开始重新从 0 编号就行；Middle-Sequence 也同理，只是把中间换成 `AAA BBB CCC`。
