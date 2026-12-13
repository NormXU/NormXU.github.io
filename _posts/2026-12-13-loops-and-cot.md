---
layout: post
inkling: true
cover: loop
thumbnail: loop-thumb
title: "Can Looped Transformers Really Replace Chain of Thought?"
description: "Walk through all 48 frames of Goodfire’s Inkling 2 Mini diagram, from attention residuals and cross-loop gates to whether looping actually shortens CoT."
date: 2026-12-13 10:00:00 +0800
lang: en
tags: [LLM]
pair: /loops-and-cot/
permalink: /loops-and-cot/
---
**Looped architectures** have suddenly become one of the hottest bets in LLM design. More new models are leaning into recurrence, and word around the community is that frontier models like Astra and Fable are already using loops under the hood. Closed models don't let us look inside, so if you actually want to understand how a looped Transformer ticks, you need a strong open-weight model to take apart. **Inkling 2 Mini** is exactly that—open weights, competitive benchmarks, and paired with a detailed mechanistic write-up from Goodfire—making it an ideal specimen for studying loops from the ground up.

The first time I watched [Goodfire's animation](https://www.goodfire.com/research/interpreting-inkling-2-mini/), I kept scrubbing back and forth between frames 18 and 19. We just finished layer 18 (L18), and on the very next frame we're suddenly back at L7. So what's actually different the second time around?

This is the easiest part of the architecture to misremember. Intuitively, you might picture a loop as piping L18's output straight back into L7—but Inkling 2 Mini doesn't work that way. **On pass two, L7 re-reads the same embedding and prelude it saw on pass one, and separately pulls in the two finished block sums left behind by pass one.** The cleanest way to see how those two streams combine is to pick a single token and walk through the attention and MoE sublayers one step at a time.

- [Frame viewer](#trace) · [Counting 48 steps](#inkling) · [Pass boundaries](#boundary) · [From coda to logits](#coda)
- [Three kinds of attention](#residual) · [L8 by hand](#worked) · [Pseudocode](#forward) · [Where 52% comes from](#attribution) · [Coordinate 2027](#goodfire)
- [Training](#training) · [Variable passes](#passes) · [Can loops replace CoT?](#cot) · [MoR appendix](#routing)

## Goodfire, frame by frame
{: #trace}

Start by getting your bearings on the diagram below: the black outline highlights whichever layer is currently reading its input; black arrows pull from sources already computed in the current pass, while teal and orange arrows reach back to B2 and B3 from the previous pass; and the numbers inside the blue cells show each layer's average contribution to that input. One easy trap to avoid: the percentage next to an arrow is the **whole block's** share, which already includes all the individual layers inside that block—don't add them twice.

The original GIF jumps every half second, which is way too fast to follow. Here the viewer starts paused so you can scrub the slider or step through with the arrow buttons, with a short reading note beside every frame. Keep in mind that frames labeled `Q` only show the query branch; K, V, and the MoE each have their own readers, so you can't copy these percentages straight over to them.

The read/write table underneath is generated from the equations in Goodfire's appendix. The shorthand is simple: `E` is the embedding, `B` is a completed block, `S` is the running partial sum of the block currently being computed, and `S′` is that same partial sum right after attention writes and before MoE does. The percentages come from the original figure while the table lists every *available* source, so a `0%` label usually just means a tiny value rounded down—the edge is still live in the graph.

{% include inkling.html %}

## Inside Inkling 2 Mini
{: #inkling}

[Goodfire's animation](https://www.goodfire.com/research/interpreting-inkling-2-mini/) traces Mini across 48 frames, one per layer application. Because the middle section repeats three times, frame 19 is actually L7 on pass two, and you don't reach L19 itself until frame 43.

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/inkling-loop.png' | relative_url }}"><img src="{{ '/assets/images/loop/inkling-loop.png' | relative_url }}" width="1320" height="1042" alt="Each pass through the two middle blocks can read the prelude."></a>
  <figcaption>Each pass through the two middle blocks can read the prelude. Source: <a href="https://thinkingmachines.ai/news/inkling-2-mini/">Thinking Machines Lab, Introducing Inkling 2 Mini</a></figcaption>
</figure>

| Component | Layers | Passes |
| --- | --- | ---: |
| Prelude | 1–6 | 1 |
| Block 2 | 7–12 | 3 |
| Block 3 | 13–18 | 3 |
| Coda | 19–24 | 1 |

The checkpoint only stores 24 physical layers, which unroll into 6 + 12 × 3 + 6 = 48 layer applications. Total parameter count is 26.4B: a single straight-through pass activates roughly 3.4B parameters per token, and counting the two extra middle passes brings effective weight activations up to 5.4B per token. Every MoE layer routes to 8 of 128 experts, and sequence attention mixes local-window and global layers.

If all 48 frames feel overwhelming on a first pass, jump straight to these checkpoints:

| Frames | Where to look | What happens next |
| --- | --- | --- |
| [1](#mini-1) → [6](#mini-6) | Bottom left, B1 | Finish the prelude once; all three loop passes can read it directly |
| [7](#mini-7) → [18](#mini-18) | Left column, bottom up | First run through B2 and B3, with no prior pass yet |
| [19](#mini-19) → [20](#mini-20) | Middle column, L7 and L8 | L7 gets cross-loop messages; L8 also sees current-pass L7 |
| [25](#mini-25) → [30](#mini-30) | Middle B3 | Reads current completed B2 alongside previous B2 and B3 |
| [31](#mini-31) → [42](#mini-42) | Right column | Reuses L7–18 weights, swapping in pass two's messages |
| [43](#mini-43) → [48](#mini-48) | Top right, B4 | Coda reads final B2 and B3 directly and exits the loop |

To see what reusing the same weights actually changes across passes, click back and forth between [frame 8](#mini-8), [frame 20](#mini-20), and [frame 32](#mini-32). All three are L8, yet current-pass L7's share drops from 84% to 52% and then 50% as cross-loop input joins the mix (of course, that's a shift in relative share, not evidence that L7's raw output shrank by half).

Here are the main specs from the [model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) and [Goodfire's appendix](https://www.goodfire.com/research/interpreting-inkling-2-mini/) for quick reference:

| Property | Production Mini |
| --- | --- |
| Release and license | November 20, 2026 · Apache 2.0 |
| Hidden size | 2,304 · 6 layers per block, attention then MoE in each layer |
| Modalities | ViT encodes images into the shared space; decoder jointly processes image and text tokens and emits text |
| Context window | Up to 1M tokens |
| Weights | ~20 GB in mixed NVFP4 and MXFP8 (runtime KV cache and activations are extra) |

### Frames 18 → 19 · What survives a pass boundary?
{: #boundary}

Start at [frame 18](#mini-18). The black box sits on L18 right before it reads its input. At this moment it can see `E`, `B1`, the completed `B2` from pass one, and the partial sum `S3` accumulated by L13–17. In other words, pass one's `B3` is still missing its last two writes—only after L18's attention and MoE finish writing do we freeze pass one's `(B2, B3)` as a saved pair.

Step forward to [frame 19](#mini-19). As pass two begins, the working sums `S2` and `S3` reset to empty, while that saved `(B2, B3)` pair from pass one stays untouched. L7 on pass two now reads along two paths:

| Path | Available sources | What's special about this frame |
| --- | --- | --- |
| Black (depth-wise) | E and B1 | L7 hasn't written yet, so pass two's B2 is still empty |
| Teal and orange (cross-loop) | B2 and B3 from pass one | Both blocks are complete, including L18's writes from pass one |

Quick sanity check on the numbers: the orange `69%` already includes the `40%` sitting on L18's row, so adding 69%, 17%, and 40% would double-count L18. The cleaner way to read it is that the entire previous-pass path accounts for about 86%, leaving roughly 14% for the current depth-wise read.

### Frames 20 → 25 · When can we overwrite B2?

By [frame 20](#mini-20) (L8 on pass two), L7 has finished writing, so the black path picks up `S2`, while the cross-loop path still points at pass one's `B2` and `B3`. Four frames later, once L12 finishes in [frame 24](#mini-24), pass two's `B2` is complete.

If you're implementing this from scratch, it's super tempting to overwrite the old `B2` buffer right here—don't. [Frame 25](#mini-25) shows why: L13 reads **pass two's B2** along the black path and **pass one's B2** along the teal path at the exact same time. Both versions have to stay alive simultaneously. Even though the teal arrow rounds to `0%` in this frame, the edge is still in the computation graph. You only swap in the new `(B2, B3)` pair together after L18 finishes in [frame 30](#mini-30).

### Frames 42 → 48 · Leaving the loop
{: #coda}

Once L18 finishes pass three in [frame 42](#mini-42), [frame 43](#mini-43) moves into the coda at L19. From here on, the loop is over: the depth-wise read pulls `B2` and `B3` directly from pass three alongside `E` and `B1`, and with no fourth pass ahead, the cross-loop gate drops out.

Finally, stop on [frame 48](#mini-48). Remember that the outline highlights L24's **input**—L24 still needs to complete its attention and MoE writes to finish `B4`. After that comes one final five-source depth-wise read before computing logits:

$$
h_{\rm out}=\operatorname{DepthRead}(E,B_1,B_2^{[3]},B_3^{[3]},B_4),\qquad
\mathrm{logits}=\operatorname{Unembed}(\operatorname{RMSNorm}(h_{\rm out})).
$$

One easy thing to lose sight of: all 48 frames belong to **a single next-token prediction**. Stepping through frames changes the layer and loop pass, not the length of the sequence.

## Attention residuals and cross-loop messages
{: #residual}

In a standard Transformer, every sublayer simply adds its output into one flat residual stream. Inkling 2 Mini replaces that with block-wise accumulation plus learned, selective reads. [Goodfire's write-up](https://www.goodfire.com/research/interpreting-inkling-2-mini/) unpacks this cleanly—there are actually **three** distinct kinds of attention at play, and for the first two we hold the token position fixed. Let's walk through what happens as we compute the query input for L8 on pass two.

First, the block notation. Treat the normalized embedding as block 0; every other block starts at zero and sums only the outputs of its own six layers. Parentheses around ℓ mean the state **just before layer ℓ runs**, while square brackets around r mean the **completed result of pass r**:

$$
v_0=\operatorname{RMSNorm}(e_x),\qquad
v_i^{(\ell)}=\sum_{\substack{j\in B_i\\j<\ell}}
(o_{\rm attn}^{(j)}+o_{\rm moe}^{(j)}).
$$

So right as we enter L8, block 2 only holds L7's attention and MoE outputs—L8 hasn't run yet, and L9 obviously isn't there. When a new pass starts, this running sum resets to zero, while the finished block sums from the previous pass are kept on the side for cross-loop reads.

Call the set of blocks currently available to read S. **Depth-wise attention** uses a learned query vector q to score each available block and take a weighted mixture:

$$
\hat v_j=\frac{v_j}{\operatorname{RMS}(v_j)},\qquad
\alpha_j=\operatorname{softmax}_{j\in S}
\left(\frac{q^\top\hat v_j}{\sqrt{d}}\right),\qquad
x=\sum_{j\in S}\alpha_j\hat v_j.
$$

Notice that this softmax runs over *blocks*, not sequence positions. Even at a 1M-token context length, L8 still has only three current-pass sources to choose from. Also, this q is a learned reader parameter, distinct from the sequence-attention query Q we'll project a few steps later.

Putting the two block-level reads side by side makes the structure click:

- **Depth-wise attention** reads across the **current pass**. Entering L8 on pass two, it reads from the embedding, the completed prelude, and block 2's partial sum after L7.
- **Cross-loop attention** reads from the **previous pass**. Because both block 2 and block 3 finished in pass one, L8 on pass two can already pull in a representation that contains pass one's L18 output. Each of Q, K, V, and MoE has its own reader weights.

Indexing the branch by s and writing hats for normalized block vectors (suppressing the layer index), the cross-loop read looks completely symmetric:

$$
\beta_{j,s}=\mathrm{softmax}_{j\in\{2,3\}}
\left(\frac{u_s^\top\hat v_j^{[r-1]}}{\sqrt d}\right),
\qquad m_s=\sum_{j=2}^3\beta_{j,s}\hat v_j^{[r-1]}.
$$

Now we have two 2,304-dimensional vectors in hand: the current-pass read x and the previous-pass message m. To merge them, Inkling uses a low-rank gate: RMSNorm both vectors, concatenate them into 4,608 dimensions, project down through a 64-dimensional bottleneck z, and project back out to 2,304 dimensions separately for `keep` (κ) and `gain` (γ):

$$
\begin{aligned}
z &= P[\mathrm{RMSNorm}(x);\mathrm{RMSNorm}(m)],\\
\kappa &= 1-\tanh(Fz),\quad \gamma=\tanh(Gz),\\
x' &= \kappa\odot x+\gamma\odot m.
\end{aligned}
$$

It's a neat parameterization: `keep` spans (0, 2) and `gain` spans (−1, 1), and they don't have to sum to 1. That means the model can amplify or damp the current read, add the prior message, or even *subtract* components from the previous pass. When TML first enabled looping during training, they initialized `gain` to zero so the model started out behaving like a normal non-looped network and gradually learned to mix in cross-loop messages.

In column-vector shapes, P is 64 × 4,608 while F and G are each 2,304 × 64—a 64-dimensional bottleneck steering 2,304 coordinates. On pass one there's no previous message yet, so x goes straight through; from pass two onward, even L7 can immediately draw on what L18 computed at the end of the prior pass.

### Working through Q at L8 on pass two
{: #worked}

Formulas are much easier to trust once you push actual numbers through them. Let's shrink the hidden dimension to 2 and make up a clean toy example (assuming the vectors below are already normalized and the weights in the top three and bottom two rows are post-softmax):

| Source | Vector | Weight |
| --- | --- | ---: |
| Embedding | [1, 1] | 0.50 |
| Prelude | [1, −1] | 0.20 |
| Partial block 2, current pass | [−1, 1] | 0.30 |
| Block 2, previous pass | [1, −1] | 0.25 |
| Block 3, previous pass | [−1, 1] | 0.75 |

Take the weighted sums for the current read x and the cross-loop message m:

$$
\begin{aligned}
x_Q &= 0.5[1,1]+0.2[1,-1]+0.3[-1,1]=[0.4,0.6],\\
m_Q &= 0.25[1,-1]+0.75[-1,1]=[-0.5,0.5].
\end{aligned}
$$

Now suppose the gate outputs `keep = [1, 0.8]` and `gain = [0.4, 0.2]`. Multiplying elementwise and adding gives:

$$
\begin{aligned}
x'_Q&=[1,0.8]\odot[0.4,0.6]+[0.4,0.2]\odot[-0.5,0.5]\\
&=[0.2,0.58].
\end{aligned}
$$

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/message.svg' | relative_url }}"><img src="{{ '/assets/images/loop/message.svg' | relative_url }}" width="680" height="485" alt="Pass two at L8. Each branch reads a weighted mixture. Multiply by keep and gain elementwise, then add. The network computing both gates from x and m is omitted."></a>
  <figcaption>Pass two at L8. Each branch reads a weighted mixture. Multiply by keep and gain elementwise, then add. The network computing both gates from x and m is omitted.</figcaption>
</figure>

Coordinate by coordinate: the first coordinate keeps all 0.4 from the current pass and subtracts 0.2 from the previous pass; the second scales 0.6 down by 0.8 and adds 0.1. Notice that **`[0.2, 0.58]` is just the pre-projection input**—it's neither Q itself nor something you add back into block 2.

Stack every token's pre-projection input as rows of X′, run the same read-and-gate flow independently for K and V, and *then* run ordinary sequence self-attention (writing a single head, omitting positional encoding, and folding causal/local masks into M):

$$
\begin{aligned}
Q &= \operatorname{RMSNorm}(X'_Q) W_Q,\quad
K = \operatorname{RMSNorm}(X'_K) W_K,\quad
V = \operatorname{RMSNorm}(X'_V) W_V,\\
O_{\rm attn} &= \operatorname{softmax}\left(
\frac{QK^\top}{\sqrt{d_k}}+M\right)V W_O.
\end{aligned}
$$

Here is where softmax finally runs across sequence positions. As soon as attention finishes, we add this token's output into block 2 to form the updated running sum s. The MoE sublayer then performs its own depth-wise read over the embedding, prelude, and **this freshly updated s**, blends in its own cross-loop message, and adds its output to block 2:

$$
\begin{aligned}
s &= v_2^{(8)} + o_{\rm attn}^{(8)},\\
v_2^{(9)} &= s + \operatorname{MoE}_8(\operatorname{RMSNorm}(x'_{\rm MoE})).
\end{aligned}
$$

That hides a nasty silent bug if you code this up carelessly: even inside the exact same layer L8, attention and MoE don't see the same block 2. If you accidentally pass the pre-attention block sum into MoE, every tensor shape matches and nothing crashes—you just silently get the wrong answer.

### From embeddings to logits
{: #forward}

Writing the full forward pass out as pseudocode makes all the data dependencies crystal clear. Positional encodings, expert routing, and KV-cache bookkeeping are tucked inside the helper functions, and calling `read` per branch is just for clarity—it doesn't imply every branch owns an entirely separate set of depth-wise parameters.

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

A few boundary checks worth double-checking when reading this: L7 attention sees only `v0` and `v1`, whereas L7 MoE already sees the first local contribution sitting in `acc`. L13 similarly enters with pass-current `v2` available and no local `v3` yet. Both slots of `previous` get replaced together only after L18 finishes—updating `v2` early would quietly corrupt what the second half of the same pass reads. Finally, the coda runs once, and the output head does one last depth-wise read over blocks 0 through 4 before normalization and unembedding.

### Where does the 52% come from?
{: #attribution}

Jump back to [frame 20](#mini-20) (the Q branch of L8 on pass two): the blue cell for **current-pass L7 reads 52%**, while previous B3 accounts for 34% overall with L18 alone supplying 22%. Where do those percentages actually come from?

First, **52% is not the raw softmax weight** from depth-wise attention. It's L7's **projected share** of the final pre-projection input vector x′ after RMS scaling, attention weights, and the `keep`/`gain` gate have all been applied. Computing it takes three steps:

1. **Compute the layer's gated contribution c**: For current-pass L7 on frame 20, follow the current-pass branch (top row of the formula below)—scale L7's written vector o by its block's reciprocal RMS ρ, the depth-wise weight α, and elementwise `keep` (κ). Summing L7's attention write and MoE write gives L7's total vector contribution to x′.
2. **Project it onto the final input x′**: Take the dot product of c with x′ and divide by x′'s squared norm to get the scalar share s. Intuitively, s measures what fraction of the final vector x′ is carried by that write.
3. **Average over tokens**: Goodfire computes s on each of 13,233 tokens across 400 FineWeb documents, averages the results, and rounds—yielding the **52%** shown on L7's cell.

The exact same recipe also answers a counterintuitive puzzle on the cross-loop side: the model only sees **B3 as a single packed sum** of L13 through L18 and assigns just *one* shared weight to the whole block, so how did Goodfire peel L18's 22% out of B3's 34%?

By **the distributive law**. Because B3 is literally the sum of those six layers' writes, multiplying the whole block by its cross-loop factor (reader weight β × RMS scale ρ × `gain` γ) is identical to multiplying each individual write from L13–L18 by that same factor and summing them up. As long as each layer's write is logged during the forward pass, freezing the observed weights and gates lets you split B3's 34% cleanly back across L13–L18. And L18 can claim 22% out of that 34% even with the same block coefficient because each layer's write has a different **magnitude and direction**—L18's output either has a larger norm or aligns much more closely with x′.

Putting both branches into one formula (with o for a single write, j for its block, and ρ for that block's reciprocal RMS):

$$
c_w=\begin{cases}
\kappa\odot(\alpha_j\rho_j o_w)&\text{current pass},\\
\gamma\odot(\beta_j\rho_j o_w)&\text{previous pass},
\end{cases}
\qquad s_w=\frac{c_w^\top x'}{\|x'\|^2}.
$$

Counting the embedding as one of the sources, all the c vectors add up to x′ identically, so all shares s sum to 100% (a write pointing opposite to x′ can even carry a negative share). The whole-number percentages in the diagram can be off by a point or two due to rounding.

Plugging our [2D toy example](#worked) back into this formula makes everything click:

- **Gated current-pass vector**: `[0.4, 0.6]` multiplied by `keep = [1, 0.8]` gives `[0.4, 0.48]`.
- **Gated previous-pass vector**: `[−0.5, 0.5]` multiplied by `gain = [0.4, 0.2]` gives `[−0.2, 0.1]`.
- **Final input x′**: `[0.4, 0.48] + [−0.2, 0.1] = [0.2, 0.58]`.

Now project both gated vectors onto the final direction `x′ = [0.2, 0.58]` (both share the denominator `0.2² + 0.58² = 0.3764`):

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

Notice how clean that is: the two shares sum to **100%** (`4.8% + 95.2%`), and it's obvious why the previous message ends up at just **4.8%**: first, the gate `gain = [0.4, 0.2]` shrank it down; second, on coordinate 1 it points *against* `x′` (`−0.2` vs `+0.2`, contributing `−0.04`), nearly canceling its `+0.058` push on coordinate 2 and leaving a net dot product of just `0.018`.

That cleanly separates the two numbers people often mix up: the earlier **75%** is just B3's weight *within* the previous-pass message (B3 vs B2), whereas **4.8%** is what the **entire previous-pass message** (B2 and B3 combined) contributes to the final input `x′` after gating—completely different denominators.

Finally, keep in mind that this is post-hoc linear accounting: it freezes the observed weights and gates from one forward pass and splits the sum. It does *not* tell you what happens if you actually delete L18—ablating L18 changes B3's RMS, the softmax weights, and the gate values, so you have to run a fresh forward pass to measure the true causal effect.

### What Goodfire found in the weights
{: #goodfire}

[Goodfire](https://www.goodfire.com/research/interpreting-inkling-2-mini/) tallied 56 depth-wise readers across the model (31 for attention, 24 for MoE, and 1 for the final output) plus 48 cross-loop readers (four each—Q, K, V, MoE—across the 12 looped layers). Because the weights are reused across passes, unrolling to 48 steps doesn't triple those counts.

Within a pass, readers generally prefer nearby layers. At the start of each core block on passes two and three, though, cross-loop reads lean heavily toward the previous pass's block 3. Since there are only two cross-loop candidates (B2 and B3), taking the log-odds cancels out the softmax denominator cleanly:

$$
\log\frac{\beta_{3,s}}{\beta_{2,s}}
=\frac{u_s^\top(\hat v_3-\hat v_2)}{\sqrt d}.
$$

Breaking that dot product down coordinate by coordinate immediately reveals which dimensions pull attention toward block 3. Across those 13,233 FineWeb tokens, Goodfire saw **coordinate 2027** spike sharply at L18 during the first two passes. By L13 on pass two, that single coordinate accounted for roughly 17%, 11%, 19%, and 6% of the score gap for Q, K, V, and MoE respectively (bear in mind that's its share of the reader logit gap, not a direct share of final model accuracy).

They also tested whether you can peek at the model's intermediate answers pass by pass, comparing three lenses:

| Lens | How it turns an intermediate state into a token distribution |
| --- | --- |
| Logit Lens | Apply the final unembedding projection directly |
| Tuned Lens | Learn an affine map to align intermediate states with the final output distribution |
| Coda Lens | Pass the state through the model's own six-layer coda before the output head |

Checking top-50 inclusion and probability mass on the final token, direct projection (Logit Lens) only became reliable near the end of each pass, whereas Tuned and Coda lenses decoded useful signal much earlier. Of course, being able to read an answer early is still a long way from proving which specific algorithmic step the model executed on each pass.

## Training and ablations
{: #training}

In the [release report](https://thinkingmachines.ai/news/inkling-2-mini/), the cleanest loop ablation compares looping the middle 12 layers (L7–18) versus looping the last 12 layers (L13–24) three times each at matched training compute. The middle loop came out ahead on 27 of 28 evaluations.

At step 2,000, TML estimated that a standard non-looped baseline would need **1.51–1.91×** the training compute to match the middle loop's loss, versus **1.24–1.36×** for looping the final layers (ranges span three evals). Keep in mind those multipliers measure *training* compute efficiency; inference speed is a separate question.

In another pre-pruning comparison, the non-looping baseline actually spent 7.5% less training compute, yet extrapolating its scaling law predicted it would need over 1.5× the looped model's training compute to match the held-out validation loss. One figure is actual spend and the other is extrapolated spend at equal loss, so don't mix the two.

When tracing the full training pipeline, it's easy to blur together the **two different distillations**—one used to heal expert pruning, and another used during post-training alignment:

- **Expert pruning**: Training starts with 384 experts per layer (top-8 routing). During midtraining, each layer keeps only its 128 most frequently used experts while continuing to route to 8.
- **Healing**: After pruning, the model trains on 1T tokens distilled from a larger Inkling teacher. TML reports full recovery to pre-pruning quality (the exact distillation loss isn't spelled out).
- **Post-training**: SFT followed by 2,000 RL steps totaling 2.2T tokens, including on-policy distillation for alignment—a separate purpose from the post-pruning healing stage.
- **Low-precision forward pass**: From pretraining all the way through RL, expert forward passes ran in NVFP4 for the first 20 layers and MXFP8 for the last 4 (this specifies the expert forward path, not that backward passes or gradient accumulation ran in FP4).

Using TML's sparsity definition, pruning drops sparsity from 384/8 = 48 down to 128/8 = 16. Because every token still activates 8 experts, the main immediate win is weight memory, not a 3× drop in per-token MoE FLOPs. What I'd watch more closely is the long tail: frequency-based pruning can easily drop experts that handled rare domains, and aggregate recovery doesn't guarantee every niche capability came back intact.

For more on the numerics, see TML's [4-bit training write-up](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/) and the [released checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Several Mini-specific details remain undisclosed: total pretraining tokens, the exact step where looping was turned on, per-task RL weights, and the direction of the distillation KL.

### Production benchmark results
{: #bench}

A few representative rows from the [release post](https://thinkingmachines.ai/news/inkling-2-mini/). The first two coding benchmarks use `mini-swe-agent v2.4.6`, and for BrowseComp and DeepSearchQA the table notes that Mini ran with context compaction at eval time (which doesn't tell us whether compaction was part of training).

| Benchmark | Inkling 2 Mini | Qwen3.8-27B |
| --- | ---: | ---: |
| DeepSWE v1.1 | 48.2% | 42.2% |
| SWE-bench Pro v2 Hard | 77.9% | 73.8% |
| BrowseComp | 79.0% | 61.6% |
| DeepSearchQA | 85.3% | 79.7% |
| MRCR v2 · 8 needles · 256K–512K | 46.4% | 38.0% |
| MMMU Pro | 74.9% | 76.3% |

Because training data, tools, and harnesses differ across columns, subtracting two numbers here won't isolate the benefit of looping. To hold the weights fixed and vary only pass count, we need the next checkpoint.

## Same weights, different pass counts
{: #passes}

Production Mini is locked to three passes. To sweep pass counts, TML released a separate research checkpoint, [TML-d24-varloop-research](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/). It shares pretraining and stage-one midtraining with Mini, then mixes 1 to 5 passes in a `1:2:6:2:1` ratio for the rest of midtraining, before running post-training (including RL) exclusively at 3 passes. Keep that bias in mind when reading every plot below: **three passes already made up half of late midtraining, and 100% of RL.**

Start with the **no-CoT** setting (no scratchpad allowed). On Think Fast—which scores task difficulty by how many seconds a human takes to solve it—the difficulty at which the model hits 50% accuracy jumped from 16 seconds at 1 pass to 37 seconds at 3 passes, before leveling off at higher pass counts.

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/n-hop.png' | relative_url }}"><img src="{{ '/assets/images/loop/n-hop.png' | relative_url }}" width="1320" height="944" alt="N-Hop Lookup accuracy by path length and number of passes."></a>
  <figcaption>N-Hop Lookup accuracy by path length and number of passes. Source: <a href="https://thinkingmachines.ai/news/inkling-2-mini/">Thinking Machines Lab, Introducing Inkling 2 Mini</a></figcaption>
</figure>

My favorite benchmark in the report is N-Hop Lookup: hand the model a set of mapping tables, start at A, and feed each lookup result in as the next key:

~~~text
A → F → C → H → D → B
~~~

Look at 4 hops on the x-axis and the separation is unmistakable: 1 pass drops close to chance, 3 passes clear 60%, and 5 passes approach 90%. Look further right to 6 hops and 10 passes still pulls ahead of 5—even though this checkpoint never trained past 5 passes. Seeing test-time depth generalize like that on clean sequential hops is genuinely encouraging.

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/token-efficiency.png' | relative_url }}"><img src="{{ '/assets/images/loop/token-efficiency.png' | relative_url }}" width="1984" height="834" alt="GPQA Diamond and DeepSWE accuracy against mean reasoning tokens on a log scale."></a>
  <figcaption>GPQA Diamond and DeepSWE accuracy against mean reasoning tokens on a log scale. Source: <a href="https://thinkingmachines.ai/news/inkling-2-mini/">Thinking Machines Lab, Introducing Inkling 2 Mini</a></figcaption>
</figure>

Once CoT is allowed, you have to read both axes together. The x-axis is average reasoning tokens (log scale), the y-axis is accuracy, blue curves sweep pass counts on the research checkpoint, and red diamonds mark production Mini. Compare across the blue curves: shifting upward means **more correct answers for roughly the same token budget**.

Notice the subtle distinction: if you force every trace to spend exactly 2,000 tokens and accuracy climbs from 60% to 70%, you're getting more value per token without writing a single token less—how long the model *chooses* to write when unconstrained is a separate measurement. Across tasks, TML saw clear gains on multi-hop and long-context benchmarks like GraphWalks BFS and MRCR v2, and almost no movement on closed-book fact recall like SimpleQA Verified.

## Why would loops shorten CoT?
{: #cot}

Go back to the lookup table: A maps to F, F maps to C, and C maps to H. Starting at A, what do you land on after three hops?

With explicit chain of thought, the model writes F and C onto the page and uses each token as the next key. If instead we loop the middle layers of a Transformer three times—one lookup per pass—can it skip writing those two intermediate tokens and output H straight away?

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/lookup.svg' | relative_url }}"><img src="{{ '/assets/images/loop/lookup.svg' | relative_url }}" width="680" height="270" alt="Two ways to do three lookups. The upper path writes F and C into the sequence. The lower path illustrates a possible algorithm that keeps them in hidden states and emits only H."></a>
  <figcaption>Two ways to do three lookups. The upper path writes F and C into the sequence. The lower path illustrates a possible algorithm that keeps them in hidden states and emits only H.</figcaption>
</figure>

| Metric | 1 pass | 3 passes | 5 passes |
| --- | ---: | ---: | ---: |
| Mean reasoning tokens | 3,703 | 1,731 | 1,661 |
| Words per sentence | 8.9 | 8.7 | 8.7 |
| English dictionary coverage | 94.6% | 94.5% | 94.4% |
| Uncertainty markers | 9.7 | 3.9 | 3.6 |
| Markers per 1,000 tokens | 2.62 | 2.25 | 2.17 |

This table comes from [TML's CoT analysis](https://thinkingmachines.ai/news/inkling-2-mini/) on the subset of GPQA Diamond questions solved correctly across *all* settings from 1 to 5 passes (I computed the last row by dividing the reported means).

Dropping from 3,703 tokens to 1,661 is more than cutting the trace in half. What bugs me is a basic question: **why would adding extra passes teach the model that it's allowed to stop writing intermediate steps?**

In terms of expressivity, it's totally possible—[Reasoning with Latent Thoughts](https://arxiv.org/abs/2502.17416) constructs a T-loop Transformer that simulates T steps of CoT. In our lookup example, the hidden state can track the current node, advance one hop per pass, and emit the final answer directly. **The catch is the training objective**: under standard next-token prediction on full CoT traces, skipping a step actively gets penalized.

Suppose the reference solution writes `F, C, H, D, B`. Right after F, the target token is C. Even if a three-pass model has already computed H internally, lowering its probability on C from 0.9 to 0.1 adds an extra ln 9 of cross-entropy loss at that position. Being able to think ahead and being allowed to skip ahead are two very different things.

### Writing out the training objective

Let's make that concrete. Compress the setup into a prefix c, K loop passes, and a recurrent update F that bundles the looped layers and cross-loop messages:

$$
h^{(0)}=E(c),\quad h^{(k+1)}=F_\theta(h^{(k)},c),\quad
p_K=\mathrm{softmax}(W_o h^{(K)}).
$$

If we sample pass count K from a distribution π and train with plain next-token prediction on problem x and full worked solution y:

$$
\mathcal L=-\mathbb E_{(x,y)}\mathbb E_{K\sim\pi}
\sum_t\log p_K(y_t\mid x,y_{<t}).
$$

As long as K is sampled independently of the example, the true next-token distribution q after prefix c is identical no matter how many passes you drew. Expanding the cross-entropy gives:

$$
\mathcal L_c=H(q)+\sum_k\pi_k\,D_{\mathrm{KL}}(q\Vert p_k).
$$

With enough capacity, the global minimum simply fits the exact same q at every depth k. Of course, shared parameters and finite capacity mean different depths will approximate q differently in practice—the point is simply that **randomizing pass count during pretraining never adds a signal saying "run another pass and skip a step."**

And yes, gradients definitely flow through intermediate passes. Even with a prediction head only after the last pass, the shared weights accumulate contributions from every iteration:

$$
\nabla_\theta\ell=\sum_{k=0}^{K-1}
\left(\frac{\partial F_\theta(h^{(k)},c)}{\partial\theta}\right)^\top
\nabla_{h^{(k+1)}}\ell.
$$

Each partial derivative holds its pass input fixed while the downstream state gradient propagates everything from later passes. That teaches the loop to make the final next-token prediction sharper—but on our lookup problem, standard NTP never specifies which pass should compute C or tells the model to hide C in its hidden state.

### Did RL penalize length?
{: #reward}

What about RL? If you only score the final answer (0 or 1), a 500-token correct trace and a 2,000-token correct trace earn the same task reward. In practice, max-length cutoffs, sampling dynamics, and the simple fact that longer traces leave more room to make a mistake can all nudge lengths down indirectly. Since TML hasn't published the full RL reward breakdown, we can't rule out an explicit length preference either.

If you *want* a model to scale its trace length with an effort dial e, an illustrative reward looks like:

$$
R(y,e)=R_{\rm task}(y)-\lambda(e)\,L_{\rm CoT}(y).
$$

At equal task score, cutting 100 tokens keeps an extra 100λ of reward. Now the two pieces fit together cleanly: **looping gives the model the capacity to do more work per token, and the length penalty gives it a reason to write less.** Whether Mini or the varloop checkpoint actually included such a term—and how strong λ was—remains undisclosed.

### What actually disappeared?

Look closely at the GPQA Diamond table again, because one split jumps off the page: out of the 2,042 tokens saved between 1 and 5 passes, **1,972 tokens—a full 96.6%—were already gone by 3 passes**, which happens to be the exact depth used in RL. Going from 3 to 5 passes saves only 70 more tokens (about 4%), and without per-problem distributions we can't even see how noisy those 70 tokens are.

TML's explanation is that deeper passes take fewer detours. In one calendar problem from the report, the model needs the remainder of 80 divided by 7: at 1 pass it gets the remainder wrong, catches itself, and spends tokens double-checking its way back to 3; if a deeper pass gets 3 right on the first try, that whole self-correction block simply never happens. That's a completely plausible mechanism—**sharper next-token predictions keep generation out of error states that require repair**, shortening average traces without ever needing an explicit brevity reward.

Still, checking the numbers in the table is revealing: raw counts of hesitation words like “wait,” “actually,” and “hmm” fell by ~63%, yet because the traces themselves shrank by more than half, **marker density per 1,000 tokens only fell by ~17%**. Counting filler words alone also can't tell us how many lines a single arithmetic slip actually cost.

This also matters for CoT monitorability. Unchanged sentence length and dictionary coverage tell us the remaining text still reads like normal English, not whether crucial reasoning steps vanished into hidden states.

There's also survivorship bias in that table. The full calendar problem asks: if March 1 of a non-leap year is a Tuesday, what day is May 20? (31 + 30 + 19 = 80 days later, remainder 3, so Friday.) That trace took 582 tokens at 1 pass and 240 at 5 passes. Requiring success across *all five* depths necessarily filters out every problem rescued—or broken—by extra passes.

TML also checked monitor stealth rates on LinuxArena and didn't see stealth rise monotonically with pass count under their setup, though since RL only ran at 3 passes, it's still an open question what happens under other RL depths or rewards.

### Approaches that add explicit supervision

If you don't want to rely on implicit emergence from NTP or RL, several recent papers supervise latent steps directly:

- [LOTUS](https://arxiv.org/abs/2606.31779) reserves a block of latent positions, updates them iteratively, and applies cross-entropy loss against tokens from a reference CoT. Note that supervision aligns with *positions*, not a clean "pass k executes step k" rule.
- [LLoCoT](https://arxiv.org/abs/2610.11472) extracts continuous targets from explicit CoT to supervise the evolving latent states jointly with final-answer prediction.
- [Step Dropout](https://arxiv.org/abs/2612.01625) takes the simplest route: mix complete CoT traces with versions where random steps are deleted. In our lookup example, F is sometimes followed straight by H, directly teaching the model how to bridge missing steps—an idea completely orthogonal to looped architectures.

## Experiments I'd run and further reading
{: #reading}

### Separating loop depth from a length penalty
{: #ablation}

If I could run one ablation right now, it would be this 2×2 matrix—with the key rule that **1-pass and 3-pass models each get their own matched RL**, rather than training only at 3 passes and swapping depth at test time:

| Training and inference passes | No length penalty | With length penalty |
| --- | --- | --- |
| 1 | A | B |
| 3 | C | D |

- **A vs C**: With zero length cost, does running 3 passes shorten CoT at matched accuracy?
- **B vs D**: Once tokens explicitly cost reward, how much does extra internal recurrence help?
- **(A vs B) vs (C vs D)**: Comparing each depth's sensitivity to the length penalty isolates whether looping actually amplifies token savings.

To keep it clean, hold pretraining/midtraining data, sampling, and RL tasks fixed, run both matched-FLOPs and matched-token comparisons in training, and evaluate at both matched accuracy and matched inference compute. Report the full dataset alongside the four outcome buckets (both right, only 1-pass right, only 3-pass right, both wrong), tracking backtracking counts, per-token and total FLOPs, peak KV memory, and latency.

On a smaller scale, here are three lightweight experiments I'd love to try on the lookup-table task (none run yet):

1. **Dissect the scratchpad**: Randomize node names and table order, hold one checkpoint fixed, and sweep 1, 2, 3, and 5 passes. Separately count valid hops, backtracks/rechecks, and genuinely skipped nodes; report full-set accuracy plus paired per-problem length differences with confidence intervals on the common-success subset.
2. **Swap the training signal and test an untied baseline**: On the same backbone, compare full CoT, random step dropout, answer-only supervision, and auxiliary intermediate-pass heads, with and without RL length penalties. Match training compute and include an **untied** model of the same unrolled depth to check whether sheer depth—not weight sharing—already explains the shorter traces.
3. **Intervene on cross-loop messages (patching)**: Construct two disjoint lookup chains and swap the cross-loop message at the answer position on an intermediate pass to see whether the model switches to the other chain. Then repeat on chains that diverge and later merge—if the state only stores the current node, swapping *after* the merge should barely matter (plus swap irrelevant positions as a control).

Finally, one quick compute reality check. From the research model card, effective active parameters per token at 1, 3, and 5 passes are roughly 3.4B, 5.4B, and 7.4B. Multiply by the mean GPQA reasoning lengths above and normalize to 1 pass:

$$
\frac{1731\times5.4}{3703\times3.4}\approx0.74,\qquad
\frac{1661\times7.4}{3703\times3.4}\approx0.98.
$$

By this rough active-parameter proxy, **5 passes gives back almost all its token savings in extra per-token compute**, while 3 passes comes out cheapest (~26% less total weight activation). Real serving speed still depends on prefill, attention cost, memory bandwidth, and parallelism, so you'd still want real numbers on TTFT, decode throughput, and end-to-end latency.

### Open questions
{: #open-questions}

- Does the optimal pass count shift with model scale or task type? Could learned halting (like MoR) save extra passes only for hard tokens?
- Bucket reader weights, `keep`, and `gain` by context length and reasoning effort, and ablate just the previous block-2 message to see which layers can run on block 3 alone.
- Track long-tail benchmarks before pruning, right after pruning, and after the 1T-token healing run, while measuring peak activations and KV residency separately during decode.
- Watch for future Mini disclosures on SFT/RL mixtures, StableReinforce, OPSD, and context-compaction training.

Back to the title: can looped Transformers really replace CoT? Extra passes clearly let a model follow longer lookup chains without writing a scratchpad, and boost accuracy under fixed token budgets on some tasks. As for those 2,042 saved tokens on GPQA, though, I still can't tell from public data how much came from fewer wrong turns versus necessary steps genuinely moving into hidden states.

### Further reading

- [Universal Transformers](https://arxiv.org/abs/1807.03819): early depth-wise weight sharing and Adaptive Computation Time (ACT).
- [Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171): fixed weights with variable recurrent depth at inference.
- [Internalizing Chain-of-thought into Looped Transformers](https://arxiv.org/abs/2610.25998): finite-precision trade-offs among loop count, context length, and output tokens.
- Model cards for [Inkling 2 Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/) and [the variable-loop research checkpoint](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/) (worth keeping straight when checking configs).

## Appendix · How MoR chooses a depth
{: #routing}

Inkling 2 Mini runs a fixed 3 passes for every token. [Mixture-of-Recursions (MoR)](https://arxiv.org/abs/2507.10524) goes a step further and lets each token take a different number of passes, using one of two routing schemes:

<figure class="research-figure">
  <a href="{{ '/assets/images/loop/routing.svg' | relative_url }}"><img src="{{ '/assets/images/loop/routing.svg' | relative_url }}" width="680" height="276" alt="Each column follows one token. Subscripts give the pass number. A dash means the token has already exited."></a>
  <figcaption>Each column follows one token. Subscripts give the pass number. A dash means the token has already exited.</figcaption>
</figure>

<span id="hierarchical-filtering"></span>

- **Expert-choice (hierarchical filtering)**: Everyone runs pass 1. For pass 2, the router keeps b, c, e, and f; for pass 3, only those four compete and c and f stay in. Once token a exits after pass 1, it keeps its pass-1 state and can't re-enter later.
- **Token-choice (decided up front)**: Each token picks its total depth on entry—here `[1, 2, 3, 1, 2, 3]`. Both schemes can produce the exact same execution pattern, but only expert-choice gets to re-evaluate updated intermediate states before deciding whether to keep looping.

### Weight sharing and depth
{: #sharing}

Take three Transformer layers A, B, and C, each applied three times for nine total steps. Depending on the order you reuse them, there are four common layouts (with I and O denoting extra untied input/output layers run once each):

| Scheme | Forward order |
| --- | --- |
| Cycle | ABC ABC ABC |
| Sequence | AAA BBB CCC |
| Middle-Cycle | I · ABC ABC ABC · O |
| Middle-Sequence | I · AAA BBB CCC · O |

When people say "loop," they usually mean Cycle or Middle-Cycle. [MoR](https://arxiv.org/html/2507.10524v3) compares all four and adopts **Middle-Cycle** for its main experiments. Inkling follows the same pattern, just keeping six untied layers at each end instead of one.

### Which layer runs on the sixth step?
{: #sharing-example}

Let's spell out the indexing on that toy setup. We store three sets of weights—A, B, and C—and apply each three times for nine steps total. Every time a letter repeats, it reuses the exact same weights on the output of the step right before it:

| Step | 1 | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Index ℓ | 0 | 1 | 2 | 3 | 4 | **5** | 6 | 7 | 8 |
| Cycle | A | B | C | A | B | **C** | A | B | C |
| Sequence | A | A | A | B | B | **B** | C | C | C |

Look at column 6 to see the contrast: **Cycle** loops `A → B → C` over and over, so step 6 lands at the end of pass two on **C**. **Sequence** burns through all three copies of A and then all three copies of B, so step 6 is still on **B**, switching to C at step 7.

Turning that into code is straightforward. Number A, B, C as `0, 1, 2`. With N distinct weight sets applied R times each, the unrolled core runs for L = N × R steps, and step 6 has zero-based index ℓ = 5:

- **Cycle tracks where you are within a pass**: it wraps back to the start every N steps, so use modulo—`5 % 3 = 2` gives C.
- **Sequence counts how many weight groups you've finished**: it switches every R steps, so use integer division—`5 // 3 = 1` means A is done and we're on B.

Because N and R happen to both be 3 here, it's easy to mix up the divisors. Try an asymmetric case instead: if A, B, and C each run only **twice**, Cycle is `ABC ABC` (wrapping every **3** steps: `ℓ % 3`) while Sequence is `AA BB CC` (switching every **2** steps: `ℓ // 2`).

For **Middle-Cycle**, just bookend the nine core steps with one untied layer on each side: `I → ABC ABC ABC → O`. I and O each have their own weights and run once, giving **5 stored weight sets** and **11 layer applications**. Start the core index at 0 on the first A right after I; Middle-Sequence works the exact same way with `AAA BBB CCC` in the middle.
