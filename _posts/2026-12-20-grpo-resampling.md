---
title: "When GRPO Gets Four Identical Rewards, Should We Sample Again?"
lang: en
excerpt: "When all rollouts on a prompt receive identical binary rewards in GRPO, how should remaining sampling budget be allocated? We derive the posterior budget threshold, group-relative gradient geometry, implicit prompt weighting, and why filtering zero-variance groups amplifies the k₃ KL gradient well beyond Forward KL."
tags: [GRPO, KL, SFT]
featured: true
---

Consider a standard scenario in RLVR (Reinforcement Learning with Verifiable Rewards): given a math problem, the policy generates four independent solutions, and the verifier marks all four incorrect. With four rollouts of sampling budget remaining, should we sample again on the same prompt or allocate the budget to a new prompt?

If those four solutions had been **all correct**, should the decision remain the same?

Intuitively, practitioners tend to skip prompts that are already all-correct and retry prompts that are all-incorrect. Yet if the objective is simply to obtain non-zero reward variance within a group, do all-correct and all-incorrect groups actually differ structurally? Below, we work through the exact mathematics from four angles: gradient decomposition, posterior budget allocation, implicit prompt weighting, and the behavior of the $$k_3$$ KL estimator under sample filtering.

* Contents
{:toc}

## Which Part of the Gradient Vanishes?

Consider outcome-only GRPO as introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300). For a given prompt, we draw $$G$$ independent rollouts under a fixed policy, assigning each trajectory a binary reward $$R_i \in \{0, 1\}$$. Since $$R_i^2 = R_i$$ for binary rewards, the group mean is $$\bar R = \frac{1}{G}\sum_{i=1}^G R_i$$ and the group population variance is $$\frac{1}{G}\sum_{i=1}^G (R_i - \bar R)^2 = \bar R(1-\bar R)$$. Normalizing by the population standard deviation gives the advantage

$$
A_i = \frac{R_i-\bar R}{\sqrt{\bar R(1-\bar R)}+\epsilon}.
$$

When all rollouts succeed ($$\bar R=1$$) or all fail ($$\bar R=0$$), every reward equals the group mean and every advantage is zero. **Crucially, only the reward-driven policy gradient vanishes.** If the training objective includes an explicit KL penalty term, zero-variance groups still contribute regularization gradients toward the reference policy. Dropping the entire group therefore removes those KL updates as well.

Suppose instead that we keep the four incorrect trajectories and draw one additional rollout that happens to be correct. Now $$G=5$$, $$\bar R = 1/5$$, and the group standard deviation is $$\sigma = \sqrt{\frac{1}{5}\cdot\frac{4}{5}} = \frac{2}{5}$$. Neglecting the small constant $$\epsilon$$, the advantages for the positive and negative rollouts become

$$
A_+ = \frac{1 - 1/5}{2/5} = +2, \qquad A_- = \frac{0 - 1/5}{2/5} = -\frac{1}{2},
$$

yielding the five-rollout advantage vector $$(-1/2,\;-1/2,\;-1/2,\;-1/2,\;+2)$$, which satisfies $$\sum_i A_i = 0$$ and $$\frac{1}{G}\sum_i A_i^2 = 1$$.

Under a group-relative baseline, whether a trajectory produces a learning signal is not an intrinsic property of the trajectory itself—it depends on the contrast set in which it is evaluated. The fifth rollout does not merely contribute its own positive advantage; it also assigns non-zero negative advantages to the four existing trajectories so they participate in the update. Discarding the initial trajectories and resampling from scratch forfeits that already-paid generation budget. Accordingly, continuing on the same prompt splits into two distinct mechanisms: **appending** to the existing group, or **resampling** a fresh group on the same prompt.

## How Should Remaining Sampling Budget Be Allocated?

Let $$p$$ denote the current policy's single-rollout pass probability on a prompt. Across $$G$$ independent rollouts, excluding the degenerate all-correct and all-incorrect outcomes, the probability of observing non-zero reward variance is

$$
m_G(p)=1-p^G-(1-p)^G.
$$

Given four initial failures and $$B$$ remaining rollouts:
- **Append**: the combined group only needs at least one success in the next $$B$$ draws, which occurs with probability $$1-(1-p)^B$$ (or $$1-p^B$$ after four initial successes);
- **Resample**: discarding the initial trajectories requires the $$B$$ new draws alone to contain both outcomes, occurring with probability $$m_B(p) = 1 - (1-p)^B - p^B$$;
- **New prompt**: drawing $$B$$ rollouts on a fresh prompt succeeds with probability governed by the prior over prompt pass rates.

Because the true $$p$$ is unknown—and four consecutive failures themselves carry information about $$p$$—the decision depends on the posterior over $$p$$.

Assume prompt pass rates are drawn i.i.d. from a uniform prior, $$p \sim \mathrm{Uniform}(0,1) = \mathrm{Beta}(1,1)$$. By Bayes' rule, after observing four consecutive failures (likelihood $$(1-p)^4$$), the posterior density is

$$
f(p \mid 0,0,0,0) = \frac{(1-p)^4}{\int_0^1 (1-u)^4\,du} = 5(1-p)^4,
$$

which is $$\mathrm{Beta}(1,5)$$. By symmetry, four consecutive successes yield $$\mathrm{Beta}(5,1)$$, so under a uniform prior the optimal decisions for all-incorrect and all-correct groups are exact mirror images.

{% include grpo-budget.html %}

Integrating each strategy's success probability against the $$\mathrm{Beta}(1,5)$$ posterior gives closed-form rates for any remaining budget $$B \ge 1$$:

1. **Append**: the posterior probability that all $$B$$ new rollouts also fail is $$\int_0^1 5(1-p)^{B+4}\,dp = \frac{5}{B+5}$$, so
   $$
   \mathbb P(\text{mixed} \mid \text{append},\,B) = 1 - \frac{5}{B+5} = \frac{B}{B+5}.
   $$
2. **Resample**: we must also subtract the posterior probability that all $$B$$ new rollouts succeed. Using the Beta integral $$\int_0^1 p^B(1-p)^4\,dp = \frac{B!\,4!}{(B+5)!}$$, we obtain
   $$
   \mathbb P(\text{mixed} \mid \text{resample},\,B) = \frac{B}{B+5} - 5\cdot\frac{B!\,4!}{(B+5)!} = \frac{B}{B+5} - \frac{5!\,B!}{(B+5)!}.
   $$
3. **New prompt**: returning to the uniform prior gives
   $$
   \mathbb P(\text{mixed} \mid \text{new},\,B) = \int_0^1 \big(1 - p^B - (1-p)^B\big)\,dp = 1 - \frac{2}{B+1} = \frac{B-1}{B+1}.
   $$

At $$B=4$$, these evaluate to $$4/9 \approx 44.4\%$$ (append), $$4/9 - 1/126 = 55/126 \approx 43.7\%$$ (resample), and $$3/5 = 60.0\%$$ (new prompt). Comparing switching against appending for general $$B$$ gives

$$
\frac{B-1}{B+1} - \frac{B}{B+5}
= \frac{(B-1)(B+5) - B(B+1)}{(B+1)(B+5)}
= \frac{3B - 5}{(B+1)(B+5)}.
$$

**Under a uniform prior, this difference is strictly positive whenever $$B \ge 2$$ and negative only at $$B = 1$$.** This captures a direct trade-off between reusing sunk trajectories and posterior difficulty shift: appending leverages four rollouts already in hand, but four consecutive failures pull the posterior mass toward $$p\approx 0$$, whereas an unseen prompt is more likely to lie in the moderate-difficulty regime where $$m_B(p)$$ is large. Only at $$B=1$$—where a single rollout on a new prompt has zero variance by construction—does trajectory reuse prevail.

Historical statistics across checkpoints can reverse this conclusion. If recent checkpoints already establish that a prompt's pass rate is near $$p=1/2$$, four failures represent an unlikely fluctuation rather than evidence of an impossible problem; appending four more rollouts then yields at least one success with probability $$1 - (1/2)^4 = 93.75\%$$, making continuation far preferable to switching.

This also resolves the tension with our initial intuition. When the objective is strictly maximizing the probability of non-zero group variance, all-correct and all-incorrect groups are mathematically symmetric under a symmetric prior. From the perspective of capability expansion, however, sampling a rare correct reasoning path on a hard prompt typically carries greater marginal value than sampling an occasional error on an easy prompt—provided the verifier is reliable, since false positives would instead amplify reward-hacking noise.

## How Sampling Strategies Reweight Prompts

To isolate how sampling strategies affect the optimization direction, consider a simplified on-policy update with uniform trajectory weights, no clipping, and no length normalization. Let $$s_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$$ denote the sequence-level score function. Suppose $$k$$ of the $$G$$ rollouts are correct ($$0<k<G$$), and let $$\bar s_+$$ and $$\bar s_-$$ be the mean scores of the correct and incorrect subsets respectively. With $$\bar R = k/G$$ and $$\sigma = \frac{\sqrt{k(G-k)}}{G}$$, neglecting $$\epsilon$$ gives

$$
A_+ = \frac{1 - k/G}{\sigma} = \sqrt{\frac{G-k}{k}}, \qquad
A_- = \frac{-k/G}{\sigma} = -\sqrt{\frac{k}{G-k}}.
$$

Substituting these into the group average yields the reward policy-gradient ascent direction:

$$
\begin{aligned}
\hat g
&= \frac{1}{G}\left(\sum_{i:\,R_i=1} A_+ s_i + \sum_{i:\,R_i=0} A_- s_i\right) \\
&= \frac{1}{G}\left(k\sqrt{\frac{G-k}{k}}\,\bar s_+ - (G-k)\sqrt{\frac{k}{G-k}}\,\bar s_-\right) \\
&= \frac{\sqrt{k(G-k)}}{G}(\bar s_+ - \bar s_-).
\end{aligned}
$$

This decomposition separates two effects. The scalar prefactor $$\frac{\sqrt{k(G-k)}}{G}=\sqrt{\bar R(1-\bar R)}=\sigma$$ is the group's binary reward standard deviation and depends solely on the empirical pass rate; the vector difference $$\bar s_+-\bar s_-$$ captures how far correct and incorrect trajectories separate in parameter space. For comparison, omitting standard-deviation normalization (using raw mean-centered advantages $$R_i - \bar R$$) gives

$$
\hat g_{\rm raw} = \frac{1}{G}\left(k\frac{G-k}{G}\bar s_+ - (G-k)\frac{k}{G}\bar s_-\right) = \bar R(1-\bar R)(\bar s_+ - \bar s_-).
$$

Thus, standard-deviation normalization does not flatten difficulty weighting—it compresses the quadratic factor $$\sigma^2 = \bar R(1-\bar R)$$ into the linear factor $$\sigma$$. Numerically, 1-of-5 gives $$\sigma = 0.4$$ versus 2-of-4 giving $$\sigma = 0.5$$ (whereas $$\sigma^2$$ would be 0.16 versus 0.25). Because rare correct solutions often diverge substantially from failed attempts in score space, comparing the scalar prefactor alone does not determine which group produces a larger gradient norm.

Next, consider the prompt distribution $$d(x)$$. Let $$\mathcal M$$ denote the event that a group of size $$G$$ has mixed rewards, so $$\mathbb P(\mathcal M \mid x) = m_G(p_x)$$, and let $$Z = \mathbb E_{x\sim d}[m_G(p_x)]$$ be the overall retention rate. Because $$\hat g = 0$$ on the complement $$\mathcal M^c$$, the unfiltered expected reward gradient is

$$
\mathbb E_{x\sim d}[\hat g] = \mathbb E_{x\sim d}\!\big[m_G(p_x)\,\mathbb E[\hat g \mid x,\,\mathcal M]\big].
$$

Now apply Dynamic Sampling as in [DAPO Section 3.2](https://arxiv.org/html/2503.14476v1), retaining only mixed groups. By Bayes' rule, retained prompts follow

$$
d_{\rm keep}(x) = \frac{d(x)\,m_G(p_x)}{Z}.
$$

Taking the expectation over retained groups yields

$$
\mathbb E_{x\sim d_{\rm keep}}\!\big[\mathbb E[\hat g \mid x,\,\mathcal M]\big]
= \frac{1}{Z}\,\mathbb E_{x\sim d}\!\big[m_G(p_x)\,\mathbb E[\hat g \mid x,\,\mathcal M]\big]
= \frac{1}{Z}\,\mathbb E_{x\sim d}[\hat g].
$$

This clarifies a common misconception: although filtering increases the share of medium-difficulty prompts inside a batch, **unfiltered GRPO already weights prompts implicitly by $$m_G(p_x)$$**, since degenerate groups contribute zero gradient. Assuming equal weight per group, averaging over retained groups merely strips zero-gradient terms from the denominator—rescaling the expected reward gradient by $$1/Z$$. It alters the effective step magnitude, not the expected optimization direction.

This invariance does **not** carry over to the KL penalty. DAPO removes the KL term altogether; if we keep the KL penalty in GRPO and evaluate it on the same filtered batch, the sampling distribution is no longer unchanged, as we quantify below.

By contrast, **resampling the same prompt repeatedly** until a mixed group appears *does* alter the expected gradient direction. For any prompt with $$0<p_x<1$$, the number of group draws until the first mixed group follows a geometric distribution with success probability $$m_G(p_x)$$ and mean $$1/m_G(p_x)$$. Every non-trivial prompt then contributes $$\mathbb E[\hat g \mid x,\,\mathcal M]$$ with weight proportional to $$d(x)$$ rather than $$d(x)\,m_G(p_x)$$, spending extra compute to cancel the implicit $$m_G(p_x)$$ weighting and shifting gradient weight toward extreme-difficulty prompts near $$p_x \approx 0$$ or $$1$$. If each prompt is capped at $$K$$ group attempts, its retention probability becomes

$$
1-(1-m_G(p_x))^K.
$$

Prompts with $$p_x=0$$ or $$1$$ remain degenerate regardless of $$K$$. Alternatively, appending to the original group until the first opposite outcome defines a random stopping time in which the minority class always has count 1; this changes not only the prompt-level weights, but also the conditional within-group distribution relative to fixed-$$G$$ sampling.

## Why k₃ Estimates Reverse KL While Its Gradient Targets Forward KL

Fix a prefix and consider the next-token distribution. Let $$P=P_\theta$$ denote the current policy and $$Q$$ the fixed reference policy, assuming both assign strictly positive probability to every token. We refer to $$D_{\rm KL}(P\|Q)$$ as **Reverse KL** (or Backward KL) and $$D_{\rm KL}(Q\|P)$$ as **Forward KL**, and examine gradients of the penalty to be minimized.

Draw a token $$a \sim P$$ and define the importance ratio $$r=Q(a)/P(a)$$. The KL estimator used in [DeepSeekMath](https://arxiv.org/abs/2402.03300) is

$$
k_3(a)=r-1-\log r.
$$

Taking the expectation under $$P$$ confirms that $$k_3$$ is an unbiased estimator of Reverse KL:

$$
\begin{aligned}
\mathbb E_P[k_3(a)]
&= \sum_a P(a)\frac{Q(a)}{P(a)} - 1 - \sum_a P(a)\log\frac{Q(a)}{P(a)} \\
&= 1 - 1 + \sum_a P(a)\log\frac{P(a)}{Q(a)}
= D_{\rm KL}(P\|Q).
\end{aligned}
$$

Now consider what happens during backpropagation when the sampled token $$a$$ is treated as a constant and we differentiate $$k_3(a)$$ directly with respect to $$\theta$$. Writing $$s(a)=\nabla_\theta\log P(a)$$, we have

$$
\begin{aligned}
\nabla_\theta r &= \nabla_\theta\big(Q(a)P(a)^{-1}\big) = -\frac{Q(a)}{P(a)}\nabla_\theta\log P(a) = -r\,s(a), \\
\nabla_\theta(-\log r) &= \nabla_\theta\log P(a) = s(a),
\end{aligned}
$$

so

$$
\nabla_\theta k_3(a)=(1-r)s(a).
$$

Under strictly on-policy, unfiltered sampling from $$P$$, note that $$\mathbb E_P[s(a)] = \sum_a P(a)\frac{\nabla_\theta P(a)}{P(a)} = \nabla_\theta \sum_a P(a) = 0$$ and $$\mathbb E_P[r\,s(a)] = \sum_a Q(a)s(a) = \mathbb E_Q[s(a)]$$. Taking the expectation of $$\nabla_\theta k_3(a)$$ therefore yields

$$
\begin{aligned}
\mathbb E_P[\nabla_\theta k_3]
&=\mathbb E_P[s]-\mathbb E_Q[s]\\
&=-\mathbb E_Q[\nabla_\theta\log P]\\
&=\nabla_\theta D_{\rm KL}(Q\|P).
\end{aligned}
$$

Where did the Reverse KL gradient go? Differentiating the full expectation $$\mathbb E_P[k_3] = \sum_a P(a)k_3(a)$$ via the product rule separates the parameter dependence inside $$k_3(a)$$ from its effect on the sampling distribution $$P_\theta(a)$$:

$$
\begin{aligned}
\nabla_\theta\mathbb E_P[k_3]
&= \sum_a P(a)\nabla_\theta k_3(a) + \sum_a \big(\nabla_\theta P(a)\big) k_3(a) \\
&= \mathbb E_P[\nabla_\theta k_3]+\mathbb E_P[k_3 s].
\end{aligned}
$$

Combining both integrands produces an exact algebraic cancellation:

$$
\begin{aligned}
\nabla_\theta k_3(a) + k_3(a)s(a)
&= \big((1-r) + (r - 1 - \log r)\big)s(a) \\
&= (-\log r)\,s(a)
= \log\frac{P(a)}{Q(a)}\,s(a).
\end{aligned}
$$

Taking the expectation recovers the true Reverse KL gradient, since

$$
\begin{aligned}
\nabla_\theta D_{\rm KL}(P\|Q)
&= \sum_a \big(\nabla_\theta P(a)\big)\log\frac{P(a)}{Q(a)} + \sum_a P(a)\frac{\nabla_\theta P(a)}{P(a)} \\
&= \mathbb E_P\!\left[\log\frac{P}{Q}\,s\right].
\end{aligned}
$$

Backpropagating through $$k_3$$ on fixed rollout tokens keeps only the first term $$\mathbb E_P[\nabla_\theta k_3]$$ and drops the score-function term $$\mathbb E_P[k_3 s]$$ (whereas incorporating $$-\log(P/Q)$$ into the reward under policy gradients targets the full Reverse KL gradient). Differentiating $$k_3$$ directly is therefore not an approximation to the Reverse KL gradient—it targets Forward KL exactly. More broadly, **an unbiased estimator of a scalar objective does not, under direct backpropagation, automatically yield an unbiased estimator of that objective's gradient** (see also [KL Estimators in RL](https://andypeng05.github.io/notes/kl-estimators/)).

## Connection to Supervised Fine-Tuning

Under the same fixed prefix, let $$T$$ be the next-token distribution of demonstration data. The expected supervised fine-tuning (SFT) cross-entropy loss decomposes as

$$
\mathcal L_{\rm SFT}=-\mathbb E_T[\log P]
=H(T)+D_{\rm KL}(T\|P).
$$

Since $$H(T)$$ is independent of $$\theta$$, minimizing cross-entropy is equivalent to minimizing Forward KL $$D_{\rm KL}(T\|P)$$. Writing $$P_i = e^{z_i} / \sum_m e^{z_m}$$ in terms of pre-softmax logits $$z$$, we have $$\frac{\partial \log P_i}{\partial z_j} = \delta_{ij} - P_j$$. Setting $$T=Q$$ yields

$$
\frac{\partial \mathcal L_{\rm SFT}}{\partial z_j}
= -\sum_i Q_i(\delta_{ij} - P_j)
= P_j \sum_i Q_i - Q_j
= P_j - Q_j,
$$

which reduces to $$P_j - \mathbf 1_{j = a^*}$$ for a single demonstration token $$a^*$$.

Hence, conditioned on the same prefix, SFT on samples from the reference policy $$Q$$ and direct backpropagation through $$k_3$$ on unfiltered on-policy samples from $$P$$ share the **exact same expected gradient**. Two practical differences remain. First, their variance profiles differ: SFT samples directly from $$Q$$, whereas the $$k_3$$ gradient relies on the importance ratio $$r=Q/P$$ to reweight samples from $$P$$, which can inflate single-step variance whenever $$P$$ drifts far from $$Q$$. Second, at the sequence level, SFT teacher-forcing evaluates next-token KL along demonstration prefixes, whereas GRPO's $$k_3$$ term enforces Forward KL along prefixes generated by the current policy itself—closely resembling on-policy distillation.

## Does the Identity Hold After Filtering Zero-Variance Groups?

Returning to group filtering, consider a single-token binary model with actions A (correct) and B (incorrect). Parameterize the policy by the logit difference $$z = \log\frac{P(A)}{P(B)}$$, so $$p = P(A) = \sigma(z)$$, $$P(B) = 1-p$$, and let $$q = Q(A)$$. Because $$\frac{dp}{dz} = p(1-p)$$, the token-level scores are

$$
s(A) = \frac{\partial}{\partial z}\log p = 1 - p, \qquad
s(B) = \frac{\partial}{\partial z}\log(1-p) = -p.
$$

Substituting into $$\frac{\partial k_3(a)}{\partial z} = \big(1 - Q(a)/P(a)\big)s(a)$$ gives closed-form derivatives for both tokens:

$$
\begin{aligned}
\frac{\partial k_3(A)}{\partial z} &= \left(1 - \frac{q}{p}\right)(1-p) = \frac{(p-q)(1-p)}{p}, \\
\frac{\partial k_3(B)}{\partial z} &= \left(1 - \frac{1-q}{1-p}\right)(-p) = \frac{(p-q)p}{1-p}.
\end{aligned}
$$

Notice that both terms share the same sign as $$p-q$$. Taking the unfiltered expectation under $$P$$ recovers the Forward KL gradient exactly:

$$
\begin{aligned}
\mathbb E_P\!\left[\frac{\partial k_3}{\partial z}\right]
&= p\cdot\frac{(p-q)(1-p)}{p} + (1-p)\cdot\frac{(p-q)p}{1-p} \\
&= (p-q)(1-p+p)
= p - q
= \frac{\partial}{\partial z} D_{\rm KL}(Q\|P).
\end{aligned}
$$

For reference, the exact Reverse KL gradient is

$$
\begin{aligned}
\frac{\partial}{\partial z} D_{\rm KL}(P\|Q)
&= \frac{dp}{dz}\frac{d}{dp}\!\left(p\log\frac{p}{q} + (1-p)\log\frac{1-p}{1-q}\right) \\
&= p(1-p)\log\frac{p(1-q)}{(1-p)q}.
\end{aligned}
$$

Now suppose we draw $$G=2$$ tokens per group and keep only mixed groups (one A and one B). Every retained group forces an empirical 50/50 split between A and B regardless of $$p$$. Taking the expectation under this filtered distribution yields

$$
\begin{aligned}
\mathbb E_{\rm keep}\!\left[\frac{\partial k_3}{\partial z}\right]
&= \frac{1}{2}\left(\frac{(p-q)(1-p)}{p} + \frac{(p-q)p}{1-p}\right) \\
&= (p-q)\,\frac{(1-p)^2 + p^2}{2p(1-p)} \\
&= (p-q)\left(\frac{1}{2p(1-p)} - 1\right).
\end{aligned}
$$

Because $$p(1-p) \le \frac{1}{4}$$ with equality if and only if $$p = \frac{1}{2}$$, the multiplier satisfies

$$
\frac{1}{2p(1-p)} - 1 \ge 1,
$$

with strict inequality for every $$p \neq \frac{1}{2}$$. Thus, whenever $$p \neq q$$ and $$p \neq \frac{1}{2}$$, mixed-group filtering **strictly amplifies** the $$k_3$$ gradient relative to true Forward KL, and the amplification factor diverges as $$p \to 0$$ or $$p \to 1$$.

Plugging in $$p = P(A) = 0.8$$ and $$q = Q(A) = 0.5$$ illustrates the magnitude concretely:

| Token | Score | $$\partial_z k_3$$ (fixed token) | Share before filtering | Share after filtering |
|:---|---:|---:|---:|---:|
| A | 0.2 | 0.075 | 80% | 50% |
| B | -0.8 | 1.2 | 20% | 50% |

Comparing the three gradients at $$p=0.8,\,q=0.5$$:

- **True Reverse KL gradient**: $$0.8(0.2)\log 4\approx 0.222$$;
- **Unfiltered $$\mathbb E_P[\nabla_z k_3]$$**: $$0.8(0.075)+0.2(1.2)=0.300$$, matching the Forward KL gradient $$p-q$$ exactly;
- **Filtered expected gradient**: $$(0.075+1.2)/2=0.6375 = 0.300 \times \left(\frac{1}{2(0.8)(0.2)} - 1\right) = 0.300 \times 2.125$$, matching neither Reverse KL nor Forward KL—and exceeding twice the true Forward KL gradient.

Nothing in the $$k_3$$ formula changed, yet **conditioning on group-level rewards alters the within-group token distribution entering the loss**. The on-policy cancellation $$\mathbb E_P[s]=0$$ breaks under the conditional distribution (the filtered mean score shifts to $$\frac{1}{2}(1-p) - \frac{1}{2}p = \frac{1}{2} - p = -0.3$$), and minority outcomes—which carry both a larger importance ratio $$r=Q/P$$ and a larger score magnitude $$\lvert s\rvert$$ in this example—are systematically over-represented. Even the sample mean of $$k_3$$ itself ceases to be an unbiased estimate of Reverse KL. The same caveat applies to off-policy rollout reuse: whenever tokens entering $$k_3$$ are no longer drawn strictly from the current policy $$P$$, the Forward KL gradient identity breaks down.

## In Practice: How DAPO Fills an Effective Batch

Returning to the opening engineering question, [DAPO](https://arxiv.org/html/2503.14476v1) (ByteDance Seed) adopts **batch-level dynamic refilling**: degenerate all-correct or all-incorrect groups are discarded, and the trainer continues sampling new prompts until a full batch of mixed-reward groups is collected, rather than retrying the same prompt indefinitely.

For instance, suppose an update step requires 64 valid prompts with $$G=4$$ rollouts each. If an initial generation batch of 80 prompts yields 18 all-correct groups, 12 all-incorrect groups, and 50 mixed groups, the trainer retains those 50 groups and draws from the next batch of prompts to fill the remaining 14 slots. Even if the second batch completes the step, the 30 discarded groups (120 trajectories) still consumed inference budget.

In [verl's DAPO implementation](https://github.com/verl-project/verl-recipe/blob/main/dapo/dapo_ray_trainer.py), this distinction is explicit in two separate parameters: `train_batch_size` specifies the number of valid prompts per optimizer step, while `max_num_gen_batches` caps how many generation batches may be drawn to assemble them—not a per-prompt retry limit.

This underscores the need to separate **effective groups per optimizer step** (optimization efficiency) from **total rollout tokens generated per step** (sampling efficiency). Dynamic Sampling stabilizes the former while shifting difficulty drift onto the latter: as training progresses and more prompts become all-correct, the retention rate drops and assembling a fixed-size effective batch requires increasingly more rollout tokens.

Finally, note an often-overlooked coupling between algorithm components: [DAPO removes the KL penalty](https://arxiv.org/html/2503.14476v1#S2.SS1), which sidesteps the bias of computing $$k_3$$ on filtered groups. When porting Dynamic Sampling into a GRPO setup that retains a KL penalty, one must make an explicit implementation choice: **should filtered zero-variance groups be excluded only from the reward loss, or from the KL loss as well?** Evaluating KL on the full unfiltered batch preserves the on-policy Forward KL property of $$k_3$$ at the cost of extra backward compute; excluding filtered groups from both terms reduces backward compute, but applies a biased KL gradient over a conditioned distribution. Even when both implementations feed identical samples to the reward term, their optimization trajectories can diverge materially.
