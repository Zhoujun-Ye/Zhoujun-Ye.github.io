---
title: "When GRPO Gets Four Identical Rewards, Should We Sample Again?"
lang: en
excerpt: "When all rollouts on a prompt receive identical binary rewards in GRPO, how should remaining sampling budget be allocated? We analyze group-relative gradients, implicit prompt weighting, and why filtering zero-variance groups breaks the equivalence between k₃ gradients and Forward KL."
tags: [GRPO, KL, SFT]
featured: true
---

Consider a standard scenario in RLVR (Reinforcement Learning with Verifiable Rewards): given a math problem, the policy generates four independent solutions, and the verifier marks all four incorrect. With four rollouts of sampling budget remaining, should we sample again on the same prompt or allocate the budget to a new prompt?

If those four solutions had been **all correct**, should the decision remain the same?

Intuitively, practitioners tend to skip prompts that are already all-correct and retry prompts that are all-incorrect. Yet if the objective is simply to obtain non-zero reward variance within a group, do all-correct and all-incorrect groups actually differ structurally? Below, we examine this question from four angles: gradient decomposition, posterior budget allocation, implicit prompt weighting, and the behavior of the $$k_3$$ KL estimator under sample filtering.

* Contents
{:toc}

## Which Part of the Gradient Vanishes?

Consider outcome-only GRPO as introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300). For a given prompt, we draw $$G$$ independent rollouts under a fixed policy, assigning each trajectory a binary reward $$R_i \in \{0, 1\}$$. Normalized by the group population standard deviation, the advantage is

$$
A_i = \frac{R_i-\bar R}{\sqrt{\bar R(1-\bar R)}+\epsilon}.
$$

When all rollouts succeed ($$\bar R=1$$) or all fail ($$\bar R=0$$), every reward equals the group mean and every advantage is zero. **Crucially, only the reward-driven policy gradient vanishes.** If the training objective includes an explicit KL penalty term, zero-variance groups still contribute regularization gradients toward the reference policy. Dropping the entire group therefore removes those KL updates as well.

Suppose instead that we keep the four incorrect trajectories and draw one additional rollout that happens to be correct. Neglecting the small constant $$\epsilon$$, the recomputed advantages across the five rollouts become

$$
(-1/2,\;-1/2,\;-1/2,\;-1/2,\;+2).
$$

Under a group-relative baseline, whether a trajectory produces a learning signal is not an intrinsic property of the trajectory itself—it depends on the contrast set in which it is evaluated. The fifth rollout does not merely contribute its own positive advantage; it also assigns non-zero negative advantages to the four existing trajectories so they participate in the update. Discarding the initial trajectories and resampling from scratch forfeits that already-paid generation budget. Accordingly, continuing on the same prompt splits into two distinct mechanisms: **appending** to the existing group, or **resampling** a fresh group on the same prompt.

## How Should Remaining Sampling Budget Be Allocated?

Let $$p$$ denote the current policy's single-rollout pass probability on a prompt. Across $$G$$ independent rollouts, excluding the degenerate all-correct and all-incorrect outcomes, the probability of observing non-zero reward variance is

$$
m_G(p)=1-p^G-(1-p)^G.
$$

Given four initial failures and $$B$$ remaining rollouts:
- **Append**: the combined group only needs at least one success in the next $$B$$ draws, which occurs with probability $$1-(1-p)^B$$ (or $$1-p^B$$ after four initial successes);
- **Resample**: discarding the initial trajectories requires the $$B$$ new draws alone to contain both outcomes, occurring with probability $$m_B(p)$$;
- **New prompt**: drawing $$B$$ rollouts on a fresh prompt succeeds with probability governed by the prior over prompt pass rates.

Because the true $$p$$ is unknown—and four consecutive failures themselves carry information about $$p$$—the decision depends on the posterior over $$p$$.

Assume prompt pass rates are drawn i.i.d. from a uniform prior, $$p \sim \mathrm{Uniform}(0,1)$$. After four failures, the posterior updates to $$\mathrm{Beta}(1,5)$$; after four successes, to $$\mathrm{Beta}(5,1)$$. Under this symmetric prior, the optimal decisions for all-incorrect and all-correct groups are exact mirror images.

{% include grpo-budget.html %}

Taking the four-failure case, the posterior density is $$5(1-p)^4$$. With $$B=4$$ additional rollouts, the posterior probability of remaining all-incorrect is $$\int_0^1 5(1-p)^8\,dp=5/9$$, leaving a $$4/9$$ chance of obtaining mixed outcomes by appending. Resampling a fresh group of four further subtracts the $$1/126$$ probability that all four new rollouts succeed. Switching to a new prompt resets to the uniform prior, yielding a mixed-outcome probability of $$1-2/5=3/5$$.

**Under a uniform prior, switching to a new prompt strictly outperforms appending whenever $$B\ge 2$$; appending wins only when $$B=1$$.** This reflects a direct trade-off between reusing sunk trajectories and posterior difficulty shift: appending leverages four rollouts already in hand, but four consecutive failures pull the posterior mass toward $$p\approx 0$$, whereas an unseen prompt is more likely to lie in the moderate-difficulty regime where $$m_B(p)$$ is large. Only at $$B=1$$—where a single rollout on a new prompt has zero variance by construction—does trajectory reuse prevail.

Historical statistics across checkpoints can reverse this conclusion. If recent checkpoints already establish that a prompt's pass rate is near $$p=1/2$$, four failures represent an unlikely fluctuation rather than evidence of an impossible problem; appending four more rollouts then yields at least one success with probability 93.75%, making continuation far preferable to switching.

This also resolves the tension with our initial intuition. When the objective is strictly maximizing the probability of non-zero group variance, all-correct and all-incorrect groups are mathematically symmetric under a symmetric prior. From the perspective of capability expansion, however, sampling a rare correct reasoning path on a hard prompt typically carries greater marginal value than sampling an occasional error on an easy prompt—provided the verifier is reliable, since false positives would instead amplify reward-hacking noise.

## How Sampling Strategies Reweight Prompts

To isolate how sampling strategies affect the optimization direction, consider a simplified on-policy update with uniform trajectory weights, no clipping, and no length normalization. Let $$s_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$$ denote the sequence-level score function. If $$k$$ of the $$G$$ rollouts are correct ($$0<k<G$$), and $$\bar s_+$$, $$\bar s_-$$ denote the mean scores of the correct and incorrect subsets respectively, neglecting $$\epsilon$$ simplifies the reward policy-gradient ascent direction to

$$
\hat g=\frac1G\sum_i A_i s_i
=\frac{\sqrt{k(G-k)}}{G}(\bar s_+-\bar s_-).
$$

This decomposition separates two effects. The scalar prefactor $$\frac{\sqrt{k(G-k)}}{G}=\sqrt{\bar R(1-\bar R)}$$ equals the group's binary reward standard deviation and depends solely on the empirical pass rate; the vector difference $$\bar s_+-\bar s_-$$ captures how far correct and incorrect trajectories separate in parameter space. For example, 1-of-5 yields a scalar factor of 0.4 whereas 2-of-4 yields 0.5: standard-deviation normalization does not flatten difficulty weighting, but compresses the unnormalized quadratic factor $$\bar R(1-\bar R)$$ into a linear standard deviation. Because rare correct solutions often diverge substantially from failed attempts in score space, comparing the scalar prefactor alone does not determine which group produces a larger gradient norm.

Next, consider the prompt distribution $$d(x)$$. Suppose each prompt is sampled once per group and, following Dynamic Sampling in [DAPO Section 3.2](https://arxiv.org/html/2503.14476v1), only mixed-reward groups are retained. The retained prompts then follow

$$
d_{\rm keep}(x)\propto d(x)\,m_G(p_x).
$$

A common misconception is that because filtering increases the share of medium-difficulty prompts in a batch, it rotates the expected reward gradient. **In fact, unfiltered GRPO already weights prompts implicitly by $$m_G(p_x)$$**, since degenerate groups contribute zero gradient. Assuming equal weight per group, averaging over retained groups merely removes zero-gradient terms from the denominator—rescaling the expected gradient by the inverse retention rate. It alters the effective step magnitude, not the expected optimization direction.

This invariance does **not** carry over to the KL penalty. DAPO removes the KL term altogether; if we keep the KL penalty in GRPO and evaluate it on the same filtered batch, the sampling distribution is no longer unchanged, as we quantify below.

By contrast, **resampling the same prompt repeatedly** until a mixed group appears *does* alter the expected gradient direction. For any prompt with $$0<p_x<1$$, the prompt is guaranteed to contribute exactly one group at an expected rollout cost of $$1/m_G(p_x)$$ groups. This spends extra compute to cancel the implicit $$m_G(p_x)$$ weighting, shifting gradient weight toward extreme-difficulty prompts near $$p_x \approx 0$$ or $$1$$. If each prompt is capped at $$K$$ group attempts, its retention probability becomes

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

Because $$\mathbb E_P[r]=1$$, the first two terms cancel in expectation, leaving $$\mathbb E_P[k_3(a)]=D_{\rm KL}(P\|Q)$$—an unbiased estimator of Reverse KL. Now consider what happens when the sampled token $$a$$ is treated as a constant and we differentiate $$k_3(a)$$ directly with respect to $$\theta$$. Writing $$s(a)=\nabla_\theta\log P(a)$$, we obtain

$$
\nabla_\theta k_3(a)=(1-r)s(a).
$$

Under strictly on-policy, unfiltered sampling from $$P$$, taking the expectation gives

$$
\begin{aligned}
\mathbb E_P[\nabla k_3]
&=\mathbb E_P[s]-\mathbb E_Q[s]\\
&=-\mathbb E_Q[s]\\
&=\nabla D_{\rm KL}(Q\|P).
\end{aligned}
$$

The pivotal step is the score-function identity $$\mathbb E_P[s]=0$$. Where did the Reverse KL gradient go? Differentiating the full expectation $$\mathbb E_P[k_3]$$ requires accounting for both the parameter dependence inside $$k_3(a)$$ and its effect on the sampling distribution $$P_\theta(a)$$:

$$
\nabla\mathbb E_P[k_3]
=\mathbb E_P[\nabla k_3]+\mathbb E_P[k_3 s].
$$

Backpropagating through $$k_3$$ on fixed rollout tokens keeps only the first term and drops the second score-function term. Adding both terms recovers the true Reverse KL gradient $$\mathbb E_P[\log(P/Q)\,s]$$ (corresponding to incorporating $$-\log(P/Q)$$ into the reward under policy gradients). Differentiating $$k_3$$ directly is therefore not an approximation to the Reverse KL gradient—it targets Forward KL exactly. More broadly, **an unbiased estimator of a scalar objective does not, under direct backpropagation, automatically yield an unbiased estimator of that objective's gradient** (see also [KL Estimators in RL](https://andypeng05.github.io/notes/kl-estimators/)).

## Connection to Supervised Fine-Tuning

Under the same fixed prefix, let $$T$$ be the next-token distribution of demonstration data. The expected supervised fine-tuning (SFT) cross-entropy loss decomposes as

$$
\mathcal L_{\rm SFT}=-\mathbb E_T[\log P]
=H(T)+D_{\rm KL}(T\|P).
$$

Since $$H(T)$$ is independent of $$\theta$$, minimizing cross-entropy is equivalent to minimizing Forward KL $$D_{\rm KL}(T\|P)$$. Setting $$T=Q$$, differentiating with respect to the pre-softmax logits yields $$P-Q$$ (reducing to a one-hot target for a single demonstration).

Hence, conditioned on the same prefix, SFT on samples from the reference policy $$Q$$ and direct backpropagation through $$k_3$$ on unfiltered on-policy samples from $$P$$ share the **exact same expected gradient**. Two practical differences remain. First, their variance profiles differ: SFT samples directly from $$Q$$, whereas the $$k_3$$ gradient relies on the importance ratio $$r=Q/P$$ to reweight samples from $$P$$, which can inflate single-step variance whenever $$P$$ drifts far from $$Q$$. Second, at the sequence level, SFT teacher-forcing evaluates next-token KL along demonstration prefixes, whereas GRPO's $$k_3$$ term enforces Forward KL along prefixes generated by the current policy itself—closely resembling on-policy distillation.

## Does the Identity Hold After Filtering Zero-Variance Groups?

Returning to group filtering, consider a single-token counterexample with two actions, A and B, where only A is correct. Let $$P(A)=0.8$$ and $$Q(A)=0.5$$, and differentiate with respect to the logit difference $$z=\log(P(A)/P(B))$$. Suppose we sample $$G=2$$ tokens per group and retain only mixed groups (one A and one B).

| Token | Score | $$\partial_z k_3$$ (fixed token) | Share before filtering | Share after filtering |
|:---|---:|---:|---:|---:|
| A | 0.2 | 0.075 | 80% | 50% |
| B | -0.8 | 1.2 | 20% | 50% |

Under $$P$$, token A appears 80% of the time, yet every retained group contains exactly one A and one B (50% each). Comparing the three gradients:

- **True Reverse KL gradient**: $$0.8(0.2)\log 4\approx 0.222$$;
- **Unfiltered $$\mathbb E_P[\nabla_z k_3]$$**: $$0.8(0.075)+0.2(1.2)=0.300$$, matching the Forward KL gradient exactly;
- **Filtered expected gradient**: $$(0.075+1.2)/2=0.6375$$, matching neither Reverse KL nor Forward KL—and exceeding twice the true Forward KL gradient.

Nothing in the $$k_3$$ formula changed, yet **conditioning on group-level rewards alters the within-group token distribution entering the loss**. Two consequences follow. First, the on-policy cancellation $$\mathbb E_P[s]=0$$ breaks under the conditional distribution (the mean score shifts to $$-0.3$$). Second, filtering systematically over-represents minority outcomes (B jumps from 20% to 50%), which in this example carry both the larger importance ratio $$r=Q/P$$ and the larger score magnitude $$\lvert s\rvert$$. More generally, in this binary setting, whenever $$P\neq Q$$ and $$P(A)\neq 0.5$$, mixed-group filtering strictly amplifies the $$k_3$$ gradient relative to Forward KL, with the amplification factor diverging as $$P(A)$$ approaches 0 or 1. Even the sample mean of $$k_3$$ itself ceases to be an unbiased estimate of Reverse KL. The same caveat applies to off-policy rollout reuse: whenever tokens entering $$k_3$$ are no longer drawn strictly from the current policy $$P$$, the Forward KL gradient identity breaks down.

## In Practice: How DAPO Fills an Effective Batch

Returning to the opening engineering question, [DAPO](https://arxiv.org/html/2503.14476v1) (ByteDance Seed) adopts **batch-level dynamic refilling**: degenerate all-correct or all-incorrect groups are discarded, and the trainer continues sampling new prompts until a full batch of mixed-reward groups is collected, rather than retrying the same prompt indefinitely.

For instance, suppose an update step requires 64 valid prompts with $$G=4$$ rollouts each. If an initial generation batch of 80 prompts yields 18 all-correct groups, 12 all-incorrect groups, and 50 mixed groups, the trainer retains those 50 groups and draws from the next batch of prompts to fill the remaining 14 slots. Even if the second batch completes the step, the 30 discarded groups (120 trajectories) still consumed inference budget.

In [verl's DAPO implementation](https://github.com/verl-project/verl-recipe/blob/main/dapo/dapo_ray_trainer.py), this distinction is explicit in two separate parameters: `train_batch_size` specifies the number of valid prompts per optimizer step, while `max_num_gen_batches` caps how many generation batches may be drawn to assemble them—not a per-prompt retry limit.

This underscores the need to separate **effective groups per optimizer step** (optimization efficiency) from **total rollout tokens generated per step** (sampling efficiency). Dynamic Sampling stabilizes the former while shifting difficulty drift onto the latter: as training progresses and more prompts become all-correct, the retention rate drops and assembling a fixed-size effective batch requires increasingly more rollout tokens.

Finally, note an often-overlooked coupling between algorithm components: [DAPO removes the KL penalty](https://arxiv.org/html/2503.14476v1#S2.SS1), which sidesteps the bias of computing $$k_3$$ on filtered groups. When porting Dynamic Sampling into a GRPO setup that retains a KL penalty, one must make an explicit implementation choice: **should filtered zero-variance groups be excluded only from the reward loss, or from the KL loss as well?** Evaluating KL on the full unfiltered batch preserves the on-policy Forward KL property of $$k_3$$ at the cost of extra backward compute; excluding filtered groups from both terms reduces backward compute, but applies a biased KL gradient over a conditioned distribution. Even when both implementations feed identical samples to the reward term, their optimization trajectories can diverge materially.
