---
layout: default
title: "Thinking longer: a looped transformer that solves mazes it has never seen"
use_math: true
---

# Thinking longer: a looped transformer that solves mazes it has never seen
**By Marek Oerlemans**
_December 2026_

<!--
DRAFT. The HTML comments hold the points that must be in each section (they don't show on the
rendered page, but they are in the page source: remove them before publishing).
-->

A normal neural network spends the same amount of compute on every input: an easy question and a
hard one both go through the same stack of layers once. A *looped* transformer works differently.
It applies the same small block of layers over and over, so you can decide at test time how long it
gets to think. I wanted to see whether that actually works: if you train such a model on small
mazes, can it solve much bigger ones simply by looping longer? That would be useful: big problems
are expensive to train on, and "spend more compute on harder problems" is also the idea behind the
newer chatbots that think before they answer.

It can. The model gets a maze and marks, for every cell, whether it's on the path from start to
goal; a maze counts as solved only if every cell is right. Trained on mazes of at most 12×12 with
30 passes through its loop, a model with fewer than a million parameters solves 0% of 33×33 mazes
at those 30 passes, and 62% when it gets 1500 passes.

In the animation below, the counter in the middle shows how many passes the model has made so far;
it jumps in steps of 10, and the pulse goes once around the loop per 10 passes. On the right, the
cells it marks as path at that count are filled in: green if they really are on the path, blue if
not. In between, the prediction of every single pass shows up in faint blue. The thin green line
with arrows is the true path, from the green start to the red goal.

![A 33×33 maze goes into the looped network; the predicted path grows with every pass]({{ '/assets/looped-transformer-mazes/hero.gif' | relative_url }})

## Looped transformers

<!--
POINTS:
- Bird's eye view of looped transformers.
- They save parameters.
- They have the potential to allow more reasoning once the model is trained
  (spend more compute at test time by looping more).
-->

A standard transformer is a fixed stack of layers, each with its own weights, and the input goes
through every layer exactly once. A looped transformer reuses its layers. Mine has three parts
(the names come from Geiping et al., 2025):

- a **prelude** that reads the input once,
- a **core** of two transformer blocks that is applied again and again; one application is one
  *pass*,
- a **coda** that turns the final state into an answer.

At every pass the encoded input is fed back into the core, so the model never loses sight of the
problem while it's working on it.

This has two nice properties. The first is that it **saves parameters**. My model stores 0.88M
parameters. At 30 passes it computes as deep as a 62-block network, which would need about 14M
parameters if every block had its own weights; at 1500 passes, that's 678M. The second is more
interesting: the amount of compute is **no longer fixed by the architecture**. You can run a
trained model for more passes than it was trained with. If it has learned an iterative procedure
rather than a fixed function, extra passes should let it solve harder problems. It can *think
longer*.

![The loop and how it is trained]({{ '/assets/looped-transformer-mazes/infographic.png' | relative_url }})

*Figure 1. Top: the looped network and the same network unrolled, with what it stores versus how
much compute it does. Bottom: the two parts of the training loss, explained in the next section.*

## Making the loop learn

<!--
POINTS:
- The tricks needed to make it train: limited backprop (stop-gradient: gradient only through the
  last 5 of 30 passes) and the progressive loss next to it (random start, random length).
-->

*In short: training a loop is fiddly, and two tricks are at the heart of it. If you don't care how, skip to
[the task](#the-task-mazes).*

The obvious way to train a loop is to run it 30 times, compute the loss, and backpropagate through
all 30 passes. That didn't work well for me: the gradient gets multiplied through 30 copies of the
same layers, and training was unstable, with huge gradient spikes, or even collapsed to predicting
the same thing for every input. Two tricks are at the heart of the version that works.

**Limited backprop.** The main loss is still taken after 30 passes, but only the last 5 passes get
a gradient. The first 25 run without gradient tracking, and their output is treated as a fixed
starting point: a *stop-gradient*. The model still learns what to do at pass 30, but the gradient
only travels through 5 copies of the core instead of 30.

**Progressive loss** (Bansal et al., 2022). Next to the 30-pass loss, with equal weight, every
training step adds a second loss with a random length. First the model runs a random number of
passes without gradient (0 to 29), then a random number of passes with gradient from wherever it
ended up (1 up to the passes that are left), and then it's scored. So the model can't memorise
"what to do at pass 17". It has to learn a step that **improves any intermediate state**, which is
exactly what you need if extra passes at test time should help rather than hurt. This term can
still backprop through up to 30 passes, but because its length is random, it's 8 passes on
average.

To be honest about what fixed the instability: the progressive loss was there from the start, and
limited backprop came in together with a lower learning rate and a bounded gate on the input
injection. With all three, training was stable, but I didn't test them one at a time.

## The task: mazes

<!--
POINTS:
- Introduce the specific problem: mazes.
-->

Mazes are a nice test because "thinking longer" has a clear meaning: a longer path takes more
steps to trace, and you can make the problem harder just by making the maze bigger. Recurrent
networks that extrapolate to bigger mazes are not new: recurrent convolutional networks already do
this, on much bigger mazes than I use here (Schwarzschild et al., 2021; Bansal et al., 2022), and
looped transformers have been shown to generalise to longer inputs on other tasks (Fan et al.,
2024). What I wanted to know is whether a small looped transformer can learn to do it on mazes.

Every maze is an $n \times n$ grid made with a randomised depth-first search, so there is exactly
one route between any two cells. Each cell is one token with six input features: its four walls,
and whether it's the start or the goal. For every cell, the model predicts whether it's on the
path from start to goal. A maze only counts as solved if **every** cell is right.

## First try: 9×9 mazes

<!--
POINTS:
- Show the validation results on 9x9.
-->

I first trained on 50,000 mazes of 9×9, with 30 passes. The model learns the task: it solves 99.5%
of new 9×9 mazes. You can see the loop at work if you look pass by pass. After 1 pass it solves
almost nothing (7%), after 5 passes 78.5%, and from about 8 passes on nearly everything (99%). It
doesn't jump to the answer; it builds the path up over several passes.

But it doesn't work on bigger mazes. On 13×13 it solves 2% at 30 passes, and only 4% with 500
passes. On 19×19 and up it solves nothing at all, however long it loops, and its internal state
never settles. Extra passes can't help if a single pass already breaks on a bigger grid.

## Scaling up to bigger mazes

<!--
POINTS:
- We want to consider bigger mazes, so we need more fixes:
  - multiple training sizes,
  - clipped RoPE,
  - Scalable-Softmax (under clipped RoPE: both make the network indifferent to the size),
  - harder (longer-path) training mazes.
-->

*In short: the model has to work the same way on a big maze as on the small ones it was trained on.
If you don't care how, skip to [the results](#results).*

So a single pass has to work on any maze size. I made three kinds of changes. The training mazes stay small
(5×5 to 12×12), so everything from 13×13 to 33×33 is still out of sample.

**Multiple training sizes.** Instead of only 9×9, the 50,000 training mazes are spread evenly over
sizes 5 to 12, one size per batch. The model can no longer tune itself to one grid size.

**Making the network indifferent to the maze size.** Two changes make attention behave the same on
a small and a large grid.

- *Clipped RoPE.* Rotary position encodings (RoPE) tell attention how far apart two cells are. On a
  bigger maze the model meets distances it has never seen, the most likely reason the 9×9 model
  broke. So I clip the relative offset at 2 cells in each direction, a 2D version of ReRoPE (Su, 2023):
  direct neighbours (an offset of -1, 0 or +1 per axis) keep their exact offset, and everything 2 or
  more cells away is just "far, in this direction". A bigger maze then contains no distance the model hasn't seen. Attention itself stays
  global: every cell can still look at every other cell.
- *Scalable-Softmax* (Nakanishi, 2025). The more tokens a softmax has to cover, the more thinly it
  spreads its attention. Scalable-Softmax multiplies the attention scores by $s \log T$, with $T$
  the number of tokens and $s$ learned, so attention stays as sharp over the 1,089 cells of a 33×33
  maze as over the 81 cells of a 9×9 maze.

**Harder training mazes.** With a random start and goal, most paths in small mazes are short (the
median is 8 cells at 5×5 and 31 at 12×12), while paths in big mazes are long (114 at 25×25, 174 at
33×33). An earlier model solved big mazes almost only when the path happened to be short. So for
half of the training mazes I put the goal among the 25% of cells farthest from the start. That
raises the median 12×12 training path from 31 to 49 cells.

## Results

<!--
POINTS:
- Show the final results.
- (Main message: results relative to the 30 trained passes; everything gained beyond 30 passes is
  "thinking longer".)
-->

The final model was trained for 60 epochs with 30 passes. I test it on 200 new mazes per size and
vary the number of passes at test time.

![Percentage of mazes solved vs number of passes, per maze size]({{ '/assets/looped-transformer-mazes/results.png' | relative_url }})

*Figure 2. Percentage of test mazes solved exactly, against the number of passes at test time (log
scale). The dashed line marks the 30 passes the model was trained with; everything to the right of
it is thinking longer than it was trained to.*

| size | seen in training? | 10 passes | 20 | **30 (trained)** | 60 | 120 | 500 | 1000 | 1500 |
|---|---|---|---|---|---|---|---|---|---|
| 9×9 | yes | 99.5% | 100% | **100%** | 100% | 100% | 100% | 100% | 100% |
| 13×13 | no | 38% | 94.5% | **99.5%** | 100% | 100% | 100% | 100% | 100% |
| 19×19 | no | 1% | 18.5% | **56%** | 90% | 93.5% | 97.5% | 98.5% | 98% |
| 25×25 | no | 0% | 0% | **2%** | 35.5% | 68% | 86.5% | 87.5% | 89.5% |
| 33×33 | no | 0% | 0% | **0%** | 0.5% | 9% | 45.5% | 56% | 61.5% |

**Bigger mazes need more passes, and the model uses them.** At its training budget of 30 passes,
the model solves 2% of the 25×25 mazes and none of the 33×33 ones. Just letting it run longer
brings that to 89.5% and 61.5% at 1500 passes, and 33×33 is still going up. Nearly all of the
out-of-sample performance comes *after* the number of passes it was trained with.

**It solves long paths, not just lucky short ones.** At 33×33 with 1500 passes, paths of more than
300 cells are solved 69% of the time (25 of the 36 such mazes). That's more than two and a half
times the longest path in the training data (113 cells).

Thinking longer isn't free, of course: 1500 passes on one 33×33 maze take about 30 to 40 seconds on
my laptop GPU, against under a second for 30 passes.

**Extra passes rarely hurt.** Once a maze is solved, it almost always stays solved. Of the mazes
solved at some point, only a few were lost again by pass 1500: 2 of 198 at 19×19, 7 of 186 at
25×25, and 5 of 128 at 33×33.

## So what?

<!--
POINTS:
- Back to the intro.
- We could make a transformer learn to solve mazes.
- Looping made it adaptable in the amount of compute it uses, and this clearly had an effect.
- So looped transformers are a very good idea.
- Caveat: we had a lot of data, and we could make the data harder where necessary.
-->

I set out to see whether a looped transformer can *think longer*, and it can. A model with under a
million parameters learned to solve mazes, and because it's a loop, how much compute it spends is
a choice you make at test time, not something fixed by the architecture. That choice matters: on
25×25 and 33×33 mazes, far bigger than anything it was trained on, it goes from almost nothing at
its training budget of 30 passes to solving most of them when it gets hundreds of passes. The loop
learned a procedure that keeps improving its answer for hundreds of passes beyond what it was
trained for. That makes looped transformers a very promising direction for problems where you want
to spend more compute on harder inputs.

There is a big caveat, though. Mazes are a friendly setting. I could generate as much training data
as I wanted (50,000 mazes, and more would have been free), and when the model failed on long paths,
I could simply make the training mazes harder. In most real problems you can do neither, so how
much of this carries over to tasks with limited, fixed data is an open question. I also didn't
compare with a non-looped network of the same depth, and every result comes from a single trained
model.

<!--
SUGGESTION (remove if not wanted): an honest note on what is and isn't proven.
Clearly shown by a comparison: harder (longer-path) training mazes (run 7 vs 9: long paths go from
~0% to about as often as short ones), longer training (run 9 vs 10).
Not separately tested: progressive loss, limited backprop (came with lower lr + bounded gate),
clipped RoPE (only tested together with multi-size training), multiple sizes, Scalable-Softmax.
-->

The code and all numbers are on [GitHub](https://github.com/moerlemans/looped-transformers-maze).

## References

- Bansal, A. et al. (2022). End-to-end algorithm synthesis with recurrent networks: logical extrapolation without overthinking. NeurIPS 2022.
- Fan, Y. et al. (2024). Looped transformers for length generalization. arXiv:2409.15647.
- Geiping, J. et al. (2025). Scaling up test-time compute with latent reasoning: a recurrent depth approach. arXiv:2502.05171.
- Nakanishi, K. M. (2025). Scalable-Softmax is superior for attention. arXiv:2501.19399.
- Schwarzschild, A. et al. (2021). Can you learn an algorithm? Generalizing from easy to hard problems with recurrent networks. NeurIPS 2021.
- Su, J. (2023). Rectified rotary position embeddings (ReRoPE). Blog post, kexue.fm.
