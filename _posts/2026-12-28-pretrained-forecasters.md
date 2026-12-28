---
layout: post
title: "Pretrained forecasters meet my laptop GPU: a perspective with limited compute"
use_math: true
---
# Pretrained forecasters meet my laptop GPU: a perspective with limited compute
**By Marek Oerlemans**
_December 2026_

**Code:** [github.com/moerlemans/tsfm](https://github.com/moerlemans/tsfm)

Before I moved into deep learning and AI, I started out in econometrics: the field that combines economic data
with statistics. Economic data often comes as time series, and around 2020, before the AI hype reached this
field, forecasting them meant building one model per problem by hand: modelling the seasonality, finding
structural breaks, selecting which covariates (explanatory variables) go in.

Since then, *time series foundation models* (TSFMs) have appeared: large neural networks, from Amazon, Google,
Mistral and a number of start-ups, that have already learned *how to forecast* from millions of other series.
You hand one your history and it returns a forecast, without fitting anything on your data. In this post I ask
two questions: **how good are they**, on Dutch weather data and with the compute of a laptop, and **how hard is
it to build one yourself**, on a laptop with a 4 GB GPU and synthetic data only?

**In short:**

- Big TSFMs, a tuned LightGBM (a widely used machine-learning model) and my own laptop model all forecast Dutch temperatures within a few tenths of a
  degree of each other. LightGBM is a little better.
- TSFMs win when there is little history; with years of history LightGBM wins, because a TSFM can only read a
  limited window.
- Training your own TSFM on a laptop, on synthetic data only, gets surprisingly close.
- Whatever model you pick, you still need a data scientist: to set up the problem, choose the inputs, and check
  whether the forecasts can be trusted.

[![A time series moves through time; two methods to forecast it]({{ '/assets/tsfm/timeseries.gif' | relative_url }}){: .wide}]({{ '/assets/tsfm/timeseries.gif' | relative_url }})

*The data and forecasts in this animation are real (De Bilt, June 2024); for simplicity the forecasts shown use
the temperature history only.*

---

## 1. What is a forecasting problem?

A time series is a value measured over time. Here we use an example dataset: the hourly temperature at De Bilt,
in the Netherlands. At any moment ("now") we want to predict the temperature for the next 48 hours. To predict
the future temperature we can use:

- **the past of the target itself**: the temperature so far;
- **things that are known in advance**: the time of day, the date, the height of the sun. These are
  *known-future covariates*;
- **things that are only measured up to now**: dew point, pressure, wind, cloud cover, the temperature at
  neighbouring stations. These are *past-only covariates*.

In the usual notation, $y$ is what we want to predict (the temperature some hours ahead) and $x$ is everything
we use to predict it (recent temperatures and covariates). We split the data in time: the past gives
$x\_{\text{train}}$ and $y\_{\text{train}}$, the examples a model may learn from. At "now" we only have
$x\_{\text{test}}$, from which we predict $\hat{y}\_{\text{test}}$ (a hat marks an estimate or a
prediction; here it is a prediction), and later we compare that with what really happened, $y\_{\text{test}}$.

In this post I consider two methods to turn this into a forecast.

**Method 1: a classical model (e.g. ARIMA, VAR, LightGBM).** Train the model, that is, fit its parameters, on
$x\_{\text{train}}, y\_{\text{train}}$, then predict $\hat{y}\_{\text{test}}$ from $x\_{\text{test}}$. I use LightGBM,
a widely used model built from many small decision trees. Its training examples are cut from 17 years of history (2005–2021): "these were the recent values of every variable, and this was the
temperature *h* hours later". $x\_{\text{test}}$ is the same kind of input at "now": recent values, at most a
week back, plus the sun and calendar ahead.

**Method 2: a time series foundation model (zero-shot: it has never seen your data).** The model was trained once, by its makers, on millions
of other series, and its parameters stay frozen. You hand it a window of recent data, the *context*
($x\_{\text{context}}, y\_{\text{context}}$: here the last 1024 hours ≈ 6 weeks of every variable), plus what is
known about the future ($x\_{\text{test}}$: sun and calendar), and it returns $\hat{y}\_{\text{test}}$ with its
uncertainty in one pass. (For a TSFM the recent values are already in the context, so its $x\_{\text{test}}$ is
only what is known about the future.) Nothing is fitted on your data: the model picks up the patterns of your series (its
daily cycle, how it reacts to the covariates) from the context while it makes the forecast, without changing
its parameters. This is called *in-context learning*. The context plays the role of the training data, but it
is input, not something the model is trained on.

Why only 6 weeks, and not all 17 years? Because these are big models. Running five of them on thousands of
forecasts with long contexts quickly takes too long on a laptop GPU, and each model is trained on contexts of a
limited length, beyond which it does not work reliably (section 4 shows this for my own model). On top of that,
TSFMs are usually transformers (the architecture behind ChatGPT), whose cost grows with the *square* of the
context length. 17 years of hourly data is 150,000 values per variable, far beyond what these models are built
for. LightGBM has no such limit: on the same laptop, more history is just more training examples. So 6 weeks against 17 years
is not a handicap I chose; it is what each method can do on the same hardware, which makes it a fair
comparison of what you get in practice. (Section 4 gives both exactly the same data.)

| | Classical model (LightGBM) | Time series foundation model |
|---|---|---|
| **Training** (parameters change) | on 17 years of your own history | once, by its makers, on millions of other series |
| **Input for one forecast** | $x\_{\text{test}}$: recent values (at most a week back) + what is known ahead | the context (last 6 weeks) + $x\_{\text{test}}$ |
| **Learns from your data by** | training | in-context learning; parameters stay frozen |
| **How much of your history it can use** | all of it: more history is more training rows | only what fits in its context window |

In code (leaving out the data preparation) the difference is the `.fit`:

```python
import lightgbm
from chronos import Chronos2Pipeline

# Method 1: classical model, trained on your history
model = lightgbm.LGBMRegressor(objective="l1")
model.fit(x_train, y_train)
y_test_hat = model.predict(x_test)

# Method 2: TSFM, pretrained and frozen: no .fit
model = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
quantiles, mean = model.predict_quantiles(
    [{
        "target": y_context,           # last 6 weeks
        "past_covariates": x_context,  # {name: last 6 weeks}
        "future_covariates": x_test,   # {name: next 48 h}
    }],
    prediction_length=48,
    quantile_levels=[0.1, 0.5, 0.9],
)
y_test_hat = quantiles[0][0, :, 1]  # the median
```

## 2. How good are they?

TSFM results are usually shown as a forecast plotted next to the real values, which is impossible to compare
between models, or as a normalised score averaged over many datasets, which means little in the real world.
Here every number is in **degrees Celsius**. Whether a difference of a degree matters depends on where it
is applied: baking a cake at 199 or at 200 °C makes no difference; in a weather forecast you may just notice
one degree; for your body temperature, it is the difference between healthy and feverish.

**The setup.** Hourly observations from the KNMI (the Dutch weather institute) at 32 Dutch weather stations, 2005–2025. LightGBM trains on 2005–2021,
2022–2023 is for tuning LightGBM, and **every number in this post is on 2024–2025**. Forecasts start at 00 and
12 UTC and run 48 hours ahead; every model forecasts the same ~5,900 moments (one every 8th day per station). Every
model gets the same variables: the station's own temperature, calendar and sun (known in advance), the station's
own weather (dew point, pressure, wind, cloud cover, radiation, humidity) and the temperature and pressure at its
6 nearest stations. (This is a test bed, not a weather service: real forecasts come from physical weather
models, which do far better.)

I compare five TSFMs, **Chronos-2** (Amazon), **TimesFM-3** (Google), **Timestral-209M** and **Timestral-5M**
(Mistral) and **t0** (The Forecasting Company), with **LightGBM** and three rules of thumb: *persistence* ("it
stays as warm as it is now"), *yesterday* ("the same as 24 hours ago") and *climatology* ("the typical
temperature for this station, date and hour").

**How far off are the forecasts (°C)?** The columns: the average miss (the mean absolute error, MAE, of the
median forecast) in the first 6 hours and 25–48 hours ahead; for 25–48 hours ahead also the miss that 1 forecast
in 20 exceeds, and the single worst miss. Lower is better; the best model per column is in bold (rules of thumb
not counted).

<table style="border-collapse:collapse">
<thead>
<tr style="border-bottom:3px solid #191919">
<th style="padding:4px 10px;text-align:left"></th>
<th style="padding:4px 10px;text-align:right">Average miss<br>1–6 h</th>
<th style="padding:4px 10px;text-align:right">Average miss<br>25–48 h</th>
<th style="padding:4px 10px;text-align:right">1 in 20 misses<br>is more than (25–48 h)</th>
<th style="padding:4px 10px;text-align:right">Worst miss<br>(25–48 h)</th>
</tr>
</thead>
<tbody>
<tr style=""><td colspan="5" style="padding:6px 10px 2px;font-style:italic;color:#666666">Trained on 17 years of station data</td></tr>
<tr><td style="padding:4px 10px">LightGBM</td><td style="padding:4px 10px;text-align:right"><b>0.77</b></td><td style="padding:4px 10px;text-align:right"><b>2.34</b></td><td style="padding:4px 10px;text-align:right"><b>6.1</b></td><td style="padding:4px 10px;text-align:right">17.1</td></tr>
<tr style="border-top:3px solid #191919;"><td colspan="5" style="padding:6px 10px 2px;font-style:italic;color:#666666">Time series foundation models, zero-shot</td></tr>
<tr><td style="padding:4px 10px">Timestral-209M (Mistral)</td><td style="padding:4px 10px;text-align:right">0.79</td><td style="padding:4px 10px;text-align:right">2.54</td><td style="padding:4px 10px;text-align:right">6.6</td><td style="padding:4px 10px;text-align:right"><b>14.2</b></td></tr>
<tr><td style="padding:4px 10px">Chronos-2 (Amazon)</td><td style="padding:4px 10px;text-align:right">0.83</td><td style="padding:4px 10px;text-align:right">2.54</td><td style="padding:4px 10px;text-align:right">6.5</td><td style="padding:4px 10px;text-align:right">16.0</td></tr>
<tr><td style="padding:4px 10px">TimesFM-3 (Google)</td><td style="padding:4px 10px;text-align:right">0.80</td><td style="padding:4px 10px;text-align:right">2.59</td><td style="padding:4px 10px;text-align:right">6.6</td><td style="padding:4px 10px;text-align:right">15.1</td></tr>
<tr><td style="padding:4px 10px">t0 (The Forecasting Company)</td><td style="padding:4px 10px;text-align:right">0.82</td><td style="padding:4px 10px;text-align:right">2.62</td><td style="padding:4px 10px;text-align:right">6.8</td><td style="padding:4px 10px;text-align:right">15.2</td></tr>
<tr><td style="padding:4px 10px">Timestral-5M (Mistral)</td><td style="padding:4px 10px;text-align:right">0.85</td><td style="padding:4px 10px;text-align:right">2.65</td><td style="padding:4px 10px;text-align:right">6.8</td><td style="padding:4px 10px;text-align:right">15.3</td></tr>
<tr style="border-top:3px solid #191919;"><td colspan="5" style="padding:6px 10px 2px;font-style:italic;color:#666666">Rules of thumb</td></tr>
<tr><td style="padding:4px 10px">Persistence</td><td style="padding:4px 10px;text-align:right">1.01</td><td style="padding:4px 10px;text-align:right">3.73</td><td style="padding:4px 10px;text-align:right">10.0</td><td style="padding:4px 10px;text-align:right">21.7</td></tr>
<tr><td style="padding:4px 10px">Yesterday</td><td style="padding:4px 10px;text-align:right">2.42</td><td style="padding:4px 10px;text-align:right">2.96</td><td style="padding:4px 10px;text-align:right">8.1</td><td style="padding:4px 10px;text-align:right">21.6</td></tr>
<tr><td style="padding:4px 10px">Climatology</td><td style="padding:4px 10px;text-align:right">2.98</td><td style="padding:4px 10px;text-align:right">3.06</td><td style="padding:4px 10px;text-align:right">7.9</td><td style="padding:4px 10px;text-align:right">13.9</td></tr>
</tbody>
</table>

- **They are all about equally good.** Every model is off by about 0.8 °C in the next few hours and 2.3–2.7 °C one
  to two days ahead: differences of a few tenths of a degree, which you would hardly notice in a forecast.
  On average LightGBM is a little better, mainly from 7 hours ahead (one to two days ahead by 0.2–0.3 °C, or
  8–13%): a minor difference.[^sig]
- **They all clearly beat the rules of thumb**, which are off by 3–3.7 °C one to two days ahead.
- **Their uncertainty is roughly right.** Every model also gives a range that should contain the true
  temperature 80% of the time (for LightGBM and the rules of thumb: from their errors on 2022–2023). One to two
  days ahead it does so 72–77% of the time: all slightly overconfident.
- **Big misses happen to every model**: the worst are 14–17 °C. (Climatology's worst miss is smaller only because
  it never forecasts anything unusual; on average it is far worse.)

[![The forecast moment with the largest average miss]({{ '/assets/tsfm/miss.png' | relative_url }}){: .wide}]({{ '/assets/tsfm/miss.png' | relative_url }})

This is the forecast moment where LightGBM and Timestral-209M were wrong by the most on average: 20 February 2025
at De Bilt. Warm air arrived and the temperature went from around freezing to 17–18 °C within two days. The
models forecast a rise to 5–7 °C, not 17 °C: nothing in their inputs carries information about an air mass that
is still hundreds of kilometres away. Interestingly, the two models, one trained on 17 years of data from this
station and one on millions of other series, have learned a very similar continuation: their forecasts lie
almost on top of each other.

## 3. Can I build one myself?

So far I have used TSFMs built by big companies, and they are all about equally good. But does building one
take a big company's budget, or can you get close on a laptop? Below I train my own and put it next to the
models above.

**The rules.** One laptop GPU with 4 GB, a reasonable training time (in the end about a day and a half), and **no
real data at all** (my own choice): every series the model sees in training is generated on the fly by a program. KNMI data is
only used to evaluate: the small pilot models below were checked on 2022–2023, the test years 2024–2025 were
only used for the final numbers, and I simply use the final checkpoint of the run.

**The model.** A small transformer of 5 million parameters, the size of Timestral-5M, trained on about
90 billion values (2.9 billion patches) with a quantile (pinball) loss:

- the series is cut into patches of 32 hours, which play the role of tokens in a language model: the model reads a series patch by patch, like a language model reads text token by token;
- 8 layers of width 192; attention runs along time, and 2 of the layers (the middle and the last) also attend *across* series, so the temperature can
  read its covariates and neighbours;
- each series has a role: target, covariate known in advance, or covariate known only up to now;
- the output is 21 quantiles for the next 128 hours, so one pass gives a full forecast with uncertainty.

**The data.** Using no real data, the synthetic generator *is* the training set:

- generic series: trends, seasonal cycles, noise processes, random smooth curves, sudden events;
- a weather-shaped family: a daily cycle whose strength follows the seasons, plus weather-like noise;
- groups of series with known relationships: shared drivers, lagged copies (like weather moving from one station
  to the next), covariates that drive a target.

**What I learned building it.**

1. **You need surprisingly little to get close.** Before the main run I trained small pilot models to test every
   part. The very first one, 1M parameters trained for **one hour** on synthetic data, was already within 5% of
   Timestral-5M one to two days ahead on temperature alone (on the 2022–2023 validation years; measured in
   CRPS, a score like the average miss that also rewards a good uncertainty range). The main model, 5× bigger and trained on about 20×
   more data, closed that to about 1% on the 2024–2025 test years.
2. **The data mix probably matters.** Removing the weather-shaped family made a pilot 4% worse in the first hours
   and no different one to two days ahead. A small dose of domain knowledge in the synthetic data buys a little,
   exactly where you would expect it.

**The result.** Here is the laptop model next to Timestral-5M, the best big TSFM (Timestral-209M) and LightGBM, at each lead time
(how many hours ahead the forecast is), as information is added:

- **T1**: temperature only;
- **T2**: + calendar and sun;
- **T3**: + the station's own weather;
- **T4**: + neighbouring stations (the setting of section 2).

[![My model vs Timestral-5M, the best big TSFM and LightGBM, as information is added]({{ '/assets/tsfm/ours_by_task.png' | relative_url }}){: .wide}]({{ '/assets/tsfm/ours_by_task.png' | relative_url }})

On temperature alone, one to two days ahead, the laptop model is in the pack with every other model, LightGBM
included (2.63 °C against 2.56–2.61). With everything available it still sits close: 2.67 °C one to two days
ahead, against 2.65 for Timestral-5M and 2.54 for the best big TSFM.

- **In the first hours it is somewhat weaker** than the big TSFMs (with everything available 0.95 °C, against
  0.85 for Timestral-5M and 0.79 for Timestral-209M).
- **The extra information mainly helps LightGBM.** One to two days ahead, only LightGBM clearly gains from the
  station's weather and its neighbours (2.56 → 2.34 °C); the TSFMs, mine included, stay roughly where they are.
  So that is a gap between all TSFMs and LightGBM, not something of my model alone. In the first hours the big
  TSFMs gain a little more from it than mine does.

So there is a gap to the state of the art, but it is not big. (My model is a single training run; another
random seed could move it a little either way.) Note that I did nothing beyond plain pretraining on synthetic
data: no real data and no fancy post-training. The big models are trained on real data too, and several get
extra training stages on top.

## 4. Same data for everyone: the context window

The comparison in section 2 is fair for the same hardware, but the models do not see the same data: LightGBM
learned from 17 years of this exact problem, the TSFMs saw six weeks (as explained in section 1, six weeks is
what was feasible for all five big TSFMs on a laptop; I ran only the fastest, Chronos-2, on longer windows as
well). So here I remove the difference: every model gets **exactly the same data**, the last *N* hours with all covariates,
and must forecast the next 48 hours.

[![What each model sees, and the same window for everyone]({{ '/assets/tsfm/context.gif' | relative_url }}){: .wide}]({{ '/assets/tsfm/context.gif' | relative_url }})

Three contenders:

- **Chronos-2**, as accurate as Timestral-209M one to two days ahead but three times faster, so I could run it at
  five context lengths;
- **my model**, trained on windows of at most 2048 hours;
- **LightGBM on the window only.** Because the window is all the data it may use, and every forecast has a
  different window, a new LightGBM is fitted on the examples inside each window. That is the fair counterpart of a
  TSFM reading a new context at every forecast. (In practice you would never do this; you would train once on
  all your history, as in section 2.)

[![Accuracy against context length, same window for every model]({{ '/assets/tsfm/context.png' | relative_url }}){: .wide}]({{ '/assets/tsfm/context.png' | relative_url }})

**With the same, limited data, the TSFMs are better.** With one week of history, Chronos-2 is off by 0.9 °C in
the first hours and 2.7 °C one to two days ahead; LightGBM, fitted on that same week, is off by 1.2 °C and 3.1 °C, in the
first hours even worse than "it stays like this". With six weeks the gap shrinks (0.8 vs 1.1 °C, 2.5 vs 2.7 °C),
but the TSFM is still ahead, and even my laptop model beats LightGBM on the same week (2.8 vs 3.1 °C one to two
days ahead). This is what pretraining
buys: the TSFM already knows what a daily cycle and a cold front look like, and does not have to learn it from a
few hundred examples.

**The more data, the smaller the difference.** With three months LightGBM is 2.7 °C off one to two days ahead
against 2.5 for Chronos-2; with almost a year the two are level (2.5 °C), although in the first hours the TSFM is
still clearly better (0.8 vs 1.0 °C).

**My own model fails on context lengths it has never seen.** It was trained on windows of at most 2048 hours
(12 weeks, forecast included). Up to there it behaves like a TSFM should, and gets a little better with more
context. With almost a year of context, longer than anything it saw in training, it breaks: its error one to
two days ahead jumps from 2.7 to 3.6 °C, worse than simply forecasting "the same as yesterday" (3.0 °C). Likely
causes: it meets positions further back than it ever saw, and its scaling of the series now mixes summer and
winter.

**And the TSFMs cannot use long histories.** More context helps Chronos-2 up to about three months, then it
flattens, still short of LightGBM trained on 17 years (dashed line, 2.3 °C). Training and running
these big models on long contexts is expensive, so TSFMs are built for weeks to months, not years. LightGBM simply turns more history into more training rows.

**What it costs:**

| | Training | Forecasting (all ~5,900 forecasts) |
|---|---|---|
| LightGBM, 17 years | ~40 minutes on a laptop CPU | seconds on CPU |
| Big TSFMs | none (someone else paid) | ~1–4 hours on a 4 GB laptop GPU |
| My 5M TSFM | ~1.5 days on a laptop GPU | a few minutes on the laptop GPU |
| LightGBM on the window only | a new small model per forecast | hours to days per context length on CPU |

For a forecast that runs every day, that matters as much as the accuracy: the big TSFMs need a GPU and hours
where LightGBM needs a CPU and seconds.

## 5. Conclusion

- **All models produce useful forecasts, and they are all about equally good.** Big TSFMs, a tuned LightGBM and a model
  trained on a laptop all land within a few tenths of a degree of each other, and all clearly beat the rules of
  thumb.
- **With little data, a TSFM is better; with lots of data, LightGBM is.** Given the same few weeks, the TSFMs
  win. But their context window limits how much history they can use, and that is where LightGBM, trained on
  17 years, pulls ahead.
- **Training your own TSFM is not that hard.** On temperature alone, one to two days ahead, one hour on a laptop
  gets you within 5% of Mistral's small model and a day and a half within about 1%, on synthetic data only. With all
  inputs available it is level with Mistral's small model one to two days ahead and about 0.1 °C behind the best
  big TSFM, a bit more in the first hours. It does not quite match the state of the art, but the gap is small,
  and it is fair to ask whether it matters, given that the state of the art in practice is often a well-tuned
  LightGBM. One caveat: it breaks on contexts longer than it was trained on.

**Why this matters anyway.** TSFMs do not have to beat a well-built model to be valuable. There is probably
still a lot that could be predicted or optimised from data that already exists, and someone has to make sure that
actually happens. TSFMs are one more tool for that, with real value, just as regression and LightGBM have. That
is also why the hype around TSFM companies is a good thing: it draws attention to this whole kind of work. But
the tool does not do the work by itself: you still need a data scientist to set up the problem and check the
results, and engineers to get the data in and the forecasts out.

[^sig]: Paired tests over the forecast days (block bootstrap and Diebold–Mariano, on the CRPS):
    from 7 hours ahead LightGBM is significantly better than every TSFM (by 7–14%, p < 0.01); in the first hours
    Timestral-209M and TimesFM-3 are statistically tied with it. Statistically different is not the same as
    meaningfully different: with thousands of forecasts even small differences become significant, and whether
    0.2–0.3 °C matters depends on what you use the forecast for.

**Limitations.** One dataset, one variable (temperature), one country. Temperature is smooth and strongly
seasonal; series like retail demand (many short, intermittent series, promotions) may behave differently. "Zero-shot" means the big models never
saw *our* data during this project; their pretraining data may well include weather series.

**Code.** Everything is open source: the synthetic data generator, the training and evaluation code and the
configs.
