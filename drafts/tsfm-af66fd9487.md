---
layout: post
title: "Laptop vs. Mistral: can I train my own time series foundation model?"
permalink: /drafts/tsfm-af66fd9487/
sitemap: false
noindex: true
---
# Laptop vs. Mistral: can I train my own time series foundation model?
**By Marek Oerlemans**
_December 2026_

**Code:** [github.com/TODO/tsfm](https://github.com/TODO/tsfm) · **Trained model (5M parameters):** [TODO checkpoint link](https://github.com/TODO/tsfm/releases)

I have a background in econometrics, and time series come back there all the time: autoregressive models,
seasonality, choosing which explanatory variables go in, and one carefully specified model per problem.

Since then I have moved to deep learning, mostly for computer vision, while always keeping a side eye on what is
happening in econometrics and forecasting. That is how I came across *prior-data fitted networks* (PFNs: networks trained on simulated datasets to do
the whole fit-and-predict in one pass) and *time series foundation models* (TSFMs), the same idea for forecasting. This project is me finally getting my hands on them.

The idea behind PFNs and TSFMs is actually surprisingly simple. A classical forecasting model is fitted on your
history and then predicts the next values. A PFN or TSFM is a large neural network that has already learned *how
to forecast*, from millions of other series. You hand it your history and what you know about the future, and it
returns the forecast directly, without fitting anything on your data. Seen that way, both can be seen as an algorithm
with the same inputs: past data in, plus what you know about the future, and a forecast out.

In this post I try to answer two questions:

1. **How good are these models?** I compare them on Dutch weather data, with the compute of a laptop.
2. **How hard is it to build one yourself?** Can I train my own TSFM on a laptop with a 4 GB GPU, on synthetic
   data only, and how close does it get to the state-of-the-art TSFMs, several of which are commercially
   available?

**In short:**

- Big TSFMs, a tuned LightGBM and my own laptop model all forecast Dutch temperatures within a few tenths of a
  degree of each other. LightGBM is a little better.
- TSFMs win when there is little history; with years of history LightGBM wins, because a TSFM can only read a
  limited window.
- Training your own TSFM on a laptop, on synthetic data only, gets surprisingly close.
- Whatever model you pick, you still need a data scientist.

---

## 1. What is a forecasting problem?

[![A time series moves through time; two ways to forecast it]({{ '/assets/tsfm/timeseries.gif' | relative_url }}){: .wide}]({{ '/assets/tsfm/timeseries.gif' | relative_url }})

*The data and forecasts in this animation are real (De Bilt, June 2024); for simplicity the forecasts shown use
the temperature history only.*

A time series is a value measured over time: here the hourly temperature at De Bilt, in the Netherlands. At any
moment ("now") we want the temperature for the next 48 hours. How far ahead a forecast is, is its **lead time**:
"1–6 hours ahead" is the near future, "25–48 hours" is tomorrow and the day after. What we can use depends on what
we know at that moment:

- **the past of the target itself**: the temperature so far;
- **things that are known in advance**: the time of day, the date, the height of the sun. These are
  *known-future covariates*;
- **things that are only measured up to now**: dew point, pressure, wind, cloud cover, the temperature at
  neighbouring stations. These are *past-only covariates*.

There are two ways to turn this into a forecast.

**Route 1: a classical model (e.g. ARIMA, VAR, LightGBM).** Fit the model's parameters on your own history, then
apply it. In the usual notation: fit on *x_train, y_train*, then predict *ŷ_test* from *x_test*. For LightGBM (a widely used model built from many small decision trees), the
model we use here, *x_train, y_train* are millions of examples cut from 17 years of history (2005–2021): "these
were the recent values of every variable, and this was the temperature *h* hours later". *x_test* is the same
kind of input at "now": recent values, at most a week back, plus the sun and calendar ahead.

**Route 2: a time series foundation model (zero-shot).** The model is pretrained and stays frozen. You hand it
a window of recent data, the *context* (*x_context, y_context*: here the last 1024 hours ≈ 6 weeks of every
variable), plus what is known about the future (*x_predict*: sun and calendar), and it returns *ŷ_predict*, the
forecast with its uncertainty, in one step. Nothing is fitted on your data: the model learns from the context
*in context*, every time it forecasts.

So the context plays the role of the training data, but it is input, not something you fit on. Three words that
are easy to mix up, and that matter a lot in what follows:

- **training data**: what a model's weights are fitted on (LightGBM: 17 years of your history; a TSFM: millions
  of other series, before you ever touch it);
- **context**: the recent history a TSFM is handed at forecast time (here 6 weeks);
- **input**: everything a model gets when it makes one forecast (LightGBM: *x_test*, at most a week back plus
  what is known ahead; a TSFM: the context plus *x_predict*).

That makes the two routes use your data very differently:

| | Classical model (LightGBM) | Time series foundation model |
|---|---|---|
| **Weights learned from** | 17 years of your own history, once | millions of other series; then frozen |
| **Looks at when forecasting** | recent values (at most a week back) + what is known ahead | the context (last 6 weeks) + what is known ahead, learning from it in context |
| **How much of your history it can use** | all of it: more history is just more training rows | only what fits in its context window |

In code the difference is one line, the `.fit` (simplified):

```python
# Route 1: classical model, fitted on your history
model = lightgbm.LGBMRegressor().fit(x_train, y_train)
y_test_hat = model.predict(x_test)

# Route 2: time series foundation model, pretrained and frozen
model = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
y_predict_hat = model.predict_quantiles(
    [{"target": y_context, "past_covariates": x_context, "future_covariates": x_predict}],
    prediction_length=48)
```

Why not simply give the TSFM all 17 years as context? Because TSFMs are usually transformers, and a transformer's
cost grows with the *square* of its context length: twice the history costs four times the compute and memory.
17 years of hourly data is 150,000 values per variable, far beyond what these models can take in. LightGBM has no
such limit; it handles long histories naturally.

## 2. How good are they?

TSFM results are usually shown as a forecast plotted next to the real values, which is impossible to compare
between models, or as a normalised score averaged over many datasets, which means little in the real world.
Here every number is in **degrees Celsius**.

The point of TSFMs is also not necessarily to be more accurate than a well-built model. Their point is that they
are **easy to use**: no feature engineering, no training pipeline, one model for any series. That has real value:
if more people realise they can get a decent forecast out of their own sensor data in an afternoon, that is a
good thing, even if a simple, carefully built model would be more accurate and much cheaper to run.

**The setup.** KNMI hourly observations at 32 Dutch weather stations, 2005–2025. LightGBM trains on 2005–2021,
2022–2023 is for tuning LightGBM, and **every number in this post is on 2024–2025**. Forecasts start at 00 and
12 UTC and run 48 hours ahead; every model forecasts the same ~5,900 moments (one every 8th day per station). Every
model gets the same variables: the station's own temperature, calendar and sun (known in advance), the station's
own weather (dew point, pressure, wind, cloud cover, radiation, humidity) and the temperature and pressure at its
6 nearest stations. (This is a test bed, not a weather service: real forecasts come from physical weather
models, which do far better.)

We compare five TSFMs, **Chronos-2** (Amazon), **TimesFM-3** (Google), **Timestral-209M** and **Timestral-5M**
(Mistral) and **t0** (The Forecasting Company), with **LightGBM** and three rules of thumb: *persistence* ("it
stays as warm as it is now"), *yesterday* ("the same as 24 hours ago") and *climatology* ("the typical
temperature for this station, date and hour").

**How far off are the forecasts (°C)?** The average miss in the first hours and one to two days ahead, and one
to two days ahead also the miss that 1 in 20 forecasts exceeds and the single worst miss. Lower is better; the best model per column is in bold (rules of thumb not counted).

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
  LightGBM is a little better everywhere (one to two days ahead 0.2–0.3 °C, or 8–13%).[^sig]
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
is still hundreds of kilometres away.

## 3. Can I build one myself?

**The rules.** One laptop GPU with 4 GB, a reasonable training time (in the end about a day and a half), and **no
real data at all**: every series the model sees in training is generated on the fly by a program. KNMI data is
only used to evaluate: the small pilot models below were checked on 2022–2023, the test years 2024–2025 were
only used for the final numbers, and we simply use the final checkpoint of the run.

**The model.** A small transformer of 5 million parameters, the size of Timestral-5M, trained on about
90 billion values (2.9 billion patches) with a quantile (pinball) loss:

- the series is cut into patches of 32 hours, which play the role of words in a language model;
- 8 layers of width 192; attention runs along time, and 2 of the layers also attend *across* series, so the temperature can
  read its covariates and neighbours;
- each series has a role: target, covariate known in advance, or covariate known only up to now;
- the output is 21 quantiles for the next 128 hours, so one pass gives a full forecast with uncertainty.

**The data.** With no real data, the synthetic generator *is* the training set:

- generic series: trends, seasonal cycles, noise processes, random smooth curves, sudden events;
- a weather-shaped family: a daily cycle whose strength follows the seasons, plus weather-like noise;
- groups of series with known relationships: shared drivers, lagged copies (like weather moving from one station
  to the next), covariates that drive a target.

[![Synthetic training series and one real temperature series]({{ '/assets/tsfm/synthetic.png' | relative_url }}){: .wide}]({{ '/assets/tsfm/synthetic.png' | relative_url }})

**What I learned building it.**

1. **You need surprisingly little to get close.** Before the main run I trained small pilot models to test every
   part. The very first one, 1M parameters trained for **one hour** on synthetic data, was already within 5% of
   Timestral-5M one to two days ahead on temperature alone (on the 2022–2023 validation years). The main model, 5× bigger and trained on about 20×
   more data, closed that to about 1% on the 2024–2025 test years.
2. **The data mix is the real knob.** Removing the weather-shaped family made a pilot 4% worse in the first hours
   and no different one to two days ahead. A small dose of domain knowledge in the synthetic data buys a little,
   exactly where you would expect it.

**The result.** Here is the laptop model next to Timestral-5M, the best big TSFM and LightGBM, at each lead time,
as information is added: temperature only (T1), + calendar and sun (T2), + the station's own weather (T3),
+ neighbouring stations (T4, the setting of section 2).

[![Our model vs Timestral-5M, the best big TSFM and LightGBM, as information is added]({{ '/assets/tsfm/ours_by_task.png' | relative_url }}){: .wide}]({{ '/assets/tsfm/ours_by_task.png' | relative_url }})

On temperature alone, one to two days ahead, the laptop model is in the pack with every other model, LightGBM
included. Two gaps remain:

- **The first hours**, where it is clearly weaker than the rest (0.95 °C against 0.79 for Timestral-209M).
- **It barely uses the extra information.** LightGBM, and in the first hours also the big TSFMs, gain from the
  station's weather and its neighbours; ours hardly does. With everything available it is a few tenths of a
  degree behind the best TSFM.

So a gap to the state of the art remains. Note that we did nothing beyond plain pretraining on synthetic data:
no real data and no fancy post-training. The big models get both: real data in pretraining and
post-training on top.

## 4. Same data for everyone: the context window

The comparison in section 2 is what you get in practice, but it is not entirely fair: LightGBM learned from
17 years of this exact problem, the TSFMs saw six weeks. That is not a choice we made against them: TSFMs are
compute-bound by their context window, LightGBM is not, and six weeks is what was feasible on a laptop for all
five TSFMs (only the fastest, Chronos-2, we also ran on longer windows). So here
we remove the difference: every model gets **exactly the same data**, the last *N* hours with all covariates,
and must forecast the next 48 hours.

[![What each model sees, and the same window for everyone]({{ '/assets/tsfm/context.gif' | relative_url }}){: .wide}]({{ '/assets/tsfm/context.gif' | relative_url }})

Three contenders:

- **Chronos-2**, as accurate as Timestral-209M one to two days ahead but three times faster, so we can run it at
  five context lengths;
- **our model**, trained on windows of at most 2048 hours;
- **LightGBM on the window only.** Because the window is all the data it may use, and every forecast has a
  different window, a new LightGBM is fitted on the examples inside each window. That is the fair counterpart of a
  TSFM reading a new context at every forecast. (In practice you would never do this; you would train once on
  all your history, as in section 2.)

[![Accuracy against context length, same window for every model]({{ '/assets/tsfm/context.png' | relative_url }}){: .wide}]({{ '/assets/tsfm/context.png' | relative_url }})

**With the same, limited data, the TSFMs are better.** With one week of history, Chronos-2 is off by 0.9 °C in
the first hours and 2.7 °C one to two days ahead; LightGBM fitted on that same week by 1.2 °C and 3.1 °C, in the
first hours even worse than "it stays like this". With six weeks the gap shrinks (0.8 vs 1.1 °C, 2.5 vs 2.7 °C),
but the TSFM is still ahead, and even our laptop model beats LightGBM on the same week (2.8 vs 3.1 °C one to two
days ahead). This is what pretraining
buys: the TSFM already knows what a daily cycle and a cold front look like, and does not have to learn it from a
few hundred examples.

**The more data, the smaller the difference.** With three months LightGBM is 2.7 °C off one to two days ahead
against 2.5 for Chronos-2; with a full year the two are level (2.5 °C), although in the first hours the TSFM is
still clearly better (0.8 vs 1.0 °C).

**But the TSFMs cannot use long histories.** More context helps Chronos-2 up to about three months, then it
flattens, still short of LightGBM trained on 17 years (dashed line, 2.3 °C). Our model breaks completely beyond the
longest window it was trained on: with a year of context its error jumps from 2.7 to 3.6 °C. Training and running
transformers on long contexts is expensive, because of that quadratic cost, so TSFMs are built for weeks to
months, not years. LightGBM simply turns more history into more training rows.

**What it costs:**

| | Training | Forecasting (all ~5,900 forecasts) |
|---|---|---|
| LightGBM, 17 years | ~40 minutes on a laptop CPU | seconds on CPU |
| Big TSFMs | none (someone else paid) | ~1–4 hours on a 4 GB laptop GPU |
| Our 5M TSFM | ~1.5 days on a laptop GPU | a few minutes on the laptop GPU |
| LightGBM on the window only | a new small model per forecast | hours to days per context length on CPU |

## 5. Conclusion

- **The models can do something, and they are all about equally good.** Big TSFMs, a tuned LightGBM and a model
  trained on a laptop all land within a few tenths of a degree of each other, and all clearly beat the rules of
  thumb.
- **You still need a data scientist.** Whatever model you use, someone has to set up the problem, choose the
  inputs, check the forecasts and tell you what you can and cannot conclude from them. The model is the easy
  part.
- **With little data, a TSFM is better; with lots of data, LightGBM is.** Given the same few weeks, the TSFMs
  win. But their context window limits how much history they can use, and that is where LightGBM, trained on
  17 years, pulls ahead.
- **Training your own TSFM is not that hard.** On temperature alone, one to two days ahead, one hour on a laptop
  gets you within 5% of Mistral's small model and a day and a half within about 1%, on synthetic data only. With all
  inputs available it is a few tenths of a degree further behind, so it does not match the state of the art, but you can wonder whether that matters, given that the state of the art
  in practice is often a well-tuned LightGBM.

[^sig]: Paired tests over the forecast days (block bootstrap and Diebold–Mariano, on the probabilistic score):
    from 7 hours ahead LightGBM is significantly better than every TSFM (by 7–14%, p < 0.01); in the first hours
    Timestral-209M and TimesFM-3 are statistically tied with it.

**Limitations.** One dataset, one variable (temperature), one country. Temperature is smooth and strongly
seasonal; series like retail demand (many short, intermittent series, promotions) may behave differently. "Zero-shot" means the big models never
saw *our* data during this project; their pretraining data may well include weather series.

**Code.** Everything is open source: the synthetic data generator, the training and evaluation code and the
configs. The trained checkpoint is linked at the top.
