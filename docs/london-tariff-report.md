# Low Carbon London: bills and demand response

*Independent study in applied causal inference · Developed in collaboration with OpenAI Codex*

## Contents

- [Executive summary](#executive-summary)
- [The trial](#the-trial)
- [Research questions](#research-questions)
- [Data and household features](#data-and-household-features)
- [Electricity costs](#electricity-costs)
- [Average treatment effects](#average-treatment-effects)
- [Can we identify more responsive households? (uplift modelling)](#can-we-identify-more-responsive-households-uplift-modelling-1)
- [Conclusion](#conclusion)
- [Appendix](#appendix)

## Executive summary

How much did the 2013 Low Carbon London dynamic tariff reduce demand in high-price hours? We use **causal inference** to estimate the average load reduction during high-price hours relative to the flat tariff and the additional response relative to matched hours without signals. We use **uplift modelling** to assess whether pre-trial data can identify stronger responders.

The trial tested a dynamic electricity tariff. Households that met the trial requirements could choose to switch. We compare them with households that stayed on a flat tariff. The trial used two types of price signal. System Balancing (SB) used high or low prices to reduce or increase demand. Constraint Management (CM) placed a high-price window between two low-price windows to relieve local peaks. We use July–December 2012 meter readings to describe households, 2013 readings and tariff schedules to measure responses, and survey answers where available. [Data and household features](#data-and-household-features)

**Electricity bills.** Applying the dynamic rates to observed consumption, **88.8%** of flat-tariff households would have paid less, with an average annual saving of **£12.47** across the group. [Electricity costs](#electricity-costs)

### Effects of the dynamic tariff

We compare the same scheduled hours under both tariffs for 3,305 households, including 705 on the dynamic tariff. We adjust for pre-trial use with 206 handcrafted features. AIPW and TMLE give similar estimates. The table shows AIPW estimates and 95% household bootstrap intervals. Energy effects are per household per event. For CM, 21 signal days form 13 equally weighted episodes of one to three consecutive days.

*Average treatment effects in the scheduled event windows*

| *Signal and outcome* | *AIPW estimate* | *95% CI* |
| --- | ---: | ---: |
| SB high-price use | −0.25 kWh | [−0.30, −0.19] |
| SB low-price use | +0.15 kWh | [+0.09, +0.22] |
| CM high-price use | −0.59 kWh | [−0.75, −0.43] |
| CM high-price share | −2.51 pp | [−2.93, −2.09] |

**Households responded to price signals as intended.** They used less electricity in high-price windows and more during low-price SB events. The confidence intervals in the table exclude zero. During high-price hours in 55 analysed events (42 SB events and 13 CM episodes), households on the dynamic tariff drew **32.7 kW less** on average than estimated under the flat tariff, a **9.9% reduction** for that group (95% CI 7.7% to 12.0%). [Aggregate demand](#aggregate-demand-in-high-price-windows)

**Demand on days without signals.** A difference-in-differences check estimated **0.40 kWh less per household per quiet day**. The results are consistent with a lasting change in everyday demand, and the estimated change depends on the sample and adjustment. During CM, extra use in the two low-price windows outweighed the reduction in the high-price window relative to comparable quiet hours. This is consistent with some demand shifting into those windows from outside the event. [Response relative to days without signals](#response-relative-to-days-without-signals)

**Comparison with London A3.** A3’s ATT-style estimate measures the short-term response among households on the dynamic tariff, using a baseline fitted on days without signals. Our main ATE compares demand under the two tariffs during the same event hours. Our participant-only estimates show slightly larger high-price reductions than A3’s results section. After accounting for matched quiet hours, our ATT is close to the values in A3’s results section for both SB signals. [Comparison with A3](#low-carbon-london-trial-report)

### Questionnaire and feature representation

**Questionnaire.** Survey completion was part of trial eligibility. The response flag predicted tariff group membership (ROC-AUC about 0.7). Among 1,314 households with all nine core answers, adding those answers to the handcrafted profile changed the CM high-price estimate from **−0.71 to −0.72 kWh**. Estimates changed little for the other outcomes as well. [Survey comparison](#what-the-survey-answers-add)

**Pre-trial consumption profiles.** We compared handcrafted features describing the level, timing and stability of electricity use with two profiles learned by one-dimensional convolutional networks. One network was trained to forecast the next week’s use. The other used contrastive learning to capture recurring patterns across weeks from the same household. All three profiles gave limited insight into household flexibility and what drove it. The handcrafted features helped distinguish stronger from weaker responses to high prices in our initial analysis. We used them to adjust the main ATE estimates and rank households in the uplift analysis. [Household feature representation](#household-feature-representation)

### Can we identify more responsive households? (uplift modelling)

We tested whether a model using pre-trial meter readings could distinguish households by how strongly they would respond if they switched to the dynamic tariff. We ranked households separately for high-price SB, low-price SB and high-price CM. We compared X-learner, R-learner and causal forest, with DR-learner as an additional benchmark for low-price SB. We scored held-out rankings with AIPW in five household folds across 2013. We also trained the X-learner on January–October and tested it on November–December.

For high-price CM, the estimated tariff-induced reduction was **0.83 kWh larger** per selected household per episode in the X-learner’s top quarter than under random selection in full-year cross-validation (95% CI 0.27 to 1.45). On the temporal holdout, the handcrafted model’s intervals included zero for all three signals. Both neural profiles showed gains over random selection for high-price CM, and Contrastive-16 did so for high-price SB. Their paired advantages over the handcrafted profile remained uncertain. [Household targeting](#can-we-identify-more-responsive-households-uplift-modelling-1)

## The trial

### Trial design

The 2013 Low Carbon London trial tested whether households could shift demand to help balance the power system and relieve local peaks. Eligible households could opt into a dynamic electricity tariff. The comparison group stayed on a flat tariff. Households were offered £100 for joining the dynamic tariff and a further £50 for staying until the end. The trial guaranteed to reimburse them at the end if the dynamic tariff cost more than their previous tariff. [Low Carbon London report A3, trial recruitment](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=24)

### Tariff and price signals

Households on the dynamic tariff were told the day before a price change. The three fixed rates were **3.99 p/kWh** (low), **11.76 p/kWh** (base), and **67.20 p/kWh** (high). The flat tariff charged **14.228 p/kWh**, above the dynamic tariff’s base rate. The trial used two types of price signal, with different start times and window lengths.

- **System Balancing (SB).** Each event used a single price window. High prices encouraged households to use less electricity, and low prices encouraged them to use more. Windows lasted 3, 6, or 12 hours, with some low-price windows lasting 24 hours.
- **Constraint Management (CM).** A high-price window targeted a period of expected local demand. Two low-price windows, one before and one after it, gave households cheaper times to use electricity. Events included weekday morning and evening peaks and weekend daytime peaks. [UK Data Service trial guide](https://doc.ukdataservice.ac.uk/doc/7857/mrdoc/pdf/7857_userguide.pdf#page=2)

### Event calendar and examples

![Calendar of high-price SB, low-price SB, and CM events in 2013](./report-assets/tariff-signals-2013.png)

[Full-size figure](../output/eda/tariff-signals-2013.png)

![Daily examples of high-price SB, low-price SB, and CM events](./report-assets/tariff-signal-examples.png)

[Full-size figure](../output/eda/tariff-signal-examples.png)

## Research questions

The main question is how the dynamic tariff affected demand in the hours targeted by price signals. We look at three aspects of the tariff.

1. **Electricity costs.** How did charges compare when we applied both tariffs to the same household consumption profile?
2. **Demand response.** How did electricity use under the dynamic tariff compare with the flat tariff during SB and CM signals? For CM, what happened to demand in the two low-price windows?
3. **Household targeting.** Can pre-trial data help identify which households would respond more strongly to each signal if they switched to the dynamic tariff?

## Data and household features

### Data sources

- **Smart meters.** Half-hourly electricity use from the UK Data Service. We use July–December 2012 to describe household demand before the trial and 2013 to measure bills and responses. We interpolate gaps of one or two readings. Longer gaps remain missing.
- **Tariff calendar.** The 2013 schedule gives the price and event type for each half-hour. We apply the same analysis windows to both tariff groups, so we compare consumption at the same times.
- **Household and appliance survey.** The survey covered household composition, housing, appliances, and heating. To join the dynamic tariff, households had to opt in and meet eligibility rules, including a compatible smart meter, a working in-home display, and a completed survey. The flat-tariff group could therefore include both households that were ineligible and households that chose to stay on their tariff. Families who expected to stay on the flat tariff may have had less reason to complete the survey.

  The response flag predicted tariff group membership with a ROC-AUC of about 0.7. This association can partly reflect how the trial recruited households. We assess what the answers add among households with all nine core answers. [UK Data Service trial guide](https://doc.ukdataservice.ac.uk/doc/7857/mrdoc/pdf/7857_userguide.pdf#page=3) · [Low Carbon London report A3, eligibility rules](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=25)
- **Grid demand.** We use the England and Wales demand series to identify regular peak hours.

### Household feature representation

We tested three ways to describe households using pre-trial meter readings. We compared them on household retrieval, next-week forecasting and uplift ranking. The uplift ranking determines which profile we carry forward.

#### Pre-trial consumption profiles

- **Handcrafted profile.** We calculated **206 features** from the 2012 meter readings. They describe the amount and timing of consumption and how stable these patterns are. For example, we measure how the share of use in different parts of the day varies over time, including differences between weekdays and weekends.
- **Forecast-trained household embedding.** A one-dimensional convolutional neural network (CNN) compresses 13 weeks of hourly readings from July–September 2012 into **8, 16, or 32 features**. A second branch takes the two most recent weeks. The model uses both inputs to forecast the next week. For uplift modelling, we use the fixed household embedding by itself. [Network and training details](#a7-household-embedding-training)
- **Contrastive learning.** We trained an encoder to bring weekly profiles from the same household closer together. We used pairs of distinct weeks from July–October 2012 and pooled July–August embeddings into household vectors with **8 or 16 features** for uplift modelling.

#### Retrieval and forecast checks

We ran two checks on pre-trial meter readings. For **KNN retrieval**, we used each of 3,305 December 2012 profiles to search the July–September profiles in the same held-out household fold. Top 1 and top 5 indicate how often the correct household appeared first or among the first five results. For the handcrafted profile, we use standardised Euclidean distance on 102 hourly summaries that can be recomputed over both windows. We use cosine distance for the embeddings.

For the **next-week forecast**, we added each fixed household profile to a ridge model using the two preceding weeks. The 206 handcrafted features use 2 July to 30 September 2012, the CNN's household input window. We learned day types from training households within each fold. We fitted the ridge on autumn 2012 targets and tested it on 9,364 December household-weeks from held-out households.

*Household retrieval and next-week load forecasting on pre-trial data*

| *Representation* | *KNN top 1* | *KNN top 5* | *Forecast RMSE (kWh per hour)* | *RMSE change vs recent-only* |
| --- | ---: | ---: | ---: | ---: |
| Two-week mean | — | — | 0.4665 | — |
| Recent weeks only (ridge) | — | — | 0.4281 | — |
| Handcrafted | 35.1% | 54.0% | 0.4291 | +0.22% |
| CNN-8 | 3.0% | 8.7% | 0.4273 | −0.19% |
| CNN-16 | 5.8% | 13.6% | 0.4273 | −0.18% |
| CNN-32 | 8.1% | 17.5% | 0.4272 | −0.22% |
| Contrastive-8 | 24.9% | 48.4% | 0.4281 | 0.00% |
| Contrastive-16 | 37.0% | 58.5% | 0.4280 | −0.02% |

Contrastive-16 leads on household retrieval, with **58.5%** in the top five. In the December forecast, the handcrafted profile increased hourly RMSE by **0.22%** compared with the recent-weeks-only ridge. In the end-to-end CNN, adding the household embedding lowered hourly RMSE from 0.429 to about 0.428 kWh across all widths. [Original CNN forecast](../output/eda/recent-week-forecast-widths.json) · [Retrieval and forecast results](../output/eda/profile-retrieval-forecast.json)

#### Feature selection for uplift modelling

We compare six feature representations using only January–April 2013. This covers 17 high-price SB events, 13 low-price SB events and 8 CM events. In each of five household folds, we fit the same X-learner on the training households. We rank held-out households and use common AIPW scores based on the handcrafted profile to evaluate each ranking. Both steps use observed event-window outcomes. All features come from pre-trial meter readings.

The table reports the estimated gap between the top and bottom quarters. A positive gap means the top quarter reduced use more at high prices or increased use more at low prices.

*Uplift ranking by feature representation, January–April 2013*

| *Outcome* | *Handcrafted* | *CNN-8* | *CNN-16* | *CNN-32* | *Contrastive-8* | *Contrastive-16* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SB high-price use (kWh) | **+0.517** | −0.055 | −0.093 | −0.265 | +0.110 | +0.184 |
| SB low-price use (kWh) | +0.132 | +0.030 | +0.117 | −0.116 | +0.404 | +0.173 |
| CM high-price use (kWh) | **+1.881** | +0.039 | −0.096 | −0.268 | +0.356 | +0.422 |
| CM high-price share (pp) | +0.240 | +1.716 | +1.866 | +2.237 | +0.896 | +0.585 |

We select the **handcrafted profile** using the average gap for high-price SB and CM, giving the two signal types equal weight. It has the largest point estimate for both high-price outcomes. For high-price CM, the paired 95% household bootstrap intervals favour the handcrafted profile over both contrastive widths. For SB, the intervals for both widths include zero at both prices. [Validation results](../output/eda/feature-validation-uplift.json)

We carry the handcrafted profile into the main X-learner. This January–April comparison uses events inside the January–October training block. November–December is held out from fitting the rankings. Earlier exploratory runs examined late outcomes, so the temporal test is retrospective. [Uplift validation design](#validation-design)

## Electricity costs

### Repricing the same consumption

We applied both tariffs to the same 2013 meter readings for each household with a complete year of data. This measures the difference in energy charges at the household's observed level and timing of use. The estimates cover energy charges before any reimbursement or participation payments. We use a paired household bootstrap for the 95% confidence intervals.

- **Flat-tariff group (3,109 households).** On their observed profile, **88.8%** would have paid less on the dynamic tariff. The average saving was **£12.47** for the year (95% CI £11.93 to £13.01), or **2.4%** of the flat-rate charge.
- **Dynamic-tariff group (823 households).** On their observed profile, **94.2%** would have paid more at the flat rate. The dynamic tariff saved **£20.10** on average for the year (95% CI £18.74 to £21.52), or **4.4%** of the flat-rate charge.

In each chart, values below zero mean the other tariff would cost more. Most households on the flat tariff would have saved with their existing consumption.

![Annual bill comparison for control households on the left and dynamic-tariff households on the right](./report-assets/report-bill-comparison.png)

[Full-size figure](../output/eda/report-bill-comparison.png) · [Comparison group](../output/eda/comparison-group-repricing.png) · [Dynamic group](../output/eda/dynamic-group-repricing.png)

### Difference-in-differences check

Repricing shows how charges differ when electricity use stays the same. To check how much households saved when consumption could also change, we compared the change in daily charges in both groups from July–December 2012 to the same months in 2013. The estimated saving for households on the dynamic tariff was **15.0p per household per day** (95% CI 12.3p to 17.8p).

- **11.3p per day** came from applying the dynamic rates to the electricity these households actually used in 2013.
- **3.7p per day** came from lower estimated total use, valued at the flat rate (95% CI 1.1p to 6.4p). This estimate assumes that total use in both groups would have changed by the same amount without the dynamic tariff.

The next section examines whether households also shifted electricity use between hours in response to individual price signals.

## Average treatment effects

Average daily grid demand shows when the usual peaks occur. In the household data, the share used during the regular evening peak changed by only −0.07 percentage points relative to the comparison group (95% CI −0.26 to +0.13). Only 58 of the 252 high-price half-hours in July–December 2013 fell in that regular peak window. The tariff was designed around specific balancing and network needs, so we examine how households responded in the actual event windows.

![Daily grid demand and regular peak windows on the left, and household electricity use by demand period on the right](./report-assets/report-regular-peaks.png)

[Full-size figure](../output/eda/report-regular-peaks.png) · [Editable figure in Figma](https://www.figma.com/design/KaIg3t1ECmiZeV6ceyF6pR?node-id=1-2)

We estimate average treatment effects for two related questions.

- **Demand during events.** How much did the dynamic tariff change electricity use in the scheduled event windows? For the grid, the priority is how much load the tariff reduced during high-price windows.
- **Household response to signals.** How did the effect during events differ from the effect in the same hours on comparable days without a signal? The quiet windows provide a reference for demand on days without signals.

### Demand during events without reference adjustment

#### Potential outcomes in event windows

Let $Y_{ij}(d)$ be household $i$'s electricity use or high-price share in the scheduled window of event $j$ under tariff $d$. Here $d=1$ is the dynamic tariff and $d=0$ is the flat tariff. Both scenarios use the same event hours. The flat-tariff household pays its usual rate in those hours.

We average events of each signal type and define the tariff effect over the analysis sample.

$$
\bar Y_i(d)=\frac{1}{|\mathcal{J}|}\sum_{j\in\mathcal{J}}Y_{ij}(d),
\qquad
\operatorname{ATE}=\mathbb E_i\!\left[\bar Y_i(1)-\bar Y_i(0)\right].
$$

This is the effect of being on the tariff during the scheduled hours. It can include changes in everyday routines as well as a response to the advance notice. For each household we observe $\bar Y_i(D_i)$ under its actual tariff $D_i$. The outcome under the other tariff is counterfactual. Our $d=1$ outcome model learns from households on the dynamic tariff and uses pre-trial features to predict what comparable flat-tariff households would have used under that tariff. The $d=0$ model gives the reverse comparison. AIPW and TMLE combine those predictions with observed outcomes and estimated tariff probabilities. Households opted into the dynamic tariff, so we use these methods to adjust for measured differences between the groups. The analysis assumes overlap and comparable mean potential outcomes given the pre-trial features. Under these assumptions, both methods can give consistent estimates if either the outcome models or the tariff-choice model is correctly specified.

- **SB high price (42 events).** Electricity used during the high-price window, in kWh.
- **SB low price (46 events).** Electricity used during the low-price window, in kWh.
- **CM high-price use (13 episodes).** Total electricity used during the high-price windows in an episode, in kWh.
- **CM high-price share (same 13 episodes).** The high-price windows' share of use across all high- and low-price windows in an episode. We report effects in percentage points.

We combine consecutive CM signal days into a single episode lasting one, two or three days. We sum energy within the relevant windows of each episode and give each episode equal weight in the ATE. [Event construction](../scripts/evaluate_ukds_event_tlearner.py)

#### Analysis setup

- **Calendar and households.** We keep the previously selected events and the common sample of 3,305 households, including 705 on the dynamic tariff. This lets us change the outcome while keeping the calendar and sample fixed.
- **Features.** The main adjustment uses the 206 handcrafted features from pre-trial meter readings. A separate AIPW check compares CNN-16 and Contrastive-16 on the same sample. We assess survey answers separately among households with all nine core answers. [Household feature representation](#household-feature-representation)
- **Estimation.** XGBoost fits outcome and tariff models with five-fold cross-fitting by household. The 95% intervals use 4,000 paired household bootstrap draws within tariff groups, with the calendar and fitted models held fixed.

#### Results in the scheduled event windows

*SB high-price use (kWh)*

| *Method* | *Adjustment* | *Estimate* | *AIPW 95% CI* |
| --- | --- | ---: | ---: |
| Unadjusted | None | −0.319 | — |
| **AIPW** | **Handcrafted** | **−0.246** | **[−0.301, −0.188]** |
| TMLE | Handcrafted | −0.246 | — |

*SB low-price use (kWh)*

| *Method* | *Adjustment* | *Estimate* | *AIPW 95% CI* |
| --- | --- | ---: | ---: |
| Unadjusted | None | +0.047 | — |
| **AIPW** | **Handcrafted** | **+0.154** | **[+0.091, +0.218]** |
| TMLE | Handcrafted | +0.152 | — |

*CM high-price use (kWh)*

| *Method* | *Adjustment* | *Estimate* | *AIPW 95% CI* |
| --- | --- | ---: | ---: |
| Unadjusted | None | −0.745 | — |
| **AIPW** | **Handcrafted** | **−0.589** | **[−0.748, −0.429]** |
| TMLE | Handcrafted | −0.591 | — |

*CM high-price share (pp)*

| *Method* | *Adjustment* | *Estimate* | *AIPW 95% CI* |
| --- | --- | ---: | ---: |
| Unadjusted | None | −2.362 | — |
| **AIPW** | **Handcrafted** | **−2.509** | **[−2.935, −2.094]** |
| TMLE | Handcrafted | −2.506 | — |

#### Sensitivity to household feature representation

We use AIPW with the same events, 3,305 households, household folds and XGBoost settings. The compact profiles each use 16 pre-trial features. Intervals use the same bootstrap draws.

*Event-window AIPW estimates by household representation (95% CI)*

| *Outcome* | *Handcrafted* | *CNN-16* | *Contrastive-16* |
| --- | ---: | ---: | ---: |
| SB high-price use (kWh) | −0.246 [−0.301, −0.188] | −0.222 [−0.304, −0.142] | −0.337 [−0.457, −0.213] |
| SB low-price use (kWh) | +0.154 [+0.091, +0.218] | +0.184 [+0.087, +0.277] | +0.027 [−0.117, +0.178] |
| CM high-price use (kWh) | −0.589 [−0.748, −0.429] | −0.530 [−0.775, −0.284] | −0.794 [−1.128, −0.453] |
| CM high-price share (pp) | −2.509 [−2.935, −2.094] | −2.339 [−2.843, −1.861] | −2.497 [−2.946, −2.055] |

All three profiles give the same direction of effect for the four outcomes. All eight paired 95% intervals for differences from the handcrafted estimate include zero. The Contrastive-16 interval for low-price SB includes zero. Unmeasured differences in eligibility and tariff choice can still affect all three estimates. [Paired AIPW sensitivity results](../output/eda/ate-feature-sensitivity.json)

#### What the survey answers add

We fit the same models on the 1,314 households with all nine core answers and the required meter history. Adjusted columns give AIPW estimates.

*Effect of adding survey answers on the complete-survey sample*

| *Outcome* | *Unadjusted* | *Survey only* | *Handcrafted* | *Handcrafted + survey* |
| --- | ---: | ---: | ---: | ---: |
| SB high-price use (kWh) | −0.257 | −0.268 | −0.252 | −0.252 |
| SB low-price use (kWh) | +0.159 | +0.097 | +0.160 | +0.162 |
| CM high-price use (kWh) | −0.711 | −0.771 | −0.714 | −0.719 |
| CM high-price share (pp) | −2.895 | −2.917 | −2.828 | −2.838 |

Adding survey answers preserves the estimated direction of all four effects. The paired intervals for the survey adjustment all include zero. This comparison applies to households with complete answers. [Survey intervals](../output/eda/event-only-ate.json)

#### SB response by start time

We compare signals of the same price direction and duration at different London start times. Each estimate uses observed electricity use in the window and AIPW scores from the handcrafted profile. The intervals reflect uncertainty across households on these dates. Each point covers only two or three events, and start time can coincide with season and day of week.

![AIPW estimates of observed electricity use by London start time](./report-assets/sb-event-only-start-time.png)

[Full estimates by duration](#a3-sb-response-by-window-length)

#### Robustness checks

We test whether the same differences appear on dates without signals and whether a single CM event or household drives the result.

**Placebo dates.** We moved 92 event templates to the same weekday and hours on days without signals. Across 3,881 households, the raw contrasts on actual dates were outside the central 95% of the 1,000 quiet-day calendars for all four outcomes. Raw differences between tariff groups also appeared on quiet days. After adjustment with the handcrafted profile, the placebo estimate for low-price SB was **−0.09 kWh** per household per event (95% CI [−0.15, −0.02]). The other three adjusted placebo intervals include zero. Quiet-day gaps could reflect differences between households or changes in routines under the dynamic tariff. [Placebo estimates](../output/eda/event-only-date-placebo.json)

![Observed tariff gaps on signal and quiet days across 1,000 placebo calendars](./report-assets/event-only-date-placebo.png)

**Omitting CM events or households.** The raw differences in both outcomes remained negative after omitting any one event or household. The figure shows the results for individual events.

![Leave-one-event-out sensitivity for observed high-price use and share](./report-assets/cm-event-only-influence.png)

[Full event sensitivity results](../output/eda/event-only-cm-influence.json)

#### Aggregate demand in high-price windows

For this calculation we target the **817 households on the dynamic tariff** in the wider meter sample. We estimate the ATT in the high-price windows using the handcrafted profile. We divide the estimated reduction in total electricity use by what those households would have used in the same hours on the flat tariff.

*Aggregate high-price-window ATT for 817 dynamic-tariff households*

| *Signal type* | *Events* | *Estimated reduction (95% CI)* | *Average demand reduction* |
| --- | ---: | ---: | ---: |
| SB high | 42 | 10.2% (8.3% to 11.9%) | 33.8 kW |
| CM high | 13 | 9.7% (7.5% to 11.8%) | 49.4 kW |
| Both signal types | 55 | 10.0% (8.1% to 11.7%) | 39.2 kW |

Across both signal types, the group used about **13.4 MWh less** in the high-price windows. These figures describe the combined demand of the dynamic-tariff households in the analysis. The wider network impact depends on the share of local load covered by the tariff and when households respond. [Aggregate ATT](../output/eda/event-only-ate.json)

Restricting the aggregate calculation to the **705 dynamic-tariff households in the main analysis sample** gives a **9.9%** reduction (95% CI 7.7% to 12.0%), or **32.7 kW** less load on average across high-price hours in the same 55 events. The Executive Summary uses this estimate. [Aggregate ATT by sample](../output/eda/event-only-ate.json)

### Response relative to days without signals

We compare the tariff gap during signals with the gap in matched hours without signals.

#### Potential outcomes with reference windows

Let $\bar Q_i(d)$ be household $i$'s average outcome in the event windows under tariff $d$. Let $\bar R_i(d)$ be the corresponding average in matched windows without signals under the same tariff. We match by weekday, London clock hours and window length, and use the same windows for both groups.

$$
\begin{aligned}
\tau_{\mathrm{event}} &= \mathbb E_i[\bar Q_i(1)-\bar Q_i(0)],\\
\tau_{\mathrm{response}} &= \mathbb E_i[(\bar Q_i(1)-\bar R_i(1))-(\bar Q_i(0)-\bar R_i(0))],\\
\tau_{\mathrm{reference}} &= \tau_{\mathrm{event}}-\tau_{\mathrm{response}}
                          = \mathbb E_i[\bar R_i(1)-\bar R_i(0)].
\end{aligned}
$$

#### Paired AIPW estimates

We use AIPW with the handcrafted profile on the same 3,305 households and events as above. The estimates share the same household bootstrap draws for their 95% confidence intervals. Electricity use is in kWh per household per event. Shares are in percentage points.

*Effects with and without a reference window*

| *Outcome* | *Event-window ATE* | *ATE after subtracting the reference* | *Implied reference-window ATE* |
| --- | ---: | ---: | ---: |
| SB high-price use (kWh) | −0.246 [−0.301, −0.188] | −0.150 [−0.176, −0.126] | −0.096 [−0.146, −0.041] |
| SB low-price use (kWh) | +0.154 [+0.091, +0.218] | +0.251 [+0.207, +0.296] | −0.097 [−0.154, −0.039] |
| CM high-price use (kWh) | −0.589 [−0.748, −0.429] | −0.336 [−0.432, −0.238] | −0.253 [−0.377, −0.124] |
| CM high-price share (pp) | −2.509 [−2.935, −2.094] | −2.168 [−2.557, −1.788] | −0.341 [−0.593, −0.095] |

Subtracting quiet-day use makes the high-price reductions smaller and the low-price SB increase larger. The negative reference-window estimates may reflect changes in everyday demand, remaining differences between the tariff groups, or both. Interpreting the reference-adjusted contrast as a signal effect assumes that the matched quiet windows capture how demand would have changed on the event day without the signal. [Paired AIPW results](../output/eda/ate-outcome-comparison.json)

#### How demand moved across the three CM windows

Relative to matched quiet windows, demand rose by **0.52 kWh** before the expensive window and **0.10 kWh** after it. It fell by **0.34 kWh** in the expensive window. Across all three windows, the net response was **+0.29 kWh** per household per event (95% CI [+0.09, +0.48]). These estimates compare each tariff group's change from its own quiet windows and then compare the changes across groups.

![Handcrafted AIPW estimates of the event-to-reference response in the three CM windows and across the full episode](./report-assets/cm-reference-response-handcrafted.png)

[CM window estimates](../output/eda/forecast-cnn16-ate.json) · [Half-hourly demand during the events](#a8-half-hourly-response-to-cm-signals)

#### Difference-in-differences on days without signals

We compare July–December 2013 with the same weekdays and local hours 364 days earlier. We use **59 pairs of full quiet days** from **2,814 households** with readings in both periods. The 2013 days have no signal on the day itself or on either adjacent day. Within those days, we also compare the hours used by the original reference templates. This gives 16 high-price SB, 25 low-price SB and 4 CM templates with a valid match.

Let $g_t(x)$ be the dynamic-minus-flat difference in quiet-window outcomes for households with pre-trial features $x$ in year $t$. Group membership in 2012 is defined by the tariff that households actually used in 2013. We estimate both gaps with the same handcrafted profile and AIPW.

$$
\mathrm{DiD}_{\mathrm{quiet}} = \mathbb E_X[g_{2013}(X)-g_{2012}(X)].
$$

*Estimated changes on days without price signals*

| *Quiet-day outcome* | *Adjusted DiD [95% CI]* |
| --- | ---: |
| Whole quiet day (kWh per household per day) | −0.40 [−0.62, −0.19] |
| SB high-price use (kWh) in matched hours | −0.09 [−0.15, −0.04] |
| SB low-price use (kWh) in matched hours | −0.09 [−0.16, −0.03] |
| CM high-price use (kWh) in matched hours | −0.22 [−0.36, −0.07] |

The main difference-in-differences estimates point to lower demand on quiet days. A separate check aligns the sample and reference dates for both comparisons and targets households on the dynamic tariff. For the matched CM quiet windows, the adjusted 2013 gap was **−0.17 kWh** (95% CI [−0.33, −0.01]). Its estimated change from 2012 was **+0.01 kWh** (95% CI [−0.28, +0.35]). Both are per participating household per matched window. The two specifications use different calendars, target populations and adjustments. A causal reading of either DiD assumes comparable trends in quiet-hour demand without the dynamic tariff. [Main DiD](../output/eda/reference-window-did-handcrafted.json) · [Aligned comparison](../output/eda/aligned-reference-did.json)

### Comparison with previous studies

#### Low Carbon London trial report

We designed our analysis before comparing it with Low Carbon London report A3. The authors estimated the short-term response to a price signal for each participating household. They fitted a regression on days without events before and during the trial. It used the flat-tariff group's demand at the same time, hour of the week and a linear trend. The response was the difference between actual and predicted demand. The authors noted that this baseline could absorb a lasting change in electricity use. [A3 baseline model](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=40) · [A3 discussion of long-term changes](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=52)

**Our ATT after reference subtraction is the closest comparison with A3.** We measure the change from matched quiet hours in each tariff group and compare the two changes. Our event-window ATT answers a separate grid question. How much did demand change in the targeted hours compared with staying on the flat tariff?

Our two ATT estimates cover the same 817 dynamic-tariff households. We divide kWh per event by the mean window length to give kW per household. A3 analysed 922 dynamic-tariff households and called our SB signals *Supply Following*. Its SB comparison excluded the 24-hour low-price schedule. Ours includes two such windows. [A3 sample](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=69) · [A3 SB results](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=57) · [Event-window ATT](../output/eda/event-only-ate.json) · [ATT with matched reference windows](../output/eda/att-sensitivity.json)

*Estimates of mean demand changes during SB and CM signals (kW per household)*

| *Signal* | *A3 results section* | *Our event-window ATT* | *Our ATT after reference subtraction* |
| --- | ---: | ---: | ---: |
| SB high price | −0.03 | −0.041 | −0.030 |
| SB low price | +0.04 | +0.031 | +0.043 |
| CM high price | −0.05 | −0.060 | −0.041 |

Our reference-based estimates for both SB signals are close to A3’s results section. The A3 conclusion instead lists −0.04 and +0.03 kW per household for high- and low-price SB, respectively. It also gives 0.08 kW for the CM reduction, compared with 0.05 kW in the results section. The reported 5–10% for CM refers to maximum demand, while our 9.7% refers to energy across all CM high-price hours. [A3 CM results](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=53) · [A3 SB results](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=57) · [A3 conclusions](https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content#page=70)

**Event-window and quiet-hour estimates.** In the main sample, the estimated CM high-price reduction was 0.59 kWh per household per event. It was 0.34 kWh after subtracting the matched quiet-hour gap, a paired difference of 0.25 kWh (95% CI 0.12 to 0.38). The two estimates answer different questions. The first measures relief in the targeted hours. The second isolates the additional reduction during the signal if the quiet windows capture what would otherwise have happened. [Paired AIPW estimates](../output/eda/ate-outcome-comparison.json)

#### Evidence from the Irish trial

In Ireland’s 2010 trial, households were randomly assigned to a flat tariff or one of several time-of-use packages. O’Neill and Weeks compared 233 households on a time-of-use tariff with an in-home display against 768 on the flat tariff. During the fixed weekday peak (17:00–19:00), the package reduced use by about **0.07–0.09 kWh per household per half-hour**, roughly **10%** of peak use in the control group. [O’Neill and Weeks (2019), sections 3–4](https://arxiv.org/pdf/1810.09179#page=10) · [Tariff schedule](https://arxiv.org/pdf/1810.09179#page=20)

## Can we identify more responsive households? (uplift modelling)

We ask which households would change their electricity use most during a scheduled event if they switched to the dynamic tariff. We rank households by the estimated effect of tariff participation, using the same event windows for both tariff groups. Estimating the effect of an invitation would also require modelling the likelihood of accepting it.

### Validation design

Both evaluations use the same five household folds, stratified by tariff, in a sample of 3,305 households. The main X-learner uses the same fixed profile of 206 features from **July–December 2012** in both evaluations.

*Feature, training and evaluation periods*

| *Evaluation* | *Meter data for features* | *Events used to fit the ranking* | *Events used to evaluate the ranking* |
| --- | --- | --- | --- |
| Full-year cross-validation | July–December 2012 | January–December 2013 on training households | January–December 2013 on held-out households |
| Temporal test | July–December 2012 | January–October 2013 on training households | November–December 2013 on held-out households |

The full-year comparison covers **42 high-price SB, 46 low-price SB and 13 CM** events. In the temporal split, **87 events** go into training (39 high-price SB, 37 low-price SB and 11 CM) and **14 events** go into testing (3, 9 and 2, respectively). On the temporal test, the ranking comes from January–October. The separate AIPW evaluator uses November–December outcomes from other household folds to estimate the gain. [Holdout assumptions and sample](#a6-limits-of-the-uplift-validation)

Let $\bar Y_{is}(d)$ be the mean electricity use of household $i$ in the windows of signal type $s$ under tariff $d$. For each of the three signal types we estimate a conditional average treatment effect.

$$
\tau_s(x) = \mathbb E[\bar Y_{is}(1)-\bar Y_{is}(0)\mid X_i=x].
$$

Larger reductions rank higher for expensive signals. Larger increases rank higher for cheap signals. The X-learner uses XGBoost effect models. A separate cross-fitted AIPW model evaluates every ranking using the same handcrafted inputs, logistic regression for tariff choice and ridge regression for consumption. We pool percentile ranks across household folds.

The **top-quarter gain** is the average effect in the highest-ranked 25% minus the average effect under random selection, in kWh per selected household per event. The **Qini curve** repeats this comparison at different selection fractions and scales the gain by the fraction selected. Zero is the random-selection benchmark. The grey bands show pointwise 95% intervals from 4,000 household bootstrap draws, conditional on the fitted rankings, AIPW scores and event dates. [Full results](../output/eda/report-uplift.json)

### Low-price SB

![Qini curves for the handcrafted X-learner on the full calendar and the late holdout for Low-price SB](./report-assets/report-uplift-sb_low-qini.png)

The X-learner's top-quarter gain was **−0.06 [−0.24, +0.12] kWh** in full-calendar cross-validation and **−0.27 [−0.79, +0.19] kWh** on the temporal holdout. Brackets give 95% intervals.

*Low-price SB ranking models on the full calendar*

| *Model* | *Top-quarter gain (kWh) [95% CI]* | *Qini area* |
| --- | ---: | ---: |
| X-learner | −0.06 [−0.24, +0.12] | −0.030 |
| R-learner | −0.09 [−0.31, +0.14] | −0.014 |
| Causal forest | −0.14 [−0.35, +0.07] | −0.021 |
| DR-learner | +0.05 [−0.14, +0.24] | +0.001 |

The DR-learner is an exploratory benchmark. Its training target includes inverse-probability weights that can amplify consumption noise. We have only the full-calendar comparison for this learner, so its score there gives limited evidence about targeting on later events. [DR-learner diagnostics](#a5-sb-dr-learner-diagnostics)

### High-price SB

![Qini curves for the handcrafted X-learner on the full calendar and the late holdout for High-price SB](./report-assets/report-uplift-sb_high-qini.png)

The X-learner's top-quarter gain was **+0.13 [−0.09, +0.34] kWh** in full-calendar cross-validation and **+0.06 [−0.50, +0.62] kWh** on the temporal holdout. Brackets give 95% intervals.

*High-price SB ranking models on the full calendar*

| *Model* | *Top-quarter gain (kWh) [95% CI]* | *Qini area* |
| --- | ---: | ---: |
| X-learner | +0.13 [−0.09, +0.34] | +0.017 |
| R-learner | +0.10 [−0.05, +0.25] | +0.020 |
| Causal forest | +0.05 [−0.15, +0.25] | +0.011 |

### High-price CM

![Qini curves for the handcrafted X-learner on the full calendar and the late holdout for High-price CM](./report-assets/report-uplift-cm-qini.png)

The X-learner's top-quarter gain was **+0.83 [+0.27, +1.45] kWh** in full-calendar cross-validation and **+0.94 [−0.02, +2.04] kWh** on the temporal holdout. Brackets give 95% intervals.

*High-price CM ranking models on the full calendar*

| *Model* | *Top-quarter gain (kWh) [95% CI]* | *Qini area* |
| --- | ---: | ---: |
| X-learner | +0.83 [+0.27, +1.45] | +0.133 |
| R-learner | +0.41 [−0.24, +1.08] | +0.048 |
| Causal forest | +0.68 [+0.08, +1.34] | +0.103 |

The CM holdout gives equal weight to two episodes, a two-day episode starting 26 November and a one-day episode on 15 December. The interval describes household variation on those dates. [Limits of validation](#a6-limits-of-the-uplift-validation)

### Feature sensitivity under temporal holdout

We compare the same X-learner across three pre-trial profiles. We fit each ranking on January–October and test on November–December 2013. The last column gives the paired difference from the handcrafted ranking. Gains are in kWh per selected household per event.

#### High-price CM

Two events. Positive values indicate extra reduction.

*Top-quarter gain over random selection*

| *Features* | *Gain [95% CI]* | *Change vs handcrafted [95% CI]* |
| --- | ---: | ---: |
| Handcrafted | +0.94 [−0.02, +2.04] | — |
| CNN-16 | +1.25 [+0.20, +2.46] | +0.31 [−0.55, +1.27] |
| Contrastive-16 | +0.99 [+0.06, +2.07] | +0.06 [−1.30, +1.37] |

#### High-price SB

Three late events. Positive values indicate extra reduction.

*Top-quarter gain over random selection*

| *Features* | *Gain [95% CI]* | *Change vs handcrafted [95% CI]* |
| --- | ---: | ---: |
| Handcrafted | +0.06 [−0.50, +0.62] | — |
| CNN-16 | +0.05 [−0.54, +0.65] | −0.01 [−0.81, +0.79] |
| Contrastive-16 | +0.62 [+0.04, +1.25] | +0.56 [−0.21, +1.42] |

#### Low-price SB

Nine events. Positive values indicate extra consumption.

*Top-quarter gain over random selection*

| *Features* | *Gain [95% CI]* | *Change vs handcrafted [95% CI]* |
| --- | ---: | ---: |
| Handcrafted | −0.27 [−0.79, +0.19] | — |
| CNN-16 | −0.07 [−0.65, +0.40] | +0.19 [−0.44, +0.75] |
| Contrastive-16 | +0.35 [−0.04, +0.77] | +0.62 [−0.01, +1.33] |

On the temporal holdout, both neural profiles showed a gain over random selection for the two high-price CM episodes. Contrastive-16 also showed a gain for the three high-price SB events. All paired 95% intervals for differences from the handcrafted ranking included zero. [Full results](../output/eda/report-uplift.json)

### Related work on household response

- **London.** Bañales et al. used LASSO to estimate household responses in expensive and cheap hours relative to base-price hours. Boosting linked stronger responses to more variable consumption. We evaluate household rankings using a flat-tariff comparison. [Bañales et al. (2026)](https://doi.org/10.1016/j.egyai.2026.100686)
- **Ireland.** O’Neill and Weeks used a causal forest for the fixed weekday peak (17:00–19:00). Estimated reductions were **0.150 kWh per half-hour** in the top quarter and **0.046 kWh** in the bottom quarter. We compare the top quarter with random selection for each signal. [O’Neill and Weeks (2019), table 5](https://arxiv.org/pdf/1810.09179#page=26)

## Conclusion

During CM, estimated demand was **0.59 kWh lower per household per episode** in the high-price windows under the dynamic tariff. After subtracting the tariff gap in matched hours without signals, the estimated reduction was **0.34 kWh**. The event-window estimate measures relief in the targeted hours, and the reference-adjusted estimate captures the additional signal response if matched quiet hours capture how demand would otherwise have changed.

## Appendix

### A1. Full confidence intervals

These intervals are for the observed event-window outcome. The first three outcome columns are in kWh per household per event. The CM share column is in percentage points.

*Event-window intervals by model and household sample*

| *Sample and adjustment* | *Method* | *SB high* | *SB low* | *CM high use* | *CM high share* |
| --- | --- | ---: | ---: | ---: | ---: |
| 3,305, handcrafted | AIPW | [−0.30, −0.19] | [+0.09, +0.22] | [−0.75, −0.43] | [−2.93, −2.09] |
| 3,305, handcrafted | TMLE | [−0.30, −0.19] | [+0.09, +0.21] | [−0.74, −0.44] | [−2.90, −2.12] |
| 3,888, handcrafted | AIPW | [−0.29, −0.18] | [+0.11, +0.24] | [−0.69, −0.37] | [−3.01, −2.25] |
| 3,888, handcrafted | TMLE | [−0.29, −0.18] | [+0.11, +0.23] | [−0.68, −0.39] | [−2.98, −2.28] |

### A2. Tariff model and overlap

These diagnostics use the XGBoost tariff models from the current ATE analyses. ROC-AUC uses out-of-fold predictions. Effective sample size (ESS) measures how much information remains after inverse-probability weighting. We clip the estimated probabilities to [0.03, 0.97] when calculating the weights. [Full diagnostics](../output/eda/ate-overlap.json)

*Out-of-fold tariff prediction and ATE weight diagnostics*

| *Sample* | *Adjustment* | *ROC-AUC* | *Dynamic ESS* | *Flat ESS* | *Clipped* |
| --- | --- | ---: | ---: | ---: | ---: |
| Main (3,305) | Handcrafted | 0.520 | 667 | 2,589 | 0 |
| Wider (3,888) | Handcrafted | 0.515 | 770 | 3,059 | 0 |
| Complete survey (1,314) | Handcrafted | 0.507 | 456 | 809 | 0 |
| Complete survey (1,314) | Handcrafted + survey | 0.509 | 455 | 808 | 0 |

The main model gives similar propensity distributions across the two observed tariff groups. These diagnostics describe overlap on measured features. Confounding by unobserved factors remains possible.

### A3. SB response by window length

These exploratory estimates use the same observed outcome as the main analysis. They use AIPW scores from the handcrafted profile, with a logistic tariff model and ridge outcome models. Each event within a duration has equal weight.

*SB effects per event and per hour by window length*

| *Signal* | *Window (hours)* | *Events* | *kWh per household per event (95% CI)* | *kWh per household per hour (95% CI)* |
| --- | ---: | ---: | ---: | ---: |
| High price | 3 | 23 | −0.124 [−0.181, −0.064] | −0.041 [−0.060, −0.021] |
| High price | 6 | 12 | −0.256 [−0.356, −0.156] | −0.043 [−0.059, −0.026] |
| High price | 12 | 7 | −0.632 [−0.882, −0.367] | −0.053 [−0.073, −0.031] |
| Low price | 3 | 23 | +0.147 [+0.080, +0.218] | +0.049 [+0.027, +0.073] |
| Low price | 6 | 12 | +0.269 [+0.155, +0.382] | +0.045 [+0.026, +0.064] |
| Low price | 12 | 9 | +0.085 [−0.102, +0.275] | +0.007 [−0.008, +0.023] |
| Low price | 24 | 2 | +0.676 [−0.017, +1.355] | +0.028 [−0.001, +0.056] |

[Start times and duration estimates](../output/eda/event-only-sb-timing.json)

### A4. Supporting analyses and files

| *Analysis* | *Results* |
| --- | --- |
| Event-window ATE and aggregate ATT | [Main estimates](../output/eda/event-only-ate.json) · [ATE feature sensitivity](../output/eda/ate-feature-sensitivity.json) |
| Survey response and complete answers | [Response flag](../output/eda/event-survey-flag-benchmark.json) · [Nine-answer comparison](../output/eda/event-only-ate.json) |
| No-signal comparisons | [Paired reference estimates](../output/eda/ate-outcome-comparison.json) · [Quiet-day DiD](../output/eda/reference-window-did-handcrafted.json) |
| Robustness checks | [Placebo dates](../output/eda/event-only-date-placebo.json) · [CM event and household influence](../output/eda/event-only-cm-influence.json) |
| Household profile checks | [Retrieval and load forecasts](../output/eda/profile-retrieval-forecast.json) · [Feature selection](../output/eda/feature-validation-uplift.json) |
| Household uplift modelling | [Full-calendar and temporal results](../output/eda/report-uplift.json) |
| Bill comparison | [Annual repricing](../output/eda/annual-repricing-intervals.json) · [DiD and cost breakdown](../output/eda/simple-did-repricing.json) |

### A5. SB DR-learner diagnostics

The DR-learner fits an XGBoost regressor to cross-fitted doubly robust scores. The correction to the outcome-model contrast divides treated residuals by estimated tariff probabilities and flat-tariff residuals by their complements. For the handcrafted evaluator in full-calendar cross-validation, estimated probabilities ranged from **0.05% to 99.99%** and **47** propensities were clipped at 0.03 or 0.97. For households on the dynamic tariff, the median inverse weight was **5.0**, the 95th percentile **14.3**, and the maximum **33.3**.

For cheap SB, the held-out doubly robust scores had a standard deviation of **3.04 kWh** per household per event. The 1st, 50th and 99th percentiles were **−6.03, +0.15 and +7.59 kWh**. These held-out scores use the same score construction as the DR-learner's inner-fold target. This dispersion can make it difficult to learn a stable household ranking. [Overlap and score diagnostics](../output/eda/report-uplift.json)

### A6. Limits of the uplift validation

Full-calendar cross-validation holds out households on the same calendar. The temporal test trains on January–October and tests on November–December 2013. Feature selection used January–April. Earlier runs examined late outcomes, and the sample requires full-year meter coverage. We fitted the typical-day dictionary once on 2012 readings from all households.

The bootstrap holds event dates and fitted scores fixed. The late test includes three high-price SB and two CM events. AIPW assumes the tariff groups are comparable given pre-trial features. [Full-calendar and temporal results](../output/eda/report-uplift.json)

### A7. Household embedding training

![Two-branch CNN showing how a household embedding and two recent weeks are used to forecast 168 hourly values](./report-assets/household-forecast-architecture.png)

#### Forecast inputs and target

We sum consecutive pairs of half-hour readings into hourly energy values. The household branch takes the 13 weeks starting 2 July through 24 September 2012. Its input has two channels per hour, electricity use and an observation mask. Missing values are set to zero alongside the mask. The short-term branch aligns the two weeks immediately before the target by hour of the week and adds sine and cosine clock features for daily and weekly cycles. Each example requires three consecutive complete weeks for the two inputs and the target. Triplets spanning the October clock change were excluded.

#### Network architecture

The household branch uses two shared Conv1D layers with eight filters each. The first uses a kernel of nine hours and stride three. The second uses a kernel of five positions at the reduced resolution. Average pooling across the 13 weeks keeps the hour-of-week positions separate. A dense layer with a tanh activation compresses those features to 8, 16, or 32 values. The recent-week branch has an initial Conv1D layer and three residual layers. It uses 16 channels, kernels of size five, and dilations of 1, 3, and 7 in the residual layers. The household vector is repeated across the 168 hours and concatenated with the recent-week features. Two pointwise convolutions predict a correction to the same-hour average of the two preceding weeks. The final forecast is clipped at zero.

For hour $h$ of the target week, let $x_{1,h}$ and $x_{2,h}$ be energy use at that hour in the two preceding weeks. Let $z_i$ be the household embedding and $\Delta_\theta(h; x_1,x_2,z_i)$ be the learned correction in kWh. We predict

$$
\widehat y_{i,h} = \max\!\left(0,\frac{x_{1,h}+x_{2,h}}{2}+\Delta_\theta(h;x_1,x_2,z_i)\right).
$$

#### Training and feature extraction

We split households into five folds. Within each training fold, 20% of households were held out for early stopping. Fit targets were the weeks starting 15 October, 12 November, and 19 November. Early stopping used the week starting 26 November. All dates are in 2012. We scaled demand using the training data and minimised the mean squared error of the hourly correction. We used Adam with learning rate 0.001, batches of 128, and up to 20 epochs. Early stopping restored the weights with the lowest validation loss after waiting up to four epochs for improvement.

For the ATE and uplift comparisons, we extract each household's fixed vector from the encoder for its fold. The ATE and uplift fits use the household vector by itself. [Training code](../scripts/evaluate_ukds_recent_week_cnn.py)

#### Contrastive training

Within each training fold, the encoder sees pairs of different weeks from the same household. Pairs from other households provide comparisons. The training weeks start from 2 July through 29 October 2012. We pool and normalise a household's embeddings from complete weeks starting from 2 July through 27 August to produce an 8- or 16-feature vector. [Contrastive training code](../scripts/evaluate_ukds_contrastive_weeks.py) · [Fold preparation](../scripts/prepare_ukds_contrastive_validation.py)

### A8. Half-hourly response to CM signals

We used a separate CNN to estimate when consumption changed within the CM windows. The analysis uses the same 13 events and 3,888 households as the wider handcrafted sample.

#### Model and estimation

- **Inputs.** One branch compresses 26 weeks of hourly 2012 meter readings into 16 features. A mask marks missing readings. A second branch uses mean load from training households on the flat tariff over seven days ending at least one day before each event. The model also uses the calendar and position in the price window.
- **Estimation.** Two output heads predict actual half-hourly use, one for each tariff. We combine held-out predictions with an estimated propensity in AIPW and sum the half-hour effects across each window. [Model code](../scripts/evaluate_ukds_cm_cnn_trajectory.py)

#### Half-hourly estimates

![Half-hourly tariff effect by position in each CM window, with the two estimated load profiles for one event](./report-assets/cm-event-only-trajectory.png)

The half-hour estimates sum to **−0.56 kWh** per household in the high-price window (95% CI [−0.72, −0.39]). The handcrafted AIPW estimate on the same sample and calendar was **−0.53 kWh** per event (95% CI [−0.69, −0.37]). The upper panels align windows by their relative duration. The lower panel shows the estimated demand under each tariff for one event. [Half-hourly estimates](../output/eda/cm-event-only-trajectory.json)

### A9. Combining handcrafted and learned features

We added the best width from each embedding family under the January–April selection rule. All rows use the same five household folds, X-learner and AIPW evaluator. The handcrafted profile leads on both high-price energy outcomes. Adding Contrastive-16 gives the largest point gain for low-price SB, with a paired interval that includes zero. [Combined profile results and paired intervals](../output/eda/combined-feature-validation.json)

*Top-to-bottom uplift gaps for combined profiles, January–April 2013*

| *Outcome* | *Handcrafted* | *Handcrafted + CNN-8* | *Handcrafted + Contrastive-16* | *Handcrafted + both* |
| --- | ---: | ---: | ---: | ---: |
| SB high (kWh) | +0.517 | +0.247 | +0.407 | +0.163 |
| SB low (kWh) | +0.132 | +0.148 | +0.314 | +0.108 |
| CM high (kWh) | +1.881 | +1.588 | +1.632 | +1.708 |
| CM share (pp) | +0.240 | +0.467 | +0.431 | +0.671 |
