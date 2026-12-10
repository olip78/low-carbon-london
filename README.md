# Dynamic electricity pricing in London: a causal inference study

How much did households reduce demand when electricity was expensive, and could we predict which households would respond most? We studied these questions in the 2013 Low Carbon London trial. Of the 3,305 households in our main analysis, 705 chose a dynamic tariff. The others stayed on a flat tariff.

## Questions and methods

- **Would households pay less for the same electricity?** We priced each household’s meter readings under both tariffs and used difference-in-differences as a separate check on savings.
- **How did households respond to price signals?** System Balancing (SB) used high or low prices to manage demand. Constraint Management (CM) placed a high-price window between two low-price windows. We estimated average treatment effects with AIPW and TMLE, adjusting for pre-trial consumption. We also compared event hours with similar hours on days without signals. Because households chose their tariff, the estimates depend on how comparable the groups were after adjustment.
- **Could pre-trial data identify stronger responders?** We tested uplift models, including the X-learner, R-learner and causal forest, using handcrafted and neural consumption profiles. We evaluated household rankings in five-fold cross-validation and on events held out at the end of the year.

## Findings

- **Bills.** At unchanged consumption, 88.8% of flat-tariff households would have saved money at dynamic rates. Average annual savings across the group were £12.47, before trial payments or reimbursements.
- **Demand.** Households used less electricity during high-price events and more during low-price SB events. Across high-price hours in 55 events, the 705 participating households drew an estimated **9.9% less power** than under the flat tariff (95% CI 7.7% to 12.0%), or **32.7 kW less on average**.
- **Response to the signal.** During high-price CM hours, the estimated reduction was **0.59 kWh per household per episode**. It was **0.34 kWh** after accounting for the difference between tariff groups in comparable hours without a signal.
- **Household ranking.** In cross-validation, the estimated tariff-induced reduction during high-price CM was **0.83 kWh larger** per household per episode in the X-learner’s top quarter than under random selection (95% CI 0.27 to 1.45). On late events, the main model’s intervals included zero for all three signals.

Developed in collaboration with **OpenAI Codex**. [Full report (PDF)](output/pdf/london-tariff-report.pdf) · [Report (Markdown)](docs/london-tariff-report.md) · [Reproduction guide](docs/reproduction.md) · [Analysis code](scripts/) · [Data access](https://doi.org/10.5255/UKDA-SN-7857-2)
