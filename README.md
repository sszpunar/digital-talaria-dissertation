# Digital Talaria

**Digital Talaria: The Adaptivity Gap, Environment Headroom, and the Cost of a Proxy Objective in Simulated Marathon Training-Plan Recommendation**

Sean Eben Aloysius Szpunar
Doctor of Philosophy, School of Technology and Engineering
National University, San Diego, California
December 2026

## About this repository

This repository holds the research artifact for the dissertation named above: the simulator of recreational marathon runners, the nine plan-makers, the evaluation and analysis code, the pinned dependencies, the study cohort definition, and the summary results reported in the dissertation. Every runner and every run can be regenerated from recorded seeds.

## The study in brief

Adaptive training-plan recommenders are built on the premise that adapting to the athlete improves the athlete's outcome, yet that premise is rarely measured, and such systems are usually trained on behavioral signals rather than on the outcome they promise. This study measures the adaptivity gap: the difference in mean simulated race-day marathon pace between the best declared adaptive plan-maker and the best declared fixed plan-maker.

A simulator generates recreational marathon runners, each with a fitness-fatigue physiology that no plan-maker can observe. Five adaptive and four fixed plan-makers, including the study's Talaria Fusion Network (TFN), each prescribe one session type per week for 20 weeks under identical training-load rules. Every learned plan-maker is trained to predict session adherence; a type-blind fixed plan is tuned on race-day pace. The best plan-maker of each class is selected on a study cohort and scored on a fresh confirmatory cohort across six generator configurations, with paired bootstrap intervals that repeat the selection in every resample.

The findings, their interpretation, and their limitations are reported in the dissertation.

## Repository layout

| Path | Contents |
|---|---|
| `src/data_gen/` | Runner and cohort generation, session catalog, training-load rules |
| `src/simulation/` | Ground-truth physiology, adherence model, and the simulated training block |
| `src/constraints/` | The training-load constraint layer shared by every plan-maker |
| `src/models/` | The plan-makers: logistic regression, XGBoost, two-tower network, SASRec, transformer, the TFN, and the fixed reference plans |
| `src/training/` | Training of the learned plan-makers |
| `src/tuning/` | Hyperparameter tuning and the search for the type-blind plan |
| `src/evaluation/` | Race-day evaluation, the adaptivity-gap estimate and bootstrap, headroom ceilings, and descriptive measures |
| `tests/` | Automated tests |
| `tools/` | Supporting scripts |
| `plans/` | The plan the confirmatory evaluation ran on |
| `data/profiles/` | The study cohort definition and its provenance record |
| `data/study_inputs/` | The declared class lists, the selected tuning settings, the generator acceptance result, and the code marker the analysis checks |
| `results/` | Summary results of the confirmatory evaluation and the post hoc contrasts |

## Reproducing the study

1. Install Python 3.11 and the pinned dependencies:

   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Regenerate the cohorts. The study cohort is defined in `data/profiles/`; the confirmatory cohort is regenerated from its seed:

   ```
   python -m src.data_gen.profile_generator --output-dir data/regenerated_profiles
   python -c "from src.data_gen.profile_generator import CONFIRMATORY_MEMBERS, generate_confirmatory_member as g; [g(f'data/confirmatory/{m}', m) for m in CONFIRMATORY_MEMBERS]"
   ```

3. Train the plan-makers and run the evaluation:

   ```
   python -m src.simulation.study_orchestrator --plan plans/confirmatory_plan.json
   ```

4. Produce the summary results:

   ```
   python -m src.evaluation.headline --out results/headline.json
   python -m src.evaluation.descriptive --out results/descriptive.json
   python -m results.posthoc.posthoc_paired_contrasts data/race_day results/posthoc_paired_contrasts.json
   ```

The full evaluation took about six and a half days on a desktop machine, including pauses and restarts. The race-day records are not included in this repository because of their size; running the evaluation regenerates them. The `results/` folder holds the summary outputs reported in the dissertation.

To run the tests:

```
pip install -r requirements-dev.txt
pytest
```

## Not included

The FitRec dataset (Ni, Muhlstein, & McAuley, 2019) is licensed for academic use and may not be redistributed. It is available from its authors at https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html.

## Contributions

This repository is the frozen research artifact for the dissertation; it does not accept contributions.

## License

Code is released under the MIT License (see LICENSE). The data in data/ and the results in results/ are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/
