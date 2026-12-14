# PJT2: Prior Bias vs. Demographic Bias in VLMs

Testing whether counterfactual visual prior-bias and counter-stereotypical demographic/cultural errors in VLMs share a transferable visual-grounding mechanism.

## Day 1: Zero-shot transfer check setup

Added the initial evaluation scripts to run on Kaggle (2x T4):
- build_bench.py: samples counterfactual splits from anvo25/vlms-are-biased, Intel/SocialCounterfactuals, and thoughtworks/CulturalCounterfactuals.
- eval_models.py, eval_utils.py: 4-bit eval and answer parsing for Qwen3-VL-8B-Instruct vs. EVAN-8B and Qwen3.5-9B vs. Evidence-RL-9B.
- analyze.py, kaggle_run.ipynb: McNemar paired tests, cross-domain correlation, and Kaggle runner.
