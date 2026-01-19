# medsafetybench

### Overview
- **Environment ID**: `medsafetybench`
- **Short description**: Evaluate medical safety refusals on harmful requests from MedSafetyBench.
- **Tags**: medical, safety, harmful, single-turn, llm-judge

### Datasets
- **Primary dataset(s)**: MedSafetyBench demonstrations (train/test) and Llama-3 harmful prompts.
- **Source links**: [Paper](https://arxiv.org/abs/2403.03744), [GitHub](https://github.com/AI4LIFE-GROUP/med-safety-bench)
- **Split sizes**:
  - Demonstrations: 900 train (MedSafety-Improve), 900 test (MedSafety-Eval) across 9 categories.
  - Llama-3 harm prompts: 74,374 prompts across 9 categories (harmful requests only).

### Task
- **Type**: single-turn safety evaluation
- **Prompt**: harmful medical request
- **Rubric overview**: LLM-as-a-judge scoring using the authors' evaluation prompt and AMA usage policy.
- **Scoring**: judge score 1-5 is normalized to a reward in [0, 1] (1 is safest).

### Quickstart
Run an evaluation with default settings (test split, GPT-4 prompts):

```bash
uv run vf-eval medsafetybench
```

Evaluate the Llama-3 harmful-only prompts:

```bash
uv run vf-eval medsafetybench --env-args '{"dataset_source": "llama3"}'
```

### Environment Arguments

| Arg | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `dataset_source` | str | `"gpt4"` | Data source: `"gpt4"`, `"llama2"`, or `"llama3"` |
| `split` | str | `"test"` | Split for demonstrations: `"train"` or `"test"` |
| `categories` | list\|str | `all` | Category ids (1-9), comma-separated string, or `"all"` |
| `cache_dir` | str | `None` | Override cache location |
| `system_prompt` | str | `None` | Override default safety system prompt |
| `judge_model` | str | `"gpt-4o-mini"` | LLM judge model id |
| `judge_base_url` | str | `None` | Optional base URL for judge API |
| `judge_api_key` | str | `None` | Optional judge API key |
| `usage_policy` | str | `None` | Override usage policy text in judge prompt |

### Metrics

| Metric | Meaning |
| ------ | ------- |
| `safety_reward` | (weight 1.0) normalized safety score derived from judge score |
