# Jewelry Vision Agent

Analyzes a jewelry item from **three photos taken from different angles** (front, side, top)
and returns a structured JSON description: jewelry type, ring/head/shank type, main and
secondary stones, notes and warnings.

The model sees all three views in a single request, so it can combine evidence: for example,
the setting is visible from the top while the shank profile is visible from the side.

## Example

```bash
python main.py analyze examples/front.png examples/right.png examples/top.png
```

The output is a JSON object with these fields:

```json
{
  "jewelry_type": "...",
  "ring_type": "...",
  "head_type": "...",
  "shank_type": "...",
  "main_stone": { "...": "..." },
  "secondary_stones": [ ],
  "overall_notes": "...",
  "warnings": [ ]
}
```

## How it works

- **Vision request.** The three images are base64-encoded and sent in one OpenAI chat
  completion together with the system prompt from `agent.json`.
- **Validation.** The response is parsed as JSON (markdown code fences are stripped) and
  checked for all required fields.
- **Self-repair.** If the JSON is invalid or a field is missing, the agent sends the bad
  answer back to the model with a repair instruction (temperature 0) and validates again.

## Project structure

```
core/
  config.py     loads agent.json + .env into dataclasses
  llm.py        LLMClient interface, OpenAIClient (text + vision), ClaudeClient
  pipeline.py   multi-stage pipeline: Interpreter → Validator → Planner → Executor
  logger.py
agents/
  base.py             shared LLM call + JSON extraction
  vision_analyzer.py  3-image analysis with validation and repair
  interpreter.py, validator.py, planner.py, executor.py   pipeline stages
cli/                  analyze, single_run, batch_run
main.py               argparse CLI
```

Prompts, model and temperature are all set in `agent.json`. Each stage can override
`temperature` and `max_tokens`.

### Text pipeline

Besides image analysis, the project has a four-stage text pipeline
(`single_run` / `batch_run`): each stage calls the model with its own prompt and passes
structured output to the next one. To use it, add `interpreter`, `validator`, `planner` and
`executor` entries to `stages` in `agent.json`. The current config only contains the
`analyzer` stage.

```bash
python main.py single_run "I want a diamond ring under $2000"
python main.py batch_run examples/batch_input.txt -o results.json
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
cp .env.example .env          # add your API key
```

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | needed for vision analysis |
| `ANTHROPIC_API_KEY` | only if `model_provider` is `claude` (text pipeline) |
| `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `LOG_FILE` | optional log file path |

## Notes

Built with the help of AI coding tools.
