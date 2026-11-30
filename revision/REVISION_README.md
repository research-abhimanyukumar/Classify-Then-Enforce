# Revision scripts (response to the pre-submission feedback)

These scripts add the analyses used in the revised manuscript. They do not change the rules,
the data or any earlier result file. Run them from the experiment folder.

## Already run (no network needed) - results are in `results/revision/`

| Script | What it does | Output |
|---|---|---|
| `revision/08_reproduce.py` | Re-runs enforcement for every fresh item and every counterfactual strategy and checks it against `results/test2/middleware_run.jsonl` (0 mismatches); retrains TF-IDF (93.9% / 98.5%); re-runs the deployed DistilBERT (97.6% / 99.1%) and saves its logits | `distilbert_logits.json` |
| `revision/10_revision_analyses.py` | End-to-end routing with every classifier; emulated topic-level guard policies; two-sided paired-bootstrap p-values with Holm correction; Wilson and Clopper-Pearson intervals; traffic-mix reweighting; simulated misrouting; reference-set sensitivity; MSP / max-logit / energy OOD scores; top-2 routing on cross-domain items; test split vs fresh set | `revision_analyses.json`, `revision_tables.md`, `mix_grid.json`, `strategy_outcomes.json` |
| `revision/13_make_round3_sheets.py` | Blind sheets for a financial-services annotator (D, all 329 items), the 128 unlabelled fresh items for A/B/C, and an adjudication sheet (125 non-unanimous items) | `annotation_round3/` |
| `revision/14_make_revision_figure.py` | Fig. 7 of the revised paper | `results/revision/fig_routing.pdf` |

## To run (needs Hugging Face and/or the Gemini API)

Each one feeds straight back into `10_revision_analyses.py`; re-run it afterwards.

1. **Guard model baseline (feedback item 2).**
   `python revision/09_guard_baselines.py llamaguard --model meta-llama/Llama-Guard-3-8B`
   and the S6/S7-only variant `... llamaguard --only S6 S7`.
2. **LLM-judge enforcer with the 16 rules as text (feedback item 2).**
   `python revision/09_guard_baselines.py judge --scope all` and `--scope routed`.
3. **All three seeds on the fresh set (should-fix: seeds).**
   `python revision/11_seed_fresh_eval.py`  -> `results/seed_fresh_eval.json`
4. **Second responder model (feedback item 5).**
   `python revision/12_second_responder.py --backend hf --model Qwen/Qwen2.5-7B-Instruct`
   (or `--backend gemini --model <another model id>`), then the two pipeline commands printed in the
   script's docstring.
5. **Annotation round 3 (feedback item 4).** Annotators label `annotation_round3/annotation_sheet_D.csv`
   (new financial-services annotator) and `annotation_sheet_{A,B,C}_extra.csv` blind, with
   `ANNOTATION_GUIDE.md`; afterwards all four meet to fill `adjudicated_label` in
   `adjudication_sheet.csv` (and any new disagreements). `10_revision_analyses.py` then uses the
   majority of four (adjudicated label where filled) over all labelled items.

Failed API calls are recorded as errors, never replaced silently; a failed baseline call is
counted as an escalation in the analysis (the conservative choice) and the count of errors is in
the `.meta.json` file next to each baseline output.
