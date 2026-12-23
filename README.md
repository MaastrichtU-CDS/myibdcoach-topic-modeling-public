# Topic modeling of patient messages in MyIBDcoach

Code and aggregate results for the paper on topic modeling of patient-to-clinician messages
in the MyIBDcoach telemonitoring platform for inflammatory bowel disease (IBD). Patient
messages were split into sentences, embedded with two embedding models (RobBERT-2022 and
Qwen3-Embedding-8B) and clustered with BERTopic. Each topic was labelled *Clinical* or
*Non-Clinical*, and these labels were validated against sentences annotated by two
non-clinician investigators and messages annotated by clinicians.

> **Privacy.** The messages, sentences and sentence embeddings are confidential patient data.
> They are **not** in this repository and must never be committed. Read
> [Privacy: before every commit](#privacy-before-every-commit) before you commit anything.

---

## Contents

| | |
|---|---|
| `01_Topic_Modeling.ipynb` | Results viewer: shows all results of the paper from `results/`, in the order of the paper. Needs no data. |
| `scripts/run_pipeline.sh` | Runs the analyses, stage by stage (see [Reproducing the results](#reproducing-the-results)). |
| `scripts/topic_modeling/` | The analysis scripts (each has a docstring with inputs, outputs and usage). |
| `scripts/check_no_patient_data.py` | Checks that nothing you are about to commit contains patient data. |
| `config/` | Dutch stop words, workflow scenarios, short figure labels, greetings/sign-off topics. |
| `results/` | Fitted models and aggregate results (no text; see [Results and the paper](#results-and-the-paper)). |
| `requirements.txt` | Exact package versions used (Python 3.11.3). |

---

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
```

The pinned `torch` and `nvidia-*` packages are the CUDA 12 builds. Only the embedding step
(`prepare`) needs a GPU; you can leave those packages out on a CPU-only machine.

---

## Data for a new workspace

None of these files are in git: `data/` and `embeddings/` are ignored. Copy them from the
secure environment into the same paths.

| Path | Contents | Needed for stage |
|---|---|---|
| `data/annotations/duplicate_map_no_text_msg_ids.csv` | All 49,458 sentences as ids only (`message_id`, `sentence_id`, `is_duplicate`, `first_sentence_id`), in the order used for the fit | `reproduce`, `figures` |
| `data/annotations/sentence_annotations_agreement_no_text.xlsx` | Sentence labels of both annotators and the adjudication (7,180 sentences, as annotated) | `analyse` |
| `data/annotations/new_reference_set.csv` | Sentence reference set after the revised preprocessing (7,029 sentences, ids + label) | `analyse` |
| `data/annotations/reference_messages_old_to_current.csv` | Old → current message and sentence ids of the reference set | `analyse` |
| `data/annotations/message_reference_current_ids.csv` | Message reference standard (2,321 messages, ids + label; the 24 resolved disagreements are applied by `apply_message_resolution.py`) | `analyse` |
| `data/annotations/message_double_annotation_yfc_de.csv` | The 200 messages labelled by two clinicians (DE, YFC), plus the final label (`Final_Label`: their shared label, or the resolved label where they disagreed; set by `apply_message_resolution.py`) | `analyse` |
| `data/annotations/annotation_disagreement_resolved_no_text.xlsx` | The 24 messages on which the two clinicians disagreed, with both labels and the label they agreed on after discussion (`Final decision`) | `analyse` |
| `data/annotations/message_reference_yfc_subset.csv` | The 195 of those with both labels | `analyse` |
| `embeddings/topic_modeling/robbert_sentences_for_topic_modeling.npy`, `qwen3_…npy` | Sentence embeddings (one row per unique sentence) | `seeds`, `figures`, `gridsearch`, `refit` |
| `embeddings/topic_modeling/robbert_umap_2d_unique.npy` | Cached 2D layout of the data maps. Without it the layout is recomputed and will look slightly different. | `figures` |
| `data/clustering/sentences_for_topic_modeling.csv` (+ `_tokens.pkl`), `cleaned_patient_messages_for_topic_modeling.csv` | Sentences and messages **with text**: output of `prepare` | `gridsearch`, `refit` |
| `data/processed/anonymized_messages_<date>.csv` | De-identified messages, the starting point of the pipeline (columns `provider_name`, `user_guid`, `date_time`, `direction` and `message_anonymized` or `message`; an existing `message_id` is kept). The de-identification itself is not part of this repository yet. | `prepare` |

Everything in `data/annotations/` holds ids and labels only, with one exception:
`message_sample_for_second_annotator_yfc_no_text.xlsx` **does** contain message text despite
its name. It is not needed here; don't copy it.

### Message ids

The models were fitted on a sentence file in which messages were numbered `msg_N`. All
results and reference files use these ids. The current `preprocess_messages.py` numbers
messages `mumc_pt_N` instead; the sentence ids (`sent_N`) are the same. That's why the
pipeline takes ids from `duplicate_map_no_text_msg_ids.csv` (variable `IDS` in
`run_pipeline.sh`) rather than from the sentence file. If you rerun `prepare`, the new
sentence file has `mumc_pt_N` ids; `reference_messages_old_to_current.csv` lists both ids
for the reference messages.

---

## Reproducing the results

From the repository root, with the venv active:

```bash
bash scripts/run_pipeline.sh reproduce analyse tables      # ~3 min, CPU; ids + annotations only
bash scripts/run_pipeline.sh seeds                          # ~1 h CPU; needs embeddings
bash scripts/run_pipeline.sh figures                        # ~20 min; needs embeddings
# or all five at once:
bash scripts/run_pipeline.sh reported
```

| Stage | What it does |
|---|---|
| `prepare` | messages → sentences, tokens for coherence, embeddings (GPU). `MESSAGES=data/processed/anonymized_messages_<date>.csv bash scripts/run_pipeline.sh prepare` |
| `gridsearch` | 225 configurations per embedding model, selection of one per model, trend plots (slow) |
| `refit` | refits the selected models and the merged model (merging re-fits topic words, so it needs the sentence text; see [Two levels](#two-levels-of-reproduction)) |
| `reproduce` | per-sentence topics from the **saved** models in `results/` |
| `analyse` | topic sizes and ranking, co-occurrence, workflow scenarios, annotator agreement, validation (Table 2), model comparison (Table 1) |
| `seeds` | seed stability: 10 UMAP seeds per model (Table S2) |
| `figures` | data maps of the 151 topics (Figure 2; Dutch top words: Appendix D) and of the merged topics (Appendix E), and the dendrogram (Figure S1) |
| `tables` | `results/Supplementary_Tables_S1-S6.xlsx` |

### Checking that the results are the same

The published results are committed, so after a run:

```bash
git status --short results/         # files that changed
git diff --stat results/
SUBMITTED_TABLES=/path/to/submitted/Supplementary_Tables_S1-S6.xlsx bash scripts/run_pipeline.sh tables
                                    # compares every sheet cell by cell with the submitted workbook
```

`reproduce analyse tables` was tested this way in a clean copy: every committed file came out
byte-identical, and every sheet matched the submitted tables. The `.xlsx` always shows as
changed, because Excel files store the time they were saved; use the `--compare` output for
it. Stages `prepare`, `gridsearch` and `refit` were not rerun for this check.

### Two levels of reproduction

1. **Exact, from the saved models (`reproduce` onwards).** The folders `results/*/*_model_*`
   are the fitted BERTopic models (safetensors format). Their `topics.json` holds the topic of
   every unique sentence, so `export_assignments.py` rebuilds the assignments exactly, on any
   machine. Everything downstream follows from them.
2. **Refit from the embeddings (`gridsearch`, `refit`, `seeds`).** UMAP results depend on the
   processor type, and for Qwen3 also on the number of CPU threads, even with a fixed seed.
   Repeated fits on the same type of machine with the same threads are identical; otherwise
   they are not. The primary models were fitted on 1 Dec 2026 on Intel Xeon Platinum 8360Y
   nodes (4 CPUs, 4 threads).
   - Seed stability (Tables S2a/S2b): 10 seeds (42, 1–9) on the same processor type and
     threads as the primary fits (Intel Xeon Platinum 8360Y, `results/seed_stability/intel/`).
     Seed 42 reproduces both saved models exactly (ARI 1.0).
   - Hardware check (Table S2a): seed 42 on an AMD EPYC 7F72 node with the same 4 threads
     (`results/seed_stability/amd_seed42/`) gives ARI 0.62/0.65 (RobBERT) and 0.72/0.78
     (Qwen3) against the saved models, before/after outlier reassignment, within the range
     seen between seeds. On AMD the thread count made no difference (identical to the
     earlier AMD run); on Intel with 1 thread, RobBERT was again identical but Qwen3 was not
     (185 topics).

   `results/seed_stability/amd_10_seeds/` holds the earlier 10-seed run on AMD (1 thread; not in
   the tables; see `results/seed_stability/README.md`). Its
   variation between seeds is similar (mean pairwise ARI after outlier reassignment: RobBERT
   0.72 AMD / 0.78 Intel, Qwen3 0.73 / 0.72;
   `results/model_comparison/seed_stability_summary.csv`). The Intel run is:
   ```bash
   export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
   for m in robbert qwen3; do
     python scripts/topic_modeling/seed_stability.py --model-name $m --n-jobs 1 \
       --output-dir results/seed_stability/intel
   done
   ```
   On a new platform:
   - a refit gives somewhat different topics. The topic labels in
     `*_final_topic_info_labeled.csv` then no longer fit, and the topics would have to be
     labelled again;
   - the seed-stability numbers will differ slightly. The conclusion (mean pairwise
     ARI ≈ 0.72–0.78) should hold.

### Steps done by hand (inputs, not outputs)

These files were made or checked by people. The pipeline reads them; don't regenerate them:

| File | Made by |
|---|---|
| `results/*/*_final_topic_info_labeled.csv` | Topic labels (description, Clinical/Non-Clinical, greeting/signature flag), via `make_labeling_template.py create` and labelling by the authors. **Don't run `make_labeling_template.py collect`**: it would overwrite the final labels. |
| `results/labeling/label_changes.csv` | Record of the labels changed to follow the annotation guideline after clinician review, with the label at that time and the Dutch top words (documentation only; not used by the pipeline, not a supplementary table) |
| `results/robbert_merged/merge_config.json` | Merge groups of the topic merging (Appendix E): each group is one branch of the topic hierarchy of the model after outlier reassignment. Also holds the group descriptions, themes, and the label of the groups whose member topics have different labels (`merged_labels`). `make_merge_plan.py --dir results/robbert_merged --groups-json …/merge_config.json` writes the merge plan; `plot_merge_groups.py --config …` the review material and Figure S1. |
| `data/annotations/new_reference_set.csv` | Sentence annotations transferred to the revised sentence split (`transfer_reference_annotations.py`; needs the text of both splits) |
| `config/workflow_scenarios.json`, `config/figure_short_labels.json` | Scenario definitions and short figure labels |

---

## Results and the paper

| In the paper | File | Script |
|---|---|---|
| Section 2.1/3.2: numbers of messages, sentences, topics; % Clinical; sentences per message (maximum 28); messages with only greeting or signature topics | `results/*/message_analysis/summary.json` | `message_analysis.py` |
| Table 1: selected configurations | `results/model_comparison/table1_selected_configurations.csv` | `model_selection_summary.py` |
| Section 3.1: averages over all configurations | `results/model_comparison/metric_summary_all_configurations.csv` | `model_selection_summary.py` |
| Section 3.1: seed stability | `results/model_comparison/seed_stability_summary.csv` | `seed_stability.py`, `model_selection_summary.py` |
| Hyperparameter trends | `results/model_comparison/plots_*/*.png` | `plot_trends.py` |
| Section 3.2: annotator agreement | `results/validation/agreement_sentence_level_reference_set.json` (7,029 sentences), `agreement_sentence_level.json` (7,180 as annotated), `agreement_message_level.json` (200 messages) | `agreement_reference_set.py`, `annotation_agreement.py` |
| Table 2: validation (and the merged topics, Appendix E: model `robbert_merged`) | `results/validation/validation_metrics.csv` | `evaluate_triage.py` |
| Extra check (not reported in the paper): validation on the 195 of the 200 double-annotated messages that map to current messages, against the final labels and against YFC's labels | `results/validation/subset_195_{final_label,yfc}/validation_metrics.csv` | `evaluate_triage.py` |
| Section 3.3: largest topics (C1…, N1…) | `results/*/message_analysis/topic_ranking.csv` | `message_analysis.py` |
| Section 3.3: share of reference sentences annotated *Clinical* per topic (e.g. N1, N2) | `results/validation/robbert_reference_by_topic.csv` | `validation_details.py` |
| Section 3.2 / Discussion: missed *Clinical* messages and their topics | `results/validation/robbert_missed_messages_by_topic.csv`, `validation_details.json` (`missed_messages`) | `validation_details.py` |
| Appendix E: reference messages whose prediction changes with the merged topics | `results/validation/validation_details.json` (`merged_vs_original_reference_messages`) | `validation_details.py` |
| Figure 2: data map, the 151 RobBERT topics | `results/robbert/plots/robbert_before_merging_top_15_interpretation_topics_plot.png` | `visualize_docs.py` |
| Appendix D: data map with Dutch top words | `results/robbert/plots/robbert_before_merging_top_15_dutch_top_words_topics_plot.png` | `visualize_docs.py --label-source dutch_top_words --short-labels ""` |
| Appendix E: data map, merged topics | `results/robbert_merged/plots/robbert_after_merging_top_15_interpretation_topics_plot.png` | `visualize_docs.py --after-dir results/robbert_merged` |
| Figure S1: dendrogram with merge groups | `results/robbert_merged/merge_groups_dendrogram.png` | `plot_merge_groups.py --config results/robbert_merged/merge_config.json …` (see `figures` in `scripts/run_pipeline.sh`; writes to `results/robbert_merged/review/`, ignored by git) |
| Table S1: grid search | `results/model_comparison/model_comparison_revision.csv` | `combine_checkpoint_results.py` |
| Table S2a/b: seeds | `results/seed_stability/intel/*/*_metrics_per_seed.csv`, `*_pairwise_stability.csv` (Intel, 10 seeds); hardware check: `results/seed_stability/amd_seed42/*/*_metrics_per_seed.csv` (AMD, seed 42) | `seed_stability.py` |
| Table S3a/b/c: all topics (RobBERT, merged RobBERT, Qwen3) | `results/{robbert,robbert_merged,qwen3}/*_final_topic_info_labeled.csv` | labels by hand; merged labels from the member topics and `merge_config.json` (`label_merged_topics.py`) |
| Table S4a/b: workflow scenarios | `results/*/message_analysis/workflow_sensitivity.csv`, `results/validation/validation_metrics_scenarios.csv` | `message_analysis.py`, `evaluate_triage.py` |
| Table S5: topic co-occurrence (the 151 topics) | `results/robbert/message_analysis/topic_cooccurrence_pairs.csv` | `message_analysis.py` |
| Table S6: merged topics and their member topics | `results/robbert_merged/robbert_final_topic_info_labeled.csv`, `merge_config.json` | `build_supplementary_tables.py` |
| All supplementary tables | `results/Supplementary_Tables_S1-S6.xlsx` | `build_supplementary_tables.py` |

Not in this repository: Table 3 (example messages; patient text) and Figure 1 (flow
diagram).

**Topic merging (Appendix E).** The 151 topics of the model after outlier reassignment were
merged along its topic hierarchy (only whole branches), giving 80 topics. Because the model has
no outliers left, merging only renumbers topics: each merged topic is exactly the union of its
member topics, and `merge_without_text.py --reduced` rebuilds the assignments from the saved
reduced model without text. The topic *words* of the merged model (re-fitted c-TF-IDF) need the
sentence text and were computed in the secure environment (`hierarchical_merging.py merge
--model-version reduced`); `merge_without_text.py` keeps these words when the member topics are
unchanged, so stage `reproduce` gives the same files. The assignments, sizes and labels do not
depend on the words.
The merge of the previous submission (made before outlier reassignment, 79 topics) is no longer
in `results/`; it is in the git history.

Other files in `results/`: the fitted models (`*_model_base`, `*_model_reduced`), topic
tables before post-processing (`*_topic_info_*.csv`), run settings (`*_run_config.json`),
merge details in `results/robbert_merged/` (`robbert_topic_mapping.csv`,
`robbert_merge_plan_manual.csv`, `robbert_hierarchy.csv`, `robbert_topic_tree.txt`,
`robbert_merge_groups.json`), and an overview of the seed runs in
`results/seed_stability/README.md`.

---

## Privacy: before every commit

- `.gitignore` is a **whitelist** for `results/`: everything there is ignored except the
  aggregate files listed in `.gitignore`. `data/`, `embeddings/`, `*.npy`, `*document_info*`,
  `*predictions*` and the like are always ignored. If a new result needs committing, add its
  exact path to `.gitignore`, and only if it has no row per sentence or message.
- Files the pipeline writes that must stay local: `*_document_info*.csv` (topic per
  sentence), `message_level_topics.csv`, `predictions*.csv`, `false_negatives*.csv`, and
  `unmatched_reference_sentences.csv` (written **with text** when `evaluate_triage.py` matches
  on text). All are ignored.
- **Clear notebook outputs before committing** (Kernel → Restart & Clear Output). An output
  cell can easily show sentences.
- Run the check before every commit:

  ```bash
  python scripts/check_no_patient_data.py
  ```

  It checks everything `git add -A` would commit: forbidden paths, text columns,
  sentence-like cells, notebook outputs and file size. To run it automatically, install it
  once per clone as a pre-commit hook:

  ```bash
  printf '#!/bin/sh\nexec python scripts/check_no_patient_data.py\n' > .git/hooks/pre-commit
  chmod +x .git/hooks/pre-commit
  ```
- The fitted models are shared on purpose: they contain topic words, topic embeddings (topic
  means) and topic numbers, but no sentences or sentence embeddings. Their vocabulary was
  checked for names and contact details. Embeddings are available on request only, because
  they can partly be inverted to text.
