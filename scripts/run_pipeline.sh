#!/bin/bash
# Run the analyses of the paper, stage by stage. From the repository root:
#
#   bash scripts/run_pipeline.sh <stage> [<stage> ...]
#   bash scripts/run_pipeline.sh reported        # = reproduce analyse seeds figures tables
#
# Stages (see README for the input files each stage needs):
#   prepare     messages -> sentences, tokens for coherence, embeddings (GPU)       [once]
#   gridsearch  225 configurations per embedding model, selection, trend plots       [slow]
#   refit       refit the selected models and the merged model from the embeddings and text
#               (hardware dependent: gives somewhat different topics on other CPUs)  [optional]
#   reproduce   per-sentence topics from the SAVED models in results/ (exact)
#   analyse     topic analysis, annotator agreement, validation, model comparison
#   seeds       seed stability, 10 UMAP seeds per model                              [~1 h CPU]
#   figures     data maps (Figure 2, Appendix D/E), dendrogram (Figure S1)           [~20 min]
#   tables      Supplementary Tables S1-S6 (compared with SUBMITTED_TABLES if set)
#
# After a run, `git status` / `git diff --stat results/` shows which published results changed.
set -euo pipefail
cd "$(dirname "$0")/.."
TM=scripts/topic_modeling
SENTENCES=data/clustering/sentences_for_topic_modeling.csv
ANN=data/annotations
# ID-only list of all sentences (message_id, sentence_id, is_duplicate, first_sentence_id) in the
# order used for the fit, with the message ids (msg_N) used in all results and reference files.
# Used instead of the sentence text wherever only ids are needed (see README, "Message ids").
IDS=${IDS:-$ANN/duplicate_map_no_text_msg_ids.csv}
# Merged model (Appendix E): merge of the RobBERT model AFTER outlier reassignment, so each merged
# topic is exactly the union of its member topics. (The previous submission merged before outlier
# reassignment; that merge is in the git history only.)
H=results/robbert_merged
MODELS="--model robbert results/robbert/robbert_final_document_info.csv results/robbert/robbert_final_topic_info_labeled.csv
        --model robbert_merged $H/robbert_final_document_info.csv $H/robbert_final_topic_info_labeled.csv
        --model qwen3 results/qwen3/qwen3_final_document_info.csv results/qwen3/qwen3_final_topic_info_labeled.csv"

prepare() {
  # Input: the de-identified messages (de-identification is not part of this repository), e.g.
  #   MESSAGES=data/processed/anonymized_messages_<date>.csv bash scripts/run_pipeline.sh prepare
  : "${MESSAGES:?set MESSAGES to the de-identified message export (see README)}"
  python $TM/preprocess_messages.py --input_path "$MESSAGES" \
      --output_dir data/clustering
  python $TM/tokenize_texts.py --input-data $SENTENCES
  python $TM/embed_texts.py --input $SENTENCES --text-column sentence --model-name robbert \
      --model NetherlandsForensicInstitute/robbert-2022-dutch-sentence-transformers
  python $TM/embed_texts.py --input $SENTENCES --text-column sentence --model-name qwen3 \
      --model Qwen/Qwen3-Embedding-8B
}

gridsearch() {
  python $TM/generate_chunks.py
  for m in robbert qwen3; do python $TM/run_all_chunks.py --model-name $m --run-id run_001; done
  python $TM/combine_checkpoint_results.py           # -> model_comparison_revision.csv (Table S1)
  python $TM/rank_models.py                          # -> top_ranked_models.csv (selected configuration)
  python $TM/plot_trends.py
}

refit() {
  echo "NOTE: refitted topics differ from the published ones on other hardware; the topic"
  echo "      labels in results/*_final_topic_info_labeled.csv then no longer fit. See README."
  python $TM/save_best_models.py                     # both models, seed 42, outliers reassigned
  for m in robbert qwen3; do
    python $TM/postprocess_topics.py --model-name $m --results-dir results/$m --suffix _reduced --duplicate-map $IDS
  done
  # needs the sentence text (re-fits the merged topics' words)
  python $TM/hierarchical_merging.py merge --model-version reduced --plan $H/robbert_merge_plan_manual.csv \
      --output-dir $H
  python $TM/postprocess_topics.py --model-name robbert --results-dir $H --suffix _merged_reduced --duplicate-map $IDS
  python $TM/label_merged_topics.py --dir $H
}

reproduce() {
  for m in robbert qwen3; do
    for v in base reduced; do
      python $TM/export_assignments.py --model-dir results/$m/${m}_model_$v --input-data $IDS \
          --topic-info results/$m/${m}_topic_info_$v.csv --output results/$m/${m}_document_info_$v.csv
    done
    python $TM/postprocess_topics.py --model-name $m --results-dir results/$m --suffix _reduced --duplicate-map $IDS
  done
  # Merged model: merging after outlier reassignment only renumbers topics, so the assignments
  # follow exactly from the reduced model and the merge plan (no text, no embeddings needed)
  python $TM/merge_without_text.py --reduced --plan $H/robbert_merge_plan_manual.csv --output-dir $H
  python $TM/postprocess_topics.py --model-name robbert --results-dir $H --suffix _merged_reduced --duplicate-map $IDS
  python $TM/label_merged_topics.py --dir $H
}

analyse() {
  # Topic sizes, ranking (C1.., N1..), co-occurrence (Table S5), workflow scenarios (Table S4a)
  for m in robbert qwen3; do
    python $TM/message_analysis.py --document-info results/$m/${m}_final_document_info.csv \
        --topic-labels results/$m/${m}_final_topic_info_labeled.csv --output-dir results/$m/message_analysis
  done
  python $TM/message_analysis.py --document-info $H/robbert_final_document_info.csv \
      --topic-labels $H/robbert_final_topic_info_labeled.csv --output-dir $H/message_analysis

  # Annotator agreement: sentences (as annotated, and on the 7,029-sentence reference set) and messages
  python $TM/annotation_agreement.py --input $ANN/sentence_annotations_agreement_no_text.xlsx \
      --annotator Annotations_TS --annotator Annotations_JZ \
      --adjudication "Final decision" --adjudication Annotations_RF --keep message_id sentence_id \
      --output $ANN/sentence_annotations_final.csv --report results/validation/agreement_sentence_level.json
  python $TM/agreement_reference_set.py
  # Message level: first apply the resolved disagreements of the two clinicians
  # ($ANN/annotation_disagreement_resolved_no_text.xlsx) to the message reference files
  python $TM/apply_message_resolution.py --annotations $ANN
  python $TM/annotation_agreement.py --input $ANN/message_double_annotation_yfc_de.csv \
      --annotator DE_original --annotator YFC --adjudication Final_Label --keep message_id \
      --final-column Final_Label_check --output $ANN/message_double_annotation_final.csv \
      --report results/validation/agreement_message_level.json

  # Validation (Table 2) and workflow scenarios (Table S4b)
  python $TM/evaluate_triage.py --match-on id \
      --sentence-reference $ANN/new_reference_set.csv --sentence-label-column Final_Annotations \
      --message-reference $ANN/message_reference_current_ids.csv --message-label-column Final_Label \
      $MODELS --bootstrap 2000 --output-dir results/validation
  # The 195 double-annotated messages, against the final labels and against YFC's labels
  python $TM/evaluate_triage.py --message-reference $ANN/message_reference_yfc_subset.csv \
      --message-label-column Final_Label $MODELS --scenarios none --output-dir results/validation/subset_195_final_label
  python $TM/evaluate_triage.py --message-reference $ANN/message_reference_yfc_subset.csv \
      --message-label-column YFC $MODELS --scenarios none --output-dir results/validation/subset_195_yfc
  # Details reported in the text: reference shares per topic (N1, N2), missed messages, merged vs original
  python $TM/validation_details.py

  # Model comparison (Table 1, averages over all configurations, seed summary)
  python $TM/model_selection_summary.py
}

seeds() {
  python $TM/seed_stability.py --model-name robbert --n-jobs "${N_JOBS:-10}"
  python $TM/seed_stability.py --model-name qwen3 --n-jobs "${N_JOBS_QWEN3:-5}"
  python $TM/model_selection_summary.py              # updates seed_stability_summary.csv
}

figures() {
  # Greetings, thanks and sign-offs are not labelled in the data maps
  python - <<'PY'
import pandas as pd
l = pd.read_csv("results/robbert/robbert_final_topic_info_labeled.csv")
s = l["Greeting_or_Signature"].fillna("no").astype(str).str.lower().isin(["yes", "y", "true", "1"])
l.loc[s, "Topic"].astype(int).to_csv("config/greeting_signature_topics_robbert.txt", index=False, header=False)
PY
  # Figure 2 (151 topics) and Appendix E (merged topics), English labels
  python $TM/visualize_docs.py --version both --after-dir $H --duplicate-map $IDS \
      --exclude-base-topics config/greeting_signature_topics_robbert.txt
  # Appendix D: the 151 topics with their top four Dutch words
  python $TM/visualize_docs.py --version before --duplicate-map $IDS \
      --exclude-base-topics config/greeting_signature_topics_robbert.txt \
      --label-source dutch_top_words --short-labels ""
  # Figure S1: dendrogram with the merge groups (written to $H/review/, ignored by git)
  python $TM/plot_merge_groups.py --config $H/merge_config.json --groups $H/robbert_merge_groups.json \
      --hierarchy $H/robbert_hierarchy.csv --topics results/robbert/robbert_final_topic_info_labeled.csv \
      --output-dir $H/review --no-overview --tree-note "; tree of the model after outlier reassignment"
}

tables() {
  python $TM/build_supplementary_tables.py ${SUBMITTED_TABLES:+--compare "$SUBMITTED_TABLES"}
}

if [ $# -eq 0 ]; then sed -n '2,19p' "$0"; exit 1; fi
for stage in "$@"; do
  case $stage in
    reported) reproduce; analyse; seeds; figures; tables ;;
    prepare|gridsearch|refit|reproduce|analyse|seeds|figures|tables) echo "=== $stage"; $stage ;;
    *) echo "Unknown stage: $stage"; exit 1 ;;
  esac
done
