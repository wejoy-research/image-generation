#!/bin/bash
# Rebuild every table, number macro and data figure of the paper from the raw per-run results in results/ (CPU only, about a minute).
# Order: tables and number macros first (numpy only), then the audits, then the figures that need system fonts for Hindi/Bengali text;
# a figure step that fails (usually missing fonts) is reported and skipped, so tables and numbers never depend on it.
# Writes tables/, figures/, notes/translation_spotcheck.csv and the derived results/*.json.
set -e -o pipefail
cd "$(dirname "$0")/.."
for s in translation_retention build_tables build_supp_tables bootstrap_ci unseen_caption_analysis verify_head_corr mt_agreement \
         fig_order_study fig_lang_study build_compute build_numbers; do
  echo "running figsrc/$s.py"; python3 figsrc/$s.py > /dev/null
done
echo "--- independent recomputation of the key numbers (audit_numbers.py)"; python3 figsrc/audit_numbers.py | tail -n 3
echo "--- completeness of the raw result files (check_complete.py)"; python3 figsrc/check_complete.py | head -n 3
for s in fig_teaser fig_qual fig_supp_data fig_samples_grid fig_design; do
  echo "running figsrc/$s.py (figures; some need Hindi/Bengali system fonts)"
  python3 figsrc/$s.py > /dev/null || echo "  skipped: figsrc/$s.py failed (usually missing fonts); tables and numbers are not affected"
done
echo "done: tables/ (incl. numbers.tex) were regenerated; figures/ where the fonts were available"
echo "note: panels that show real face images are grey in this archive, and the qualitative sample figures are skipped (see README.md)"
