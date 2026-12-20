# Shared cluster paths for benchmark launchers.
ECG_DIR=/p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files
W2V_CHECKPOINT=/p01/whan/ecg_agent/ECG-Agent-Play/outputs/2026-10-30/14-45-06/checkpoints/checkpoint_best.pt
ECG_FOUNDER_1_CHECKPOINT=/p01/whan/eko/1_lead_ECGFounder.pth
ECG_FOUNDER_12_CHECKPOINT=/p01/whan/eko/12_lead_ECGFounder.pth
RUNET_CHECKPOINT=/p01/whan/ECG-Delineation/semi-seg-ecg/exps/resnet18/mean_teacher_boundary_unet/ludb/1over2/best-MeanIoU.pth

run_leads() {
  local run_name=$1 classifier=$2
  shift 2
  local lead checkpoint status=0
  local -a tools

  for lead in 12-lead single-lead-I single-lead-II; do
    case "$classifier" in
      w2v) tools=(--classifier w2v --classifier-checkpoint "$W2V_CHECKPOINT") ;;
      ecg_founder)
        checkpoint=$ECG_FOUNDER_1_CHECKPOINT
        if [[ $lead == 12-lead ]]; then checkpoint=$ECG_FOUNDER_12_CHECKPOINT; fi
        tools=(--classifier ecg_founder --classifier-checkpoint "$checkpoint")
        ;;
      none) tools=(--tools) ;;
      *) echo "Unknown classifier: $classifier" >&2; return 2 ;;
    esac

    # A failed dialogue returns 1. Finish the other lead sets before reporting it.
    echo "Generating $run_name / $lead"
    uv run python -m benchmarks.ecg_mtd.run \
      --config "benchmarks/ecg_mtd/experiments/$lead.json" \
      --ecg-dir "$ECG_DIR" \
      --output "benchmark-results/ecg_mtd/$lead/$run_name/responses.jsonl" \
      "${tools[@]}" "$@" || status=$?
    if (( status > 1 )); then return "$status"; fi
  done
  return "$status"
}
