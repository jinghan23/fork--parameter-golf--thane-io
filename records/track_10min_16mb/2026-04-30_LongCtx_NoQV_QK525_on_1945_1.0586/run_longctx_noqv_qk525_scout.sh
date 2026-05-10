#!/bin/bash
# LongCtx No-Q/V QK5.25 scout on PR #1945 V21 stack.
set -e

cd /workspace/parameter-golf/records/track_10min_16mb/2026-04-30_LongCtx_NoQV_QK525_on_1945_1.0586/

echo "===================================================="
echo "  LongCtx No-Q/V QK5.25 scout on PR #1945 V21"
echo "  Seed 42 + FORCE_STOP_STEP=4945  Start: $(date)"
echo "===================================================="

# PR #1945 V21 stack plus constant-level LongCtx/No-QV/QK5.25 changes.
ENV_VARS="DATA_DIR=/workspace/caseops_data/datasets/ \
  DATA_PATH=/workspace/caseops_data/datasets/datasets/fineweb10B_sp8192_lossless_caps_caseops_v1_reserved \
  TOKENIZER_PATH=/workspace/caseops_data/datasets/tokenizers/fineweb_8192_bpe_lossless_caps_caseops_v1_reserved.model \
  CASEOPS_ENABLED=1 \
  VOCAB_SIZE=8192 \
  EVAL_SEQ_LEN=2560 \
  TTT_EVAL_SEQ_LEN=2560 \
  ITERATIONS=20000 \
  MAX_WALLCLOCK_SECONDS=600 \
  WARMUP_STEPS=20 \
  WARMDOWN_FRAC=0.85 \
  BETA2=0.99 \
  GRAD_CLIP_NORM=0.3 \
  MIN_LR=0.1 \
  MATRIX_LR=0.026 \
  GLOBAL_TTT_MOMENTUM=0.9 \
  SPARSE_ATTN_GATE_ENABLED=1 \
  SPARSE_ATTN_GATE_SCALE=0.5 \
  SMEAR_GATE_ENABLED=1 \
  GATE_WINDOW=12 \
  GATED_ATTN_QUANT_GATE=1 \
  FUSED_CE_ENABLED=1 \
  EMBED_BITS=7 \
  MLP_CLIP_SIGMAS=11.5 \
  ATTN_CLIP_SIGMAS=13.0 \
  EMBED_CLIP_SIGMAS=14.0 \
  GPTQ_RESERVE_SECONDS=0.5 \
  GPTQ_CALIBRATION_BATCHES=16 \
  COMPRESSOR=pergroup \
  LQER_ENABLED=1 \
  LQER_ASYM_ENABLED=1 \
  LQER_RANK=4 \
  LQER_FACTOR_BITS=4 \
  LQER_ASYM_GROUP=64 \
  LQER_TOP_K=3 \
  AWQ_LITE_ENABLED=1 \
  AWQ_LITE_BITS=8 \
  AWQ_LITE_GROUP_TOP_K=1 \
  AWQ_LITE_GROUP_SIZE=64 \
  PHASED_TTT_ENABLED=1 \
  PHASED_TTT_PREFIX_DOCS=2500 \
  PHASED_TTT_NUM_PHASES=3 \
  TTT_Q_LORA=0 \
  TTT_V_LORA=0 \
  TTT_K_LORA=1 \
  TTT_O_LORA=1 \
  TTT_MLP_LORA=1 \
  TTT_LOCAL_LR_MULT=0.75 \
  TTT_CHUNK_SIZE=48 \
  TTT_BETA2=0.99 \
  TTT_WEIGHT_DECAY=0.5 \
  TTT_LORA_RANK=80 \
  MUON_BACKEND_STEPS=5 \
  NCCL_NET=Socket \
  VAL_LOSS_EVERY=0 \
  ASYM_LOGIT_RESCALE=1 \
  QK_GAIN_INIT=5.25 \
  FORCE_STOP_STEP=4945"

env SEED=42 $ENV_VARS \
  torchrun --standalone --nproc_per_node=8 train_gpt.py \
  > /workspace/scout_longctx_noqv_qk525_seed42.log 2>&1

cp final_model.int6.ptz /workspace/longctx_noqv_qk525_seed42_model.int6.ptz 2>/dev/null || true
cp /workspace/scout_longctx_noqv_qk525_seed42.log /workspace/longctx_noqv_qk525_seed42_FULL.log 2>/dev/null || true

echo ""
echo "===================================================="
echo "  LongCtx No-Q/V QK5.25 scout DONE  $(date)"
echo "===================================================="
grep -E "stopping_early|train_time|quantized_ttt_phased|val_bpb|total_eval_time|Total submission|smear_gate_enabled|sparse_attn_gate_enabled|num_phases|compressor" /workspace/scout_longctx_noqv_qk525_seed42.log | tail -20
echo ""
echo "DECISION RULE:"
echo "  PR #1908 reported 3-seed mean: 1.06081"
echo "  community merge floor:         0.0006 BPB"
echo "  win threshold:                 < 1.06021"
echo "  artifact cap:                  < 16,000,000 bytes"
echo ""
echo "  if quantized_ttt_phased < 1.058 AND artifact < 16M -> CLEAR WIN, run 3-seed"
echo "  if quantized_ttt_phased 1.058-1.060 -> WIN, run 3-seed"
echo "  if artifact > 16M -> SIZE FAIL (debug compressor)"
echo "  if quantized_ttt_phased > 1.062 -> abandon"
