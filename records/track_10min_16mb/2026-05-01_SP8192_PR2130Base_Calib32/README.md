# Record candidate: PR #2130 base + Calib32 Token-only n-gram + AsymLogit Stack

This local record is a single-knob reproduction candidate on top of the current worktree's PR #2130 `SUBMISSION_FINAL` files.

## Main change

Only GPTQ Hessian calibration depth is changed:

- `GPTQ_CALIBRATION_BATCHES=32`

PR #2130 used `GPTQ_CALIBRATION_BATCHES=16` in the reproduction command. This variant doubles the calibration batches to reduce GPTQ quantization error while keeping the rest of the stack inherited from PR #2130.

## Inherited PR #2130 stack

| Component | Setting |
|-----------|---------|
| Tokenizer/data | SP8192 CaseOps lossless caps with byte sidecar accounting |
| Gates | BOS-fixed SmearGate, SparseAttnGate |
| Quantization | GPTQ int6 matrices, int7 embeddings, LQER asymmetric rank-4, TOP_K=3, GROUP=32 |
| Logits | AsymLogit Rescale (`softcap_pos`, `softcap_neg`) |
| Tilt | Token-only n-gram tilt, with within-word and word-start channels disabled |
| Compression | per-group |
| TTT | Score-first quantized phased LoRA TTT, K-off, O/MLP-on, one phase |

The copied `train_gpt.py` code path is intentionally equivalent to PR #2130. The Calib32 behavior is selected by the explicit environment variable in the reproduction command below.

## Reproduction

Same dependencies, data layout, and CaseOps tokenizer/shards as PR #2130 `SUBMISSION_FINAL`.

```bash
for SEED in 314 42 0; do
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
ASYM_LOGIT_RESCALE=1 \
NGRAM_TILT_ENABLED=1 \
NGRAM_HINT_PRECOMPUTE_OUTSIDE=0 \
TOKEN_ORDER=16 \
TOKEN_THRESHOLD=0.800 \
TOKEN_BOOST=2.625 \
WITHIN_TAU=99.0 WITHIN_BOOST=0.0 \
WORD_TAU=99.0 WORD_BOOST=0.0 \
AGREE_ADD_BOOST=0.0 \
DATA_DIR=./data CASEOPS_ENABLED=1 \
SMEAR_GATE_BOS_FIX=0 \
TTT_LORA_EMA_DECAY=0.0 TTT_UPDATE_EVERY=1 \
PHASED_TTT_PREFIX_DOCS=2500 PHASED_TTT_NUM_PHASES=1 \
EVAL_SEQ_LEN=2560 TTT_EVAL_SEQ_LEN=2560 \
COMPRESSOR=pergroup \
MATRIX_CLIP_SIGMAS=12.85 ATTN_CLIP_SIGMAS=13.0 MLP_CLIP_SIGMAS=11.5 \
EMBED_BITS=7 EMBED_CLIP_SIGMAS=14.0 \
MATRIX_LR=0.028 MIN_LR=0.1 WARMDOWN_FRAC=0.85 BETA2=0.99 \
FUSED_CE_ENABLED=1 \
SPARSE_ATTN_GATE_ENABLED=1 SPARSE_ATTN_GATE_SCALE=0.5 \
SMEAR_GATE_ENABLED=1 GATE_WINDOW=12 \
LQER_ENABLED=1 LQER_RANK=4 LQER_TOP_K=3 LQER_FACTOR_BITS=4 \
LQER_ASYM_ENABLED=1 LQER_ASYM_GROUP=32 \
TTT_WARM_START_A=1 TTT_LORA_RANK=80 \
TTT_BETA2=0.99 TTT_WEIGHT_DECAY=2.0 \
TTT_LORA_LR=8e-5 \
GPTQ_RESERVE_SECONDS=0.5 GPTQ_CALIBRATION_BATCHES=32 \
TTT_K_LORA=0 TTT_O_LORA=1 TTT_MLP_LORA=1 \
EMA_DECAY=0.9965 \
SEED=$SEED \
torchrun --standalone --nproc_per_node=8 train_gpt.py
done
```

## Included files

- `train_gpt.py` - PR #2130 training/eval script, unchanged in code path
- `submission.json` - structured metadata for this Calib32 variant
- `README.md` - this document
- `prepare_caseops_data.py` - CaseOps preparation helper
- `lossless_caps.py` - reversible CaseOps transform
- `tokenizers/fineweb_8192_bpe_lossless_caps_caseops_v1_reserved.model` - SP8192 CaseOps tokenizer
- `online_ngram_tilt.py` - token-only n-gram tilt wrapper
- `online_ngram_state.c` - causal token n-gram state machine

Training logs are intentionally not copied into this record.
