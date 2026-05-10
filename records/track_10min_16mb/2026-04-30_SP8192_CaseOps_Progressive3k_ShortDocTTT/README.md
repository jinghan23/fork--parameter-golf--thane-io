# Local implementation: SP8192 CaseOps Progressive3k ShortDocTTT

Implementation-only reproduction worker output on the PR #1953 worktree. This starts from `2026-04-30_LongCtx_NoQV_QK525_on_1945_1.0586` and evolves it toward the requested rank2 behavior without inspecting PR #2014.

## Implemented behavior

- Generic progressive train context via `TRAIN_SEQ_SCHEDULE`, for example `1024@0.35,2048@0.70,3072@1.0`.
- `TRAIN_SEQ_SCHEDULE_MODE=wallclock|step`.
- Validation that every scheduled seq length divides the local microbatch and that `TRAIN_SEQ_LEN` equals the schedule maximum.
- Shape warmup controls: `SEQ_CHANGE_WARMUP_STEPS`, `COMPILE_SHAPE_WARMUP`, `COMPILE_SHAPE_WARMUP_ITERS`, `COMPILE_SHAPE_WARMUP_LOOP_MODES=auto|inactive|active|both`.
- Short-doc score-first TTT controls: `TTT_SHORT_DOC_LEN`, `TTT_SHORT_LORA_ENABLED`, `TTT_SHORT_LORA_RANK`, `TTT_SHORT_LORA_LR`, `TTT_SHORT_WEIGHT_DECAY`, `TTT_SHORT_BETA2`, `TTT_SHORT_SCORE_FIRST_ENABLED`, `TTT_SHORT_CHUNK_SIZE`, `TTT_SHORT_SCORE_FIRST_STEPS`, `TTT_TRAIN_MIN_DOC_LEN`, `TTT_TRAIN_MAX_DOC_LEN`, `TTT_WARM_START_MEAN_ENABLED`, `TTT_WARM_START_MEAN_DOC_LEN`.
- TTT eval loop parses `TTT_SHORT_SCORE_FIRST_STEPS`, chooses short-doc chunk sizes with `_score_first_chunk_for_doc`, filters local-train docs only with `TTT_TRAIN_MIN_DOC_LEN/MAX_DOC_LEN`, can use a separate reusable short LoRA/optimizer, logs `sr`, `sf`, `tr`, `wt`, and only queues scored allowed docs for phased global TTT.
- TTT compile warmup includes configured short chunk sizes.

The script keeps generic defaults: `TRAIN_SEQ_LEN`, `EVAL_SEQ_LEN`, and `TTT_EVAL_SEQ_LEN` default to 2048; `TTT_MASK` defaults empty; `TTT_LOCAL_LR_MULT` defaults 1.0. The 3k/no_qv/LR0.75 behavior is selected by repro env.

## Reproduction command

```bash
SEED=42 \
DATA_PATH=./data/datasets/fineweb10B_sp8192_lossless_caps_caseops_v1_reserved \
TOKENIZER_PATH=./data/tokenizers/fineweb_8192_bpe_lossless_caps_caseops_v1_reserved.model \
CASEOPS_ENABLED=1 \
VOCAB_SIZE=8192 \
ITERATIONS=20000 \
MAX_WALLCLOCK_SECONDS=600 \
TRAIN_SEQ_LEN=3072 \
TRAIN_SEQ_SCHEDULE=1024@0.35,2048@0.70,3072@1.0 \
TRAIN_SEQ_SCHEDULE_MODE=wallclock \
SEQ_CHANGE_WARMUP_STEPS=1 \
COMPILE_SHAPE_WARMUP=1 \
COMPILE_SHAPE_WARMUP_ITERS=1 \
COMPILE_SHAPE_WARMUP_LOOP_MODES=both \
EVAL_SEQ_LEN=3072 \
TTT_EVAL_SEQ_LEN=3072 \
TTT_ENABLED=1 \
PHASED_TTT_ENABLED=1 \
PHASED_TTT_NUM_PHASES=3 \
PHASED_TTT_PREFIX_DOCS=2500 \
TTT_LORA_RANK=80 \
TTT_MASK=no_qv \
TTT_Q_LORA=0 \
TTT_V_LORA=0 \
TTT_LOCAL_LR_MULT=0.75 \
TTT_SHORT_DOC_LEN=512 \
TTT_SHORT_SCORE_FIRST_ENABLED=1 \
TTT_SHORT_CHUNK_SIZE=24 \
TTT_SHORT_SCORE_FIRST_STEPS=256:16,512:24 \
TTT_SHORT_LORA_ENABLED=1 \
TTT_SHORT_LORA_RANK=40 \
TTT_SHORT_LORA_LR=0.000075 \
TTT_SHORT_WEIGHT_DECAY=2.0 \
TTT_SHORT_BETA2=0.999 \
TTT_TRAIN_MIN_DOC_LEN=0 \
TTT_TRAIN_MAX_DOC_LEN=0 \
TTT_WARM_START_MEAN_ENABLED=1 \
TTT_WARM_START_MEAN_DOC_LEN=512 \
QK_GAIN_INIT=5.25 \
MATRIX_LR=0.026 \
MIN_LR=0.1 \
EMBED_BITS=7 \
MATRIX_CLIP_SIGMAS=12.85 \
ATTN_CLIP_SIGMAS=13.0 \
MLP_CLIP_SIGMAS=11.5 \
EMBED_CLIP_SIGMAS=14.0 \
GRAD_CLIP_NORM=0.3 \
FUSED_CE_ENABLED=1 \
SMEAR_GATE_ENABLED=1 \
GATE_WINDOW=12 \
SPARSE_ATTN_GATE_ENABLED=1 \
LQER_ENABLED=1 \
LQER_RANK=4 \
LQER_TOP_K=3 \
LQER_GROUP_SIZE=64 \
LQER_ASYM_ENABLED=1 \
LQER_ASYM_GROUP=64 \
AWQ_LITE_ENABLED=1 \
ASYM_LOGIT_RESCALE=1 \
GPTQ_RESERVE_SECONDS=4.0 \
GPTQ_CALIBRATION_BATCHES=16 \
COMPRESSOR=pergroup \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

Repeat for `SEED=0` and `SEED=1234` for a full 3-seed record attempt.

## Lightweight validation

- `python -m py_compile records/track_10min_16mb/2026-04-30_SP8192_CaseOps_Progressive3k_ShortDocTTT/train_gpt.py`
- `python -m json.tool records/track_10min_16mb/2026-04-30_SP8192_CaseOps_Progressive3k_ShortDocTTT/submission.json`
- `rg` checks for `TRAIN_SEQ_SCHEDULE`, 3072 eval/TTT repro env, `TTT_MASK=no_qv`, `TTT_LOCAL_LR_MULT=0.75`, and the short-doc TTT env names.
