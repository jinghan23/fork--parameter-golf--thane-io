# LongCtx No-Q/V QK5.25 on PR #1945 V21

Local rank3 reproduction variant based only on this worktree's PR #1945 V21 files.

Source copied from:

`records/track_10min_16mb/2026-04-30_V19_PR1908_AsymLogit_WD2/`

Training, quantization, and compression remain on the PR #1945 V21 stack. This variant only changes the requested constants:

- `EVAL_SEQ_LEN=2560`
- `TTT_EVAL_SEQ_LEN=2560`
- `TTT_Q_LORA=0`
- `TTT_V_LORA=0`
- `TTT_K_LORA=1`
- `TTT_O_LORA=1`
- `TTT_MLP_LORA=1`
- `TTT_LOCAL_LR_MULT=0.75`
- `QK_GAIN_INIT=5.25`

## Reproduction

```bash
cd /workspace/parameter-golf/records/track_10min_16mb/2026-04-30_LongCtx_NoQV_QK525_on_1945_1.0586
bash run_longctx_noqv_qk525_3seeds.sh
```

Single-seed scout:

```bash
cd /workspace/parameter-golf/records/track_10min_16mb/2026-04-30_LongCtx_NoQV_QK525_on_1945_1.0586
bash run_longctx_noqv_qk525_scout.sh
```

The copied directory intentionally omits training logs.
