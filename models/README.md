# models/

Binary model weights loaded at runtime. Not meant to be edited by hand.

| File | Used by | Env var |
|---|---|---|
| `drug_detector_yolo.pt` | `App/services/DrugNameExtraction` (YOLO drug-package detector) | `YOLO_WEIGHTS` |
| `ddi_mrgnn.pt` *(not included — see below)* | `App/ML/ai_models/DDI` (MR-GNN drug-drug interaction model) | `DDI_CHECKPOINT_PATH` |

## Adding the DDI checkpoint

The MR-GNN checkpoint isn't checked in (it's produced by a separate training
run, not part of this repo). Drop your trained checkpoint here as
`ddi_mrgnn.pt`, or point `DDI_CHECKPOINT_PATH` at wherever you keep it.

Until a checkpoint is present, `ContradictionService` still starts up fine —
`/api/v1/contradictions/check` just returns `503 Model Unavailable` instead
of crashing the whole app (see `App/ML/ai_models/DDI/ddi_factory.py`).

Expected checkpoint format:

```python
{
    "epoch": int,
    "model": state_dict,       # MRGNN state_dict
    "optimizer": state_dict,   # optional
    "scheduler": state_dict,   # optional
    "valid_auc": float,
}
```

## A note on Git and large binaries

Both files here are binary blobs that don't diff well in Git. If this repo
grows more model files, consider moving to
[Git LFS](https://git-lfs.com/) so clones stay fast.
