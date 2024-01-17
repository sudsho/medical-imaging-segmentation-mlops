# Triton model repository

```
model_repository/
├── lung_seg_ts/             # TorchScript backend
│   └── 1/model.pt
│   └── config.pbtxt
├── lung_seg_onnx/           # ONNXRuntime backend (TensorRT FP16 acc)
│   └── 1/model.onnx
│   └── config.pbtxt
├── preprocess/              # python backend, HU window + scale
│   └── 1/model.py
│   └── config.pbtxt
├── postprocess/             # python backend, argmax -> uint8 mask
│   └── 1/model.py
│   └── config.pbtxt
└── lung_seg_ensemble/       # ensemble: pre -> ts -> post
    └── config.pbtxt
```

## Run

```bash
docker compose up -d triton
curl -s localhost:8000/v2/health/ready    # 200 OK when warm
curl -s localhost:8000/v2/models           # list
```

## Notes

- The `1/` subdir is the model version; bump to `2/` for new exports without disrupting traffic.
- ONNX path optionally uses TensorRT FP16 via `optimization { execution_accelerators ... }`.
- The ensemble fans out to preprocess (CPU python) -> TS (GPU) -> postprocess (CPU python).
- `dynamic_batching` lets Triton coalesce concurrent requests on the GPU.
