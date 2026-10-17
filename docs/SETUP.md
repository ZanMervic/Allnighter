# Environment and GPU setup

Use Python **3.12** in an isolated environment. Run commands from the cloned repository root. Do not copy an environment between machines. The application supports native Windows and Linux; the CPU FAISS wheel works in the tested Windows environment, so WSL2 is optional, not a prerequisite. CUDA execution still needs verification on the recipient's GPU.

## Windows

Create a venv using your installed Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Activation is optional. Use `.\.venv\Scripts\python.exe` wherever the examples below use `python` if you have not activated the environment. This avoids changing PowerShell execution policy. If `py` is unavailable, invoke your Python 3.12 executable directly with `-m venv .venv`.

## Linux or an already configured WSL2 distribution

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows and WSL2 environments are separate. Use a Linux venv for Linux commands. WSL2 needs a working NVIDIA GPU passthrough setup; verify it rather than assuming that a GPU visible to Windows is available inside WSL. Installing WSL, drivers or system packages is an administrator/machine-owner task, not an automatic project setup step.

## Conda alternative

```text
conda create --prefix ./.conda-env python=3.12 pip -y
conda activate ./.conda-env
```

The original development machine already has a project-local `.conda-env`. All upgrade checks there use that environment; it is ignored by Git.

## Install the PyTorch platform build first

For a CUDA-capable NVIDIA machine with a compatible driver, the pinned CUDA 13.0 wheels are:

```text
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[dev]"
python -m pip check
python -m bestseller doctor
```

The CUDA wheel versions above were verified as available from the official package index. Their GPU execution was **not** tested on the original CPU-only PC. Check the [official PyTorch selector](https://pytorch.org/get-started/locally/) and your driver compatibility before installation. Do not substitute the CUDA 12.8 index while keeping these pins: that index does not provide this pinned PyTorch release. If your driver cannot support this build, have the machine owner choose a compatible tested environment and rerun the technical smoke; do not silently change versions or install drivers.

For CPU-only tests, install the pinned ordinary PyTorch/torchvision wheels, then the project:

```text
python -m pip install torch==2.14.1 torchvision==0.29.1
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -q
```

The project pins the application stack, including Transformers, Sentence Transformers, PEFT, Accelerate, FAISS and scientific libraries. CUDA wheel build suffixes may differ from CPU wheels. Preserve `pip freeze` and doctor output for each real experiment; pinned versions alone do not guarantee identical floating-point results across devices.

## Verify the GPU and precision

```text
python -c "import torch; print(torch.__version__); print('CUDA runtime:',torch.version.cuda); print('CUDA available:',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('BF16:',torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
python -m bestseller doctor --preset 2h
```

Doctor reports CUDA-visible GPU name, total/free VRAM, software versions, memory/disk resources, dataset paths, estimated weight memory and workload. Actual trainable counts and target-module attachment are checked when the model loads. Weight-memory estimates exclude activations and optimizer states.

EmbeddingGemma uses BF16 on supported CUDA hardware and FP32 otherwise. **FP16 is forbidden.** A CPU PyTorch wheel cannot use the GPU even if Windows lists an NVIDIA card. Longer presets fail early when CUDA is unavailable unless CPU execution is explicitly requested; that override is for deliberate experiments, not a remedy for a broken GPU environment.

## Dataset and models

Place the owner's `archive.zip` at the repository root, or pass a ZIP/CSV path with `--data` / `BESTSELLER_DATA`. See [DATA.md](DATA.md) for identity, columns and split reuse. Do not download a second copy when the original is available.

The pinned public `google/embeddinggemma-2` checkpoint downloads automatically on the first model load and is cached locally under `artifacts/models`. No remote inference endpoint is used. The model is loaded with vision/audio encoders disabled. Torchvision is still required by the processor even in text-only mode.

No Hugging Face token or write access is required for the currently pinned public checkpoint. If access policy changes, follow the official model page rather than embedding a token in source/configuration. Never commit tokens or `.env` files. Offline use requires a previously populated, compatible cache and `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` in the process environment.

## First technical run

```text
python -m bestseller run --preset smoke
```

This uses synthetic titles to test actual pretrained loading, LoRA attachment, updates, checkpoint reload, adapted re-embedding, FAISS and matched held-out metric plumbing. It is a technical test with meaningless business metrics. It can run on CPU. Read [GPU_UPGRADE_STATUS.md](GPU_UPGRADE_STATUS.md) for the commands and hardware actually tested; GPU throughput or VRAM measurements must not be inferred from a CPU run.

## Troubleshooting

- **CUDA unavailable:** verify interpreter, PyTorch build and driver. Do not run a long CPU fallback by accident. A CUDA toolkit install alone does not change a CPU wheel into a CUDA wheel.
- **Out of memory:** use a new configuration with a smaller microbatch/sequence length or enable gradient checkpointing. Increase accumulation to retain effective batch size if appropriate. Do this before the final test. Do not switch to FP16 or a different encoder silently.
- **NaN/Inf:** stop the run and inspect precision, inputs, losses and gradients. Invalid embeddings and gradients are explicit errors, not acceptable missing rows.
- **Tokenizer/processor import errors:** verify the pinned stack and matching torchvision. Do not solve them by arbitrary upgrades inside an existing run.
- **Cache mismatch:** use a fresh run/cache when adapter content or inference configuration changes. Never edit a cache fingerprint or completion counter to force reuse.
- **Resume mismatch:** use the saved run configuration and unchanged dataset/splits. Start a new run for a different experiment.
- **Slow preparation:** family grouping is CPU/disk work across the full catalog. A GPU does not accelerate this step. Keep prepared manifests and reuse them.
