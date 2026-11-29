# NOVA.md

**TranSVoice (fork of facebookresearch/svoice): PyTorch 2-speaker speech separation where the dual-path separator uses gated intra/inter transformers instead of Bi-LSTMs; driven entirely by Hydra configs from one entry point, `train.py`. Research code — one author, no tests, no CI, no packaging.**

## Commands

| Task | Command |
|------|---------|
| Install | `pip install -r requirements.txt` (torch comes from the cu118 index; a CPU-only machine gets `torch+cpu`) |
| Model smoke test | `python -c "import torch; from transvoice.models.Transwave import TranSWave; m=TranSWave(N=16,L=8,H=16,R=1,C=2,sr=8000,segment=1,input_normalize=False,nheads=4,dropout=0.0); print([tuple(t.shape) for t in m(torch.randn(2,8000))])"` → `[(2, 2, 8000)]` (verified)
| Forward+backward demo | `python -m transvoice.models.main` — builds a model, runs MSE + backward on 2×32000 samples (verified) |
| Train (debug recipe) | `python train.py dset=debug epochs=1 device=cpu num_workers=0` — regenerate the debug manifests first (remaining issue 1) |
| Train (full data) | `python train.py dset=mydataset epochs=20 lr=1e-3 use_train_subset=true train_subset_size=500` — needs the WSJ0-2mix wavs present; the checked-in mydataset manifests point at another machine |
| Evaluate | `python -m transvoice.evaluate outputs/exp_xxx/checkpoint.th egs/mydataset/tt --device cpu --sample_rate 8000` — add `--pesq` for PESQ/STOI (off by default: one subprocess per utterance); `--val_subset_size N` limits the run |
| Component self-test | `python -m transvoice.models.components.InterIntraTransformer` — prints 14 ad-hoc checks and catches every exception (exit code always 0). One check, `test_relative_positioning_benefits`, fails on HEAD and after the fixes: it asserts that shifting the input changes the output, but relative PE is shift-invariant by construction — treat it as a broken assertion, not a regression |
| Separate audio | `python -m transvoice.separate outputs/exp_xxx/checkpoint.th exp/result --mix_json egs/mydataset/tt/mix.json --device cpu` |
| Regenerate data manifests | `python -m transvoice.data.audio dataset/debug/mix > egs/debug/tr/mix.json` (same for `s1`,`s2`, and each split) |
| Data sanity check | `python egs/check_json_size.py` |
| Syntax gate | `python -m compileall -q transvoice train.py` (imports nothing; catches syntax/typos only) |

There is no test suite, no linter config (`ruff` is in requirements but unconfigured) and no CI. Verification = the smoke test plus the shortest training/eval run you can afford.

## Architecture

- Single entry point: `train.py` with `@hydra.main(config_path="conf", config_name="trans_config.yaml")`. Overrides on the CLI (`dset=mydataset epochs=5`) build the run dir `outputs/exp_<overrides>/`, checkpoint `${hydra:run.dir}/checkpoint.th`, log `logs/trainer_<overrides>.log`, TensorBoard `runs/`.
- `conf/config.yaml` is a stale near-duplicate of `conf/trans_config.yaml`. **Edit `trans_config.yaml`** — that is the file `train.py` loads.
- Model: `transvoice/models/Transwave.py:TranSWave` = `Encoder` (AudioEncoder.py) → `Separator` → `Decoder`. `Separator` chunks the latent with `segment_size = int(sqrt(2*sr*segment/(L/2)))` and `DualPath` runs `R` layers of (intra-row + inter-chunk) `GatedDualTransformerBlock` (relative positional encoding, `max_len=512`) then a 1×1 conv to `C` speakers. `TranSWave.forward` returns **one tensor `(R, B, C, T)`** (`torch.stack` of the per-layer outputs at Transwave.py:88). `DualPath` emits every layer only when `model.training`, so eval returns `(1, B, C, T)`; `solver._compute_loss` iterates dim 0 (deep supervision) and eval/solver use `[-1]`.
- Hard constraint: `GatedDualTransformerBlock` asserts `input_size % nheads == 0` (input_size = `N`); `trans_config.yaml` runs `N: 64, nheads: 4`.
- `swave.H` is the **transformer FFN width**, not a generic hidden size: it is passed as `ff_dims` to `TransformerBlock` and as the width of the block's own `ffn`. Keep it near `4*N` — with `H == N` both feed-forwards collapse to 1× and the stack is mostly attention. `DualPath` builds `BLOCK_LAYERS = 2` transformer layers per block, so depth is `2*R*BLOCK_LAYERS`.
- `TranSWave.forward` applies a **latent mixture-consistency projection** for `C > 1` (Transwave.py:80-84): the decoder is linear, so scaling the latents so they sum to `Encoder(mixture)` makes the sources sum back to the mixture exactly. It is unconditional (no config flag) and skipped when `C == 1`.
- The relative positional table is `max_len=512` and now logs one warning per encoding when a sequence is longer (silent clamping before). At `L=8` that ceiling is ~16 s of audio per file, which whole-file `Validset` evaluation can reach.
- Config→model plumbing is manual: only `model: swave` is accepted; `train.py` copies the whole `swave:` dict into `TranSWave(**kwargs)` plus `sr`/`segment`. A new hyperparameter needs a key in `conf/trans_config.yaml` **and** a matching parameter name in `TranSWave.__init__` (no schema validation, wrong keys fail at runtime).
- Checkpoints are dicts (`model`, `optimizer`, history) built by `transvoice/scripts/utils.py:serialize_model`; `evaluate`/`separate` load them with `torch.load(..., weights_only=False)`. Keep those keys stable.
- Data = JSON manifests of `[path, length]` pairs. `Trainset` reads `mix.json` plus every file matching `s[0-9].json` in the same dir. Paths are used **verbatim** by `torchaudio.load`, so they must be absolute or valid relative to the CWD — not relative to the manifest.
- DDP exists (`transvoice/executor.py:start_ddp_workers` + `distrib.py`, `ddp: true`); the default single-process path is what everything else assumes.

## Remaining issues and environment facts

1. **Data**: checked-in manifests are unusable here. `egs/mydataset/{tr,cv,tt}/*.json` hold absolute `D:\Personal Projects\Speech\SVoice\...` paths (11139 / 2772 / 571 entries); `egs/debug/tr/*.json` hold relative `debug/mix/...` paths that only resolve from a CWD containing a `debug/` dir. Only `dataset/debug/{mix,s1,s2}` (8 utterances) exists. Regenerate with `python -m transvoice.data.audio <dir>` — it writes absolute paths via `os.path.abspath`.
2. **Device**: `trans_config.yaml` still defaults to `device: cuda` (this machine's torch is CPU-only, `torch.cuda.is_available() == False`), so always pass `device=cpu`; `solver` guards its `torch.cuda.*` calls with `is_available()` and there is **no** AMP/GradScaler any more.
3. **Interpreter**: the shell's default Python is a 3.13 conda base without hydra, omegaconf, librosa, pesq, pystoi, einops or tensorboard; the committed `.pyc` are 3.12. Install `requirements.txt` before trusting any `train.py`/`evaluate` run — the model smoke test only needs torch + einops.
4. **Checkpoint fragility**: `serialize_model` pickles `model.__class__` plus `_init_args_kwargs`, and `solver._serialize` also stores the OmegaConf node. Renaming/moving a model class or dropping a `swave:` key invalidates every saved checkpoint (loading needs the repo importable and omegaconf installed).
5. **Dead / experimental code**: `transvoice/models/components/Temp.py` (unused duplicate of InterIntraTransformer), `transvoice/evaluate_auto_select.py` (no caller, half-implemented `pair_wise`), `scripts/make_dataset.py` + `transvoice/augmentations/make_dataset.py` (both import `nprirgen`, which is not installed), and `conf/config.yaml` (stale duplicate of `trans_config.yaml`). Do not "fix" them by wiring them in.

## Code Conventions

- This is a fork: keep the existing `# Copyright (c) Facebook, Inc. and its affiliates.` headers untouched; do not add new license headers.
- No `transvoice/__init__.py` — it is a namespace package. Import absolutely (`from transvoice.models.components.Separator import Separator`) from the repo root, or relatively (`from .data.data import Validset`) inside the package. Never add packaging metadata or an `__init__.py` just for tidiness.
- Keep heavy imports inside functions in `train.py` (torch, model, solver) the way `run()` does; module-level imports there are limited to `hydra`, logging and tensorboard.
- Model component files are CamelCase (`AudioEncoder.py`, `DualPath_Transformer.py`, `Separator.py`) while classes/functions are normal Python style. Adding a component means a new file in `transvoice/models/components/` wired through `Separator`/`DualPath`, not a new top-level model file.
- Config keys are snake_case and must mirror the `nn.Module` constructor kwarg names (`num_spk`, `input_normalize`, `segment_size`).
- No type annotations and almost no docstrings; the style is long explanatory inline comments and formatted with ruff's default line length. Follow it rather than introducing typing/DI/pytest scaffolding.
- Log with `logger = logging.getLogger(__name__)` and `logger.info(...)`; never `print()` outside the small `egs/*.py` helper scripts.
- Do not delete the committed `.pyc` files or add a `.gitignore` that untracks existing artifacts unless asked.

## Development Workflow

- Model/component change → run the smoke one-liner first (it exercises encoder → separator → decoder on CPU in seconds), then `python train.py dset=debug epochs=1 device=cpu num_workers=0` after regenerating the debug manifests.
- Hyperparameter change → edit `conf/trans_config.yaml` under `swave:`, keep `N % nheads == 0`, and re-run one debug epoch; the override string becomes the experiment directory name.
- Data/loader change → regenerate the manifests and confirm counts with `python egs/check_json_size.py`; mix/s1/s2 lengths must match.
- Evaluation change → `python -m transvoice.evaluate <checkpoint> <dir-with-jsons>`; SI-SNR (PIT) is always computed, PESQ/STOI only with `--pesq`. Results print as JSON to stdout, and `solver._evaluate_if_needed` uses the same function every `eval_every` epochs.
- Single failing case: there is no test runner, so reproduce with a one-utterance directory (copy one file into a scratch `mix/s1/s2` set and regenerate manifests) rather than inventing a test framework.

## Task Context

- For a bug, ask for the exact command and the full traceback, and check the remaining-issues list above first — a plausible-looking fix for a stale manifest is wasted work.
- For style-sensitive changes, `transvoice/solver.py` (class decomposition + logging) and `transvoice/models/components/Separator.py` (nn.Module + tensor plumbing) are the best in-repo examples.
- For a design decision, supply the constraint that matters: `sample_rate` (8000), `segment`/L (chunk-length derivation), speaker count `C`, and checkpoint compatibility (`model`/`optimizer` keys) — changing any of them breaks existing checkpoints and existing manifests.
- Ask for the intended dataset layout (WSJ0-2mix `wav8k/min|max/{tr,cv,tt}/{mix,s1,s2}`) when data work is involved; nothing in the repo verifies it.

## Definition of Done

- Run the model smoke one-liner and, for pipeline changes, at least one debug epoch; report the exact command and its exit status. Say plainly when a run was impossible (no GPU, deps missing) instead of claiming success.
- Add any new third-party import to `requirements.txt` (unpinned entries are fine for pure-Python deps; keep the torch/torchaudio index line).
- Keep `conf/trans_config.yaml` keys and checkpoint keys backwards compatible, or state which saved checkpoints stop loading.
- Leave generated artifacts (`outputs/`, `runs/`, `logs/`, `*.th`) out of the diff and mention anything still unverified.

## Guardrails

- **NEVER** run `json_gen.sh` for local work — it hardcodes the WSJ0-2mix `dataset/2speakers/wav8k/max/...` layout, which does not exist here; call `python -m transvoice.data.audio <dir>` on the data you actually have.
- **NEVER** hand-edit `egs/**/*.json` manifests — regenerate them with `python -m transvoice.data.audio`; they are thousands of absolute paths from another machine.
- **NEVER** edit `transvoice/augmentations/tools/nprirgen/`, `tools/nprirgen/` or `scripts/tools/nprirgen/` — three vendored copies of the third-party RIR generator (`scripts/make_dataset.py` imports it for augmentation).
- **NEVER** delete or rewrite the committed `.pyc` files, `runs/`, `logs/` or `egs/debug` — there is no `.gitignore`; they are tracked and part of the recorded experiment history.
- **NEVER** change `sample_rate` — manifest lengths are sample counts recorded at that rate. `segment` and `L` only change the chunk geometry (`segment_size = sqrt(2*sr*segment/(L/2))`), but re-check the resulting chunk length in ms and the 512-position relative-PE ceiling before committing.
- **NEVER** commit `*.th`, `outputs/`, `runs/`, `dataset/**/*.wav` or anything under `logs/`.

## Key Files

| File | Purpose |
|------|---------|
| `train.py` | Only entry point: Hydra main, model/data/optimizer wiring, DDP launcher |
| `conf/trans_config.yaml` | Live experiment config (model hyperparameters, logging, checkpoint paths) |
| `transvoice/models/Transwave.py` | `TranSWave` assembly: encoder → separator → decoder, returns per-layer outputs |
| `transvoice/models/components/DualPath_Transformer.py` | Dual-path transformer stack (the paper's contribution) |
| `transvoice/models/components/Separator.py` | Chunking/overlap-add plumbing between the latent and DualPath |
| `transvoice/solver.py` | Train/validate loop, checkpointing, TensorBoard metrics |
| `transvoice/data/data.py` | `Trainset`/`Validset`/`EvalDataLoader` over the JSON manifests |
| `transvoice/scripts/utils.py` | Model (de)serialization, logging helpers, SISNR/overlap-add utilities |
