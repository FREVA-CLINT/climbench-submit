# climbench-submit

Public Python 3.11+ tools for submitting model predictions to ClimBench and exporting optional training metadata. This project does not depend on private climbench-core, xarray, NetCDF/Zarr libraries, W&B, or MLflow SDKs.

## Install

```bash
python -m pip install -e .
# Development
python -m pip install -e '.[test]'
```

The only direct runtime dependencies are Typer (prompts), HTTPX (authenticated uploads), PyYAML (metadata export), and Pydantic (the normalized metadata schema).

## Submit predictions

First register and verify your email address on the platform, then run:

```bash
export CLIMBENCH_PLATFORM_URL=https://climbench.example.org
climbench-submit
# Or select a server for one invocation:
climbench-submit --platform-url http://localhost:8000
```

The command logs in, lists active task versions, asks for model output and the same metadata as the web form, and asks you to confirm the upload, which also accepts the platform's Submission Terms (`/terms/`) and confirms that you have read its Privacy Notice (`/privacy/`). Pressing Enter cancels. Credentials and short-lived bearer tokens stay in memory. The URL option takes precedence over the environment variable; the development default is `http://localhost:8000`.

The email address and password are read from `CLIMBENCH_EMAIL` and `CLIMBENCH_PASSWORD` when set, and prompted otherwise. They cannot be put in the prefill file. Set the password without leaving it in the shell history:

```bash
export CLIMBENCH_EMAIL=you@example.org
read -rs CLIMBENCH_PASSWORD && export CLIMBENCH_PASSWORD
```

To avoid retyping the same metadata for every submission, pass a YAML file with any of the metadata answers. Prefilled values are printed instead of prompted; only the missing fields are asked:

```bash
climbench-submit --prefill my-method.yaml
```

```yaml
method_name: UNet-infill
method_type: ML model
developer_organization: Model Developers
repository: https://github.com/example/unet-infill
architecture: UNet
parameter_count: 12
```

Allowed fields are `method_name` (required), `method_type` (optional free text, e.g. `ML model`, `hybrid`, `physical model`, `statistical` or `baseline`), `method_description`, `authors` and `organization` (the submitter; both default to your platform account, and the CLI only asks whether to change them), `developer_organization` (the organization that developed the method, if different), `repository`, `commit`, `publication_doi`, `architecture`, `parameter_count`, `compute` (see below), `notes`, and `runtime_metadata` (path to the optional training/runtime YAML; use an absolute or `~/` path). The contact email is always your account's. Fields the platform no longer asks for (`team`, `contact`, `license`, `container_image`, `entrypoint`, `pretrained`, `run_command`, `leakage_confirmed`, `leakage_statement`) are ignored with a warning; other unknown fields are rejected. Credentials, the task, and prediction paths are always prompted.

### Compute resources (optional)

The optional `compute` block reports the hardware used, so that `climbench evaluate` can estimate the training and inference cost in A100-80GB-equivalent GPU-hours (shown in the platform's Table tab). `training` lists all stages needed to obtain the submitted model; `inference` the run that generated the submitted forecasts. Each stage needs `accelerator`, `num_accelerators` (≥ 1), `wall_clock_hours` (> 0) and `precision` (`fp32`, `tf32`, `bf16`, `fp16` or `fp8`; for mixed precision the 16-bit type); `label` is optional:

```yaml
compute:
  training:
    - {label: pretraining, accelerator: h100-sxm, num_accelerators: 16, wall_clock_hours: 48, precision: bf16}
    - {label: rollout fine-tuning, accelerator: a100-sxm-80gb, num_accelerators: 8, wall_clock_hours: 24, precision: bf16}
  inference:
    - {accelerator: a100-sxm-80gb, num_accelerators: 1, wall_clock_hours: 2, precision: bf16}
```

Accelerator ids are those of climbench-core's table (`src/climbench_core/metrics/accelerator_specs.yaml`, e.g. `a100-sxm-80gb`, `h100-sxm`, `mi300x`, `tpu-v5p`); use `other` (with an optional `accelerator_other` name) for anything else, in which case the cost is not computed. The platform rejects unknown ids when you submit and suggests close matches. Without a prefilled `compute` block, the CLI asks whether to add compute resources and then prompts stage by stage.

Accepted prediction inputs are `.nc`/`.netcdf`, a ZIP containing one Zarr v2/v3 dataset, or a local `.zarr` directory. Directories are temporarily packaged with the standard library, leaving source files unchanged. When the platform stores artifacts in S3, the CLI uploads model output in parts straight to the bucket with presigned URLs (like the web form), so large files are not limited by the platform's proxy; otherwise it falls back to a multipart upload to the platform. Compression tasks additionally require the compressed artifact file.

The platform validates declared task requirements before reporting success. It stamps its private prediction copy with the submission UUID and selected task identity. Admins evaluate the stored predictions and attach results; staff must separately accept those results before leaderboard publication. Exact target-coordinate comparisons and scientific data-value checks happen during admin evaluation.

Model output may be deterministic or a probabilistic ensemble with one extra dimension named `ensemble` on every required variable, e.g. `(time, ensemble, lat, lon)`, for any task. The CLI does not inspect the data: the platform detects the prediction type and sets the submission's `deterministic_run` accordingly, so there is no prompt for it.

While the files are sent, a progress bar on stderr shows the bytes uploaded across all files; once the last byte is sent it reports that it is waiting for the platform, which validates before responding. The CLI then prints validation errors or a receipt containing the upload UUID and detail URL. Update and deletion requests are available through the web interface.

## Export optional training metadata

```bash
climbench-metadata --source path/to/wandb/run-directory --output training.yaml
climbench-metadata --source path/to/mlflow/run-directory --source-kind mlflow_local --output training.yaml
```

Source kinds are `wandb_local` and `mlflow_local`. Detection fails clearly if both are found. No network access or tracker SDK is needed. The output must not already exist. The exporter preserves the extraction behavior previously provided by core.

Supply the resulting `.yaml`/`.yml` file when prompted by `climbench-submit`, or upload it in the browser. It is optional, stored with the submission, and is the sole source for the platform's hardware/training panel. It is not passed to evaluation. Manual YAML can use the same schema, for example:

```yaml
schema_version: '1.0'
source_kind: custom_yaml
framework: pytorch
gpu_count: 2
gpu_name: NVIDIA A100
gpu_memory_total_bytes: 85899345920
iterations_total: 10000
wallclock_seconds: 1200
```

Defaults: 5 GiB per prediction/compressed upload, 20 GiB expanded Zarr, and 1 MiB training YAML. Server administrators can configure different limits. Downloads and artifact locations are staff-only.

## Tests

```bash
python -m pytest
```
