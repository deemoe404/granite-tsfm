# granite-tsfm — Repository File Map (Deep Research Notes)

Last reviewed: 2026-01-31  
Scope: This file documents the purpose of the files **in this repo checkout** (primarily `git ls-files`, plus a few local “deep-research-*” notes). For generated/runtime artifacts (e.g. `.venv/`, `__pycache__/`, `build/`, `.pytest_cache/`, `*.egg-info/`), see “Generated / local-only artifacts”.

## What this repository is

This repository (“TSFM: Time Series Foundation Models”) is a **Python package + notebooks + deployment services** bundle for working with IBM Granite time-series foundation models (TSFMs) such as:

- **TinyTimeMixer (TTM)**: forecasting-focused “tiny” pretrained models.
- **TSPulse**: reconstruction/representation model used for anomaly detection, imputation, classification, and search via embeddings.
- **FlowState**: a forecasting model (with quantile output support).

The repo provides:

- `tsfm_public/`: the **main library** that exposes models and a “toolkit” (preprocessors, datasets, HF pipelines, conformal intervals, utilities).
- `notebooks/`: runnable **tutorials, demos, and benchmarking** scripts (HF demo notebooks, Thinklab notebooks, recipes).
- `services/`: Docker/Makefile-driven **inference** and **finetuning** runtimes designed for deployment (FastAPI + Gunicorn, plus K8s/SageMaker examples).
- `tsfmhfdemos/`: a **Streamlit demo app** used at NeurIPS Expo 2023 (PatchTST/PatchTSMixer).

## How to navigate (quick pointers)

- If you want a **library entrypoint**: start at `tsfm_public/__init__.py` and `tsfm_public/toolkit/__init__.py`.
- If you want **forecasting on a DataFrame**: `tsfm_public/toolkit/time_series_preprocessor.py` + `tsfm_public/toolkit/time_series_forecasting_pipeline.py`.
- If you want a **model selector** for TTM variants (context/prediction/frequency): `tsfm_public/toolkit/get_model.py` (reads `tsfm_public/resources/model_paths_config/ttm.yaml`).
- If you want deployment:
  - Inference service: `services/inference/tsfminference/main.py` (FastAPI app) and `services/inference/tsfminference/inference.py` (routes/runtime).
  - Finetuning runtime: `services/finetuning/tsfmfinetuning/ftmain.py` (CLI entry) and `services/finetuning/tsfmfinetuning/finetuning.py` (runtime).
- If you want runnable examples: browse `notebooks/hfdemo/` first, then `notebooks/tutorial/`.

## Repository layout (top-level)

- `.github/`: GitHub Actions workflows and CODEOWNERS.
- `.vscode/`: editor settings for local development.
- `agentic/`: packaging stub for an MCP server (not fully implemented here).
- `notebooks/`: notebooks and benchmark artifacts for demos/tutorials.
- `scripts/`: CI helper scripts.
- `services/`: deployment runtimes and boilerplate shared code.
- `tests/`: unit tests for `tsfm_public` toolkit and model implementations.
- `tsfm_public/`: the main installable library package.
- `tsfmhfdemos/`: Streamlit demo application package.

---

# File-by-file purpose

## Root files

- `.gitignore`: ignores typical Python artifacts, caches, local venvs, etc.
- `LICENSE`: Apache-2.0 license text.
- `Makefile`: repo-level developer targets (Ruff lint/format via `make quality` / `make style`, and `make update_lock_files` to refresh `uv.lock` files).
- `README.md`: high-level project overview with install instructions and links to key notebooks and the services docs.
- `pyproject.toml`: Python package definition for `granite-tsfm` (dependencies, optional extras like `notebooks`, `testing`, `demos`, Ruff config, setuptools-scm version file).
- `pytest.ini`: pytest configuration; ignores `services/inference/examples` and `services/boilerplate` during test discovery.
- `uv.lock`: pinned dependency lockfile for the root package (used by `uv sync --locked`).
- `wiki.md`: a curated “wiki snapshot” listing HF releases, papers, blogs, and references relevant to TSFM.

### Local deep-research notes (not part of upstream repo)

- `deep-research-report.md`: a local deep-research writeup about TTM (architecture, workflows, licensing, etc.); includes inline citations and long-form narrative.
- `deep-research-repo.md`: this file — repository file map and “what each file is for”.

## `.github/`

- `.github/CODEOWNERS`: ownership rules for PR review routing.
- `.github/workflows/python-package.yml`: CI for the core Python package across multiple Python versions; runs `uv sync`, `make quality`, and `pytest` with coverage.
- `.github/workflows/inference-services-test.yml`: CI for `services/inference` (installs, runs local tests, builds CPU image, runs image tests).
- `.github/workflows/finetuning-service-test.yml`: CI for `services/finetuning` (installs and runs unit tests).
- `.github/workflows/inactive-issues.yml`: GitHub automation for marking/handling inactive issues.

## `.vscode/`

- `.vscode/launch.json`: debug configurations for VS Code.
- `.vscode/settings.json`: editor settings (format/lint integration, etc.).

## `agentic/mcp-server/`

This directory is a packaging placeholder for an MCP server that depends on the main library and inference service.

- `agentic/mcp-server/README.md`: currently empty (intended for MCP server usage documentation).
- `agentic/mcp-server/pyproject.toml`: defines `tsfm-mcp-server` with dependencies on `granite-tsfm` and `tsfminference` (workspace sources via `uv`).

## `scripts/`

- `scripts/travis_install`: legacy CI helper script to build a wheel and optionally install it (used in Travis-like environments).

---

## `tsfm_public/` (main library package)

### Package entrypoints

- `tsfm_public/__init__.py`:
  - configures Python logging via env vars (`TSFM_PYTHON_LOGGING_LEVEL`, `TSFM_PYTHON_LOGGING_FORMAT`),
  - uses Transformers’ `_LazyModule` to lazily expose submodules,
  - registers local configs (e.g., `tinytimemixer`, `tspulse`) so Transformers AutoConfig can resolve them.
- `tsfm_public/_version.py`: generated by setuptools-scm; stores the package version string/tuple.
- `tsfm_public/version.py`: safe wrapper around `_version.py` (falls back to `"unknown"` if missing).
- `tsfm_public/models/__init__.py`: exports/organizes model subpackages.
- `tsfm_public/resources/__init__.py`: marks bundled resource configs as a Python package.

### `tsfm_public/models/flowstate/`

- `tsfm_public/models/flowstate/__init__.py`: FlowState model exports and model card lists.
- `tsfm_public/models/flowstate/configuration_flowstate.py`: `FlowStateConfig` (context length, S5 encoder parameters, decoder params, quantiles, prediction type, and validation via `check_and_init_preprocessing()`).
- `tsfm_public/models/flowstate/modeling_flowstate.py`: FlowState PyTorch model implementation (encoder/decoder, quantile outputs, inference forward).
- `tsfm_public/models/flowstate/utils/utils.py`: helper for mapping frequency strings to a scale factor (`get_fixed_factor`) used by FlowState inference/evaluation.
- `tsfm_public/models/flowstate/utils/figs/FlowState.png`: documentation figure for FlowState architecture.
- `tsfm_public/models/flowstate/utils/figs/flowstate_performance.png`: performance/benchmark visualization used in docs/notebooks.

### `tsfm_public/models/tinytimemixer/` (TTM)

- `tsfm_public/models/tinytimemixer/README.md`: model overview, benchmark highlights, and links to notebooks/scripts.
- `tsfm_public/models/tinytimemixer/__init__.py`: exports TTM config/model classes and model archive lists.
- `tsfm_public/models/tinytimemixer/configuration_tinytimemixer.py`: `TinyTimeMixerConfig` (patching, mixer depth/width, decoder, optional channel mixing, resolution prefix tuning, loss choices, etc.).
- `tsfm_public/models/tinytimemixer/modeling_tinytimemixer.py`: PyTorch implementation of TinyTimeMixer (mixer blocks, gated attention, optional self-attention, probabilistic outputs, forecasting heads).
- `tsfm_public/models/tinytimemixer/utils/__init__.py`: utility exports for notebooks/scripts.
- `tsfm_public/models/tinytimemixer/utils/ttm_args.py`: CLI arg parser helper used by benchmarking/pretraining scripts in `notebooks/` (context/forecast lengths, model scales, prefix tuning flags, etc.).
- `tsfm_public/models/tinytimemixer/utils/ad_helpers.py`: TinyTimeMixer anomaly scoring helper used by the anomaly detection pipeline (forecast-based scores, mean deviation, probabilistic scoring via a post-hoc processor).
- `tsfm_public/models/tinytimemixer/utils/ttm_image.webp`: image embedded in the TTM README.

### `tsfm_public/models/tspulse/` (TSPulse)

- `tsfm_public/models/tspulse/__init__.py`: exports TSPulse config/model classes and archive lists.
- `tsfm_public/models/tspulse/configuration_tspulse.py`: `TSPulseConfig` (patching, masking modes including FFT/time/hybrid, reconstruction + classification head settings, many knobs for scaling behavior and decoder composition).
- `tsfm_public/models/tspulse/modeling_tspulse.py`: PyTorch implementation of TSPulse (reconstruction outputs, optional classification, FFT masking logic, embeddings).
- `tsfm_public/models/tspulse/utils/__init__.py`: utility exports.
- `tsfm_public/models/tspulse/utils/helpers.py`:
  - `patchwise_stitched_reconstruction()` utility for reconstruction-based evaluation across masked patches,
  - dataset wrapper to expand a dataset into “one sample per masked patch”,
  - `get_embeddings()` helper for extracting embeddings from backbone/decoder and different embedding slices (time/fft/register/full).
- `tsfm_public/models/tspulse/utils/ad_helpers.py`: TSPulse anomaly scoring helper (time reconstruction, frequency reconstruction, and forecast-based scores).

### `tsfm_public/resources/data_config/` (dataset configs)

These YAMLs are consumed by `tsfm_public/toolkit/data_handling.py:load_dataset()` to build a `TimeSeriesPreprocessor` and perform splits.

- `tsfm_public/resources/data_config/__init__.py`: marks package.
- `tsfm_public/resources/data_config/electricity.yaml`: dataset path/split/scaling defaults for Electricity.
- `tsfm_public/resources/data_config/etth1.yaml`: dataset path/split/scaling defaults for ETT Hourly 1.
- `tsfm_public/resources/data_config/etth2.yaml`: dataset path/split/scaling defaults for ETT Hourly 2.
- `tsfm_public/resources/data_config/ettm1.yaml`: dataset path/split/scaling defaults for ETT Minutely 1.
- `tsfm_public/resources/data_config/ettm2.yaml`: dataset path/split/scaling defaults for ETT Minutely 2.
- `tsfm_public/resources/data_config/exchange.yaml`: dataset path/split/scaling defaults for Exchange Rate.
- `tsfm_public/resources/data_config/solar.yaml`: dataset path/split/scaling defaults for Solar.
- `tsfm_public/resources/data_config/traffic.yaml`: dataset path/split/scaling defaults for Traffic.
- `tsfm_public/resources/data_config/weather.yaml`: dataset path/split/scaling defaults for Weather.
- `tsfm_public/resources/data_config/zafnoo.yaml`: dataset path/split/scaling defaults for ZafNoo.

### `tsfm_public/resources/model_paths_config/` (model registry)

- `tsfm_public/resources/model_paths_config/__init__.py`: marks package.
- `tsfm_public/resources/model_paths_config/ttm.yaml`: registry of available TTM model variants and their HF revisions; used by `tsfm_public/toolkit/get_model.py` to select an appropriate pretrained model given `context_length`, `prediction_length`, and `freq`.

### `tsfm_public/toolkit/` (data + pipelines)

This is the “glue layer” that makes the models easy to use from pandas DataFrames and HF pipelines.

- `tsfm_public/toolkit/__init__.py`: public toolkit exports (preprocessors, datasets, pipelines, `get_model`, LR finder).
- `tsfm_public/toolkit/hf_util.py`: small helper to `AutoConfig.register()` local config classes.
- `tsfm_public/toolkit/processor.py`: a Hugging Face `FeatureExtractionMixin`-style base class (`BaseProcessor`) with a customizable `PROCESSOR_NAME` and serialization helpers (used by preprocessors and probabilistic processors).
- `tsfm_public/toolkit/time_series_preprocessor.py`:
  - `TimeSeriesPreprocessor` for forecasting-style tasks,
  - scaling/encoding utilities compatible with HF serialization,
  - dataset splitting helpers (`get_datasets`) and timestamp helpers (`create_timestamps`, `extend_time_series`, etc.).
- `tsfm_public/toolkit/time_series_classification_preprocessor.py`: `TimeSeriesClassificationPreprocessor` for classification datasets (supports nested series, label encoding, scaling).
- `tsfm_public/toolkit/dataset.py`:
  - dataframe-backed torch datasets used by pipelines/trainers (`ForecastDFDataset`, `PretrainDFDataset`, `RegressionDFDataset`, `ClassificationDFDataset`, and imputation variants),
  - zero padding, sliding windows, and per-id concatenation behaviors.
- `tsfm_public/toolkit/data_handling.py`: convenience `load_dataset()` that reads YAML configs from `resources/data_config` and returns train/val/test datasets.
- `tsfm_public/toolkit/get_model.py`:
  - model selection and loading utility for TTM,
  - supports choosing a compatible pretrained checkpoint (or returning a random-init TTM) based on context/prediction length and preferences,
  - reads model registry from `resources/model_paths_config/ttm.yaml`.
- `tsfm_public/toolkit/recursive_predictor.py`: `RecursivePredictor` wrapper to extend a model’s horizon by repeatedly calling it (“rolling predictions”), producing a combined output and optional loss.
- `tsfm_public/toolkit/conformal.py`: post-hoc probabilistic wrappers:
  - conformal prediction interval construction from residuals,
  - gaussian residual modeling,
  - serialization via `BaseProcessor` so it can be packaged alongside models.
- `tsfm_public/toolkit/lr_finder.py`: learning rate range test utilities (`LRFinder`, schedulers, and “valley” heuristic).
- `tsfm_public/toolkit/callbacks.py`: training callbacks for HF Trainer (e.g., epoch time tracking).
- `tsfm_public/toolkit/visualization.py`: plotting helpers (matplotlib/seaborn/plotly) for forecasts and predictions.
- `tsfm_public/toolkit/time_series_forecasting_pipeline.py`: `TimeSeriesForecastingPipeline` (HF `Pipeline`) for forecasting from DataFrames; includes custom batching loop and optional probabilistic post-processing.
- `tsfm_public/toolkit/time_series_imputation_pipeline.py`: `TimeSeriesImputationPipeline` (HF `Pipeline`) for filling missing values (primarily via TSPulse reconstruction outputs).
- `tsfm_public/toolkit/time_series_classification_pipeline.py`: `TimeSeriesClassificationPipeline` (HF `Pipeline`) for label prediction over time series windows.
- `tsfm_public/toolkit/time_series_anomaly_detection_pipeline.py`: anomaly detection pipeline supporting both TSPulse (reconstruction-based) and TTM (forecast/probabilistic-based) scoring modes, smoothing and aggregation.
- `tsfm_public/toolkit/ad_helpers.py`: abstract interfaces and enums shared by anomaly scoring implementations.
- `tsfm_public/toolkit/service_util.py`: helper to save a “deployment package” (model + preprocessor + `tsfm_config.json`) for the service runtimes, including handler mapping.
- `tsfm_public/toolkit/tsfm_config.py`: `TSFMConfig` class (service handler configuration format; saved as `tsfm_config.json`, loadable from local path or HF hub).
- `tsfm_public/toolkit/util.py`: generic utilities used across the toolkit (parameter counting, splitting/selecting by index/timestamp/fraction, nested series helpers).

---

## `services/` (deployment runtimes)

### A note on “boilerplate” code generation

Both `services/inference` and `services/finetuning` use a `make boilerplate` target that **copies the common modules from** `services/boilerplate/*.py` **into** the runtime package directories (`services/inference/tsfminference/` and `services/finetuning/tsfmfinetuning/`). Those copied files are then ignored via the package’s `.gitignore`.

In other words: some imports inside `tsfminference/*` and `tsfmfinetuning/*` refer to modules that are **generated at build/test time**, not committed directly.

### `services/boilerplate/` (shared code)

- `services/boilerplate/README`: explains this directory is not a standalone module; it is copied into service runtimes to avoid duplication.
- `services/boilerplate/warning.txt`: banner text prepended to copied boilerplate files to warn edits will be overwritten.
- `services/boilerplate/dataframe_checks.py`: schema checks/validation helpers for pandas inputs (used by inference and finetuning services).
- `services/boilerplate/dirutil.py`: helpers for resolving model paths on disk / within model directories.
- `services/boilerplate/errors.py`: error formatting helpers for consistent API error messages.
- `services/boilerplate/inference_payloads.py`: Pydantic models for inference requests/responses (forecasting schema/parameters payload format).
- `services/boilerplate/service_handler.py`: base `ServiceHandler` abstraction and handler class loader (dispatches to inference vs tuning handlers based on `TSFMConfig`).
- `services/boilerplate/tsfm_util.py`: helper to load configs/models using HF Auto classes or local module paths, respecting `TSFM_ALLOW_LOAD_FROM_HF_HUB`.

### `services/inference/` (FastAPI inference runtime)

#### Build/test/config files

- `services/inference/.dockerignore`: Docker build context ignore rules.
- `services/inference/.gitignore`: service-local ignore rules (includes generated boilerplate copies).
- `services/inference/Dockerfile.cpu`: CPU image build definition.
- `services/inference/Dockerfile.gpu`: GPU image build definition.
- `services/inference/LICENSE`: license for the service image context.
- `services/inference/Makefile`:
  - `boilerplate` target copies shared modules from `services/boilerplate/` into `tsfminference/`,
  - targets to build images, start local server, run tests, run Locust load tests, and update example requirements.
- `services/inference/README.md`: user-facing instructions for installing, running locally, building images, and deploying on Kubernetes (kind + KServe), plus OpenAPI/Swagger.
- `services/inference/doxygen.conf`: Doxygen configuration (documentation generation for the service code).
- `services/inference/main.py`: placeholder “hello” entrypoint (not the actual service app; see `tsfminference/main.py`).
- `services/inference/pyproject.toml`: defines the `tsfminference` package (FastAPI, Prometheus metrics, gunicorn/uvicorn-worker, optional extras like `sagemaker`, and a `granite-tsfm` dependency).
- `services/inference/scaling_analysis.sh`: helper script for scaling/performance analysis runs.
- `services/inference/uv.lock`: pinned dependencies for the inference service.
- `services/inference/cuda.repo-x86_64`: RPM repo config used by GPU Dockerfile builds.

#### Runtime package: `services/inference/tsfminference/`

- `services/inference/tsfminference/__init__.py`:
  - logging env vars,
  - determines `TSFM_MODEL_DIR` search path,
  - toggles HF hub loading (`TSFM_ALLOW_LOAD_FROM_HF_HUB`),
  - defines a no-op Prometheus histogram if metrics are disabled.
- `services/inference/tsfminference/_version.py`: service package version stub.
- `services/inference/tsfminference/version.py`: safe wrapper around `_version.py`.
- `services/inference/tsfminference/constants.py`: API version constant(s).
- `services/inference/tsfminference/logging.conf`: logging config file (used by gunicorn/uvicorn).
- `services/inference/tsfminference/main.py`: FastAPI app definition, Prometheus `/metrics` mount, route registration, and `/healthcheck`.
- `services/inference/tsfminference/inference.py`: `InferenceRuntime` that defines `/v*/inference/forecasting` and `/modelspec`, validates payloads, loads handlers, and records Prometheus metrics for request timing/CPU/memory.
- `services/inference/tsfminference/inference_handler.py`: `InferenceHandler` wrapper over the generic `ServiceHandler`, encoding DataFrame results into the JSON response model.
- `services/inference/tsfminference/tsfm_inference_handler.py`: TSFM forecasting handler implementation that loads:
  - a saved `TimeSeriesPreprocessor` (if present) or creates a “zero-shot” preprocessor from request schema,
  - model config + model weights (cached with a file lock),
  - a `TimeSeriesForecastingPipeline`,
  - optional probabilistic processor (prediction intervals via conformal calibration data).
- `services/inference/tsfminference/.gitignore`: ignores generated boilerplate-copied modules (created by `make boilerplate`).

Note: additional modules like `inference_payloads.py`, `service_handler.py`, `tsfm_util.py`, `dataframe_checks.py`, `dirutil.py`, `errors.py` are **generated into this folder by** `make boilerplate` (source of truth is `services/boilerplate/`).

#### Service examples: `services/inference/examples/`

- `services/inference/examples/k8s/alpine.yaml`: helper pod for interacting with a PVC (copying models/data) in K8s examples.
- `services/inference/examples/k8s/ris3_deployment.yaml`: example deployment manifest (RIS3 environment variant).
- `services/inference/examples/k8s/ris3_service.yaml`: example Kubernetes Service manifest (RIS3 environment variant).
- `services/inference/examples/k8s/simple_deployment.yaml`: minimal K8s deployment manifest for the inference service.

##### AWS SageMaker custom container example

- `services/inference/examples/aws/sagemaker/tsfm_custom/README.md`: describes the expected `model.tar.gz` structure for SageMaker deployment.
- `services/inference/examples/aws/sagemaker/tsfm_custom/get_started_tsfm_deploy.ipynb`: walkthrough notebook for deploying a TSFM inference endpoint on SageMaker.
- `services/inference/examples/aws/sagemaker/tsfm_custom/.gitignore`: ignores model artifacts.
- `services/inference/examples/aws/sagemaker/tsfm_custom/code/.gitignore`: ignores local artifacts.
- `services/inference/examples/aws/sagemaker/tsfm_custom/code/inference.py`: SageMaker inference entrypoints (`model_fn`, `input_fn`, `predict_fn`, `output_fn`) that delegates forecasting to `tsfminference.InferenceRuntime`.
- `services/inference/examples/aws/sagemaker/tsfm_custom/code/requirements.txt`: autogenerated requirements export for the example (updated via `make update_examples`).
- `services/inference/examples/aws/sagemaker/tsfm_custom/code/test_local.py`: local harness to emulate SageMaker model tar extraction and run a forecasting payload through the custom `inference.py`.

#### Service tests: `services/inference/tests/`

- `services/inference/tests/test_inference_lib.py`: library-level tests for handler/runtime logic (forecasting behavior, validation).
- `services/inference/tests/test_inference_service.py`: tests against the running local FastAPI service endpoint.
- `services/inference/tests/test_inference_service_prod.py`: “prod-style” tests using `prodpayload.json` to validate end-to-end request/response.
- `services/inference/tests/prodpayload.json`: example request payload used for production-style tests.
- `services/inference/tests/locust/locust.conf`: Locust configuration for load testing.
- `services/inference/tests/locust/locustfile.py`: Locust load test scenario that calls the forecasting endpoint.
- `services/inference/tests/locust/payload.json`: baseline Locust payload for performance testing.

### `services/finetuning/` (finetuning runtime/image)

#### Build/test/config files

- `services/finetuning/.dockerignore`: Docker build context ignore rules.
- `services/finetuning/.gitignore`: service-local ignore rules (includes generated boilerplate copies).
- `services/finetuning/Dockerfile.gpu`: GPU image build definition (finetuning is GPU-oriented).
- `services/finetuning/LICENSE`: license for finetuning image context.
- `services/finetuning/Makefile`:
  - `boilerplate` target copies shared modules into `tsfmfinetuning/`,
  - builds the finetuning image (also builds inference images as a dependency),
  - provides local test targets plus model cloning and dataset fetching helpers.
- `services/finetuning/README.md`: user-facing instructions for running finetuning (local tests, image build, kind + KFTO example).
- `services/finetuning/pyproject.toml`: defines the `tsfmfinetuning` package (depends on `granite-tsfm` and FastAPI).
- `services/finetuning/uv.lock`: pinned dependencies for finetuning runtime.
- `services/finetuning/cuda.repo-x86_64`: RPM repo config used by GPU image builds.

#### Finetuning examples: `services/finetuning/examples/`

- `services/finetuning/examples/finetuning.md`: narrative documentation for a finetuning workflow and payload expectations.
- `services/finetuning/examples/kfto_job.yaml`: example Kubeflow Training Operator job manifest for running finetuning.
- `services/finetuning/examples/local_pvc.yaml`: PVC definition for kind-based examples.
- `services/finetuning/examples/alpine.yaml`: helper pod manifest for copying payload/data into the PVC.

#### Runtime package: `services/finetuning/tsfmfinetuning/`

- `services/finetuning/tsfmfinetuning/.gitignore`: ignores generated boilerplate-copied modules (created by `make boilerplate`).
- `services/finetuning/tsfmfinetuning/__init__.py`: env vars and model dir resolution (similar pattern as inference service).
- `services/finetuning/tsfmfinetuning/_version.py`: service package version stub.
- `services/finetuning/tsfmfinetuning/version.py`: safe wrapper around `_version.py`.
- `services/finetuning/tsfmfinetuning/constants.py`: API version constant(s).
- `services/finetuning/tsfmfinetuning/logging.conf`: logging config file.
- `services/finetuning/tsfmfinetuning/ftargs.py`: CLI argument parser for `ftmain.py` (payload path, output directory, model arch/task selection).
- `services/finetuning/tsfmfinetuning/ftpayloads.py`: Pydantic models describing finetuning payloads (e.g., TinyTimeMixer forecasting tuning inputs and parameters).
- `services/finetuning/tsfmfinetuning/ftmain.py`: main CLI entrypoint used by orchestrated finetuning runs; loads payload, selects workflow, and executes finetuning.
- `services/finetuning/tsfmfinetuning/finetuning.py`: `FinetuningRuntime` which resolves model paths, loads a `TuningHandler`, converts input data URI to pandas, prepares, trains, and returns a path to the tuned model.
- `services/finetuning/tsfmfinetuning/tuning_handler.py`: `TuningHandler` class (parallel to `InferenceHandler`) for running training/finetuning workflows via handler implementations.
- `services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py`: TSFM-specific tuning handler implementation (loads preprocessor/model, runs HF Trainer-style finetuning, writes artifacts).
- `services/finetuning/tsfmfinetuning/ioutils.py`: IO helpers (load data from URIs, write outputs, etc.).
- `services/finetuning/tsfmfinetuning/model_parameters.py`: presets and parameter helpers for supported finetuning jobs.
- `services/finetuning/tsfmfinetuning/filelogging_tracker.py`: helper for logging/tracking finetuning progress to files.
- `services/finetuning/tsfmfinetuning/error_logging.py`: utilities for writing termination/error logs in orchestrated contexts.

Note: additional modules like `dataframe_checks.py`, `dirutil.py`, `errors.py`, `inference_payloads.py`, `service_handler.py`, `tsfm_util.py` are **generated into this folder by** `make boilerplate` (source of truth is `services/boilerplate/`).

#### Finetuning tests: `services/finetuning/tests/`

- `services/finetuning/tests/fetchdata.py`: test helper to fetch/download sample data used by finetuning tests.
- `services/finetuning/tests/test_finetune_libcode.py`: tests for finetuning library components.
- `services/finetuning/tests/test_ftmain.py`: tests for the CLI entrypoint behavior and payload parsing.
- `services/finetuning/tests/test_ioutils.py`: tests for finetuning IO helpers.

### Cross-service tests: `services/tests/`

- `services/tests/test_dataframe_checks.py`: tests for the shared dataframe validation logic (boilerplate).
- `services/tests/test_dirutil.py`: tests for shared directory/model path helpers (boilerplate).

---

## `tsfmhfdemos/` (Streamlit demo app)

- `tsfmhfdemos/__init__.py`: package marker.

### `tsfmhfdemos/neurips/`

- `tsfmhfdemos/neurips/README.md`: how to run the NeurIPS 2023 demo (install extras, run Streamlit), plus expected model directory layout.
- `tsfmhfdemos/neurips/__init__.py`: package marker.
- `tsfmhfdemos/neurips/app.py`: Streamlit UI (model/dataset/approach selection; forecast plots; leaderboard; documentation tab).

### `tsfmhfdemos/neurips/backends/v1/`

- `tsfmhfdemos/neurips/backends/__init__.py`: backend package marker.
- `tsfmhfdemos/neurips/backends/v1/__init__.py`: loads `config.toml` as `GLOBAL_CONFIG` and exposes utilities.
- `tsfmhfdemos/neurips/backends/v1/config.toml`: configuration for the demo:
  - UI text,
  - model documentation (abstracts, citations, figures),
  - model paths (pretrained/finetuned/preprocessor paths),
  - dataset definitions (URIs, columns, split indices),
  - inference approaches (zero-shot / linear probe / fine tuning).
- `tsfmhfdemos/neurips/backends/v1/model_util.py`: data loading, preprocessor/model loading, forecasting, plotting, and metric computation used by `app.py`.
- `tsfmhfdemos/neurips/backends/v1/figures/patchTSMixer.png`: architecture figure used in the documentation tab.
- `tsfmhfdemos/neurips/backends/v1/figures/patchTST.png`: architecture figure used in the documentation tab.

---

## `notebooks/` (examples, tutorials, benchmarks)

This directory contains a mix of:

- end-user notebooks (`.ipynb`) for demos/tutorials,
- helper scripts (`.py`, `.sh`) used to run benchmarks end-to-end,
- benchmark outputs (`.csv`, `.json`) and figures (`.png`, `.jpg`, `.webp`).

### `notebooks/hfdemo/` (Hugging Face demo notebooks)

These notebooks are intended as “getting started” or “how to do X with model Y” references.

- `notebooks/hfdemo/patch_tsmixer_getting_started.ipynb`: Getting started with PatchTSMixer forecasting on a canonical dataset (data prep, model load, basic training/inference).
- `notebooks/hfdemo/patch_tsmixer_transfer.ipynb`: Transfer learning workflow for PatchTSMixer across datasets (pretrain → adapt).
- `notebooks/hfdemo/patch_tsmixer_blog.ipynb`: Blog-style walkthrough for PatchTSMixer usage in Transformers (narrative + runnable cells).
- `notebooks/hfdemo/patch_tst_getting_started.ipynb`: Getting started with PatchTST forecasting (preprocess, model, evaluation).
- `notebooks/hfdemo/patch_tst_transfer.ipynb`: Transfer learning workflow for PatchTST (and comparisons with PatchTSMixer where relevant).
- `notebooks/hfdemo/patchtsmixer_HF_blog.ipynb`: Duplicate/variant of the PatchTSMixer blog notebook (HF blog layout).
- `notebooks/hfdemo/ttm_getting_started.ipynb`: Getting started with TinyTimeMixer (TTM) forecasting and optional probabilistic outputs.
- `notebooks/hfdemo/ttm_rolling_prediction_getting_started.ipynb`: Rolling prediction example (using recursion/rolling when requested horizon exceeds a model’s native prediction length).
- `notebooks/hfdemo/ttm_forecasting_with_probabilistic_bounds.ipynb`: Producing prediction intervals (quantiles) around TTM forecasts (post-hoc probabilistic processing).
- `notebooks/hfdemo/ttm_conformal_anomaly_detection.ipynb`: Demonstrates anomaly scoring for TTM with conformal/probabilistic modes.
- `notebooks/hfdemo/flowstate_getting_started.ipynb`: Time series forecasting with FlowState (including quantile outputs).
- `notebooks/hfdemo/flowstate_gift_eval.ipynb`: Running FlowState evaluation in a GIFT-style benchmark flow.
- `notebooks/hfdemo/classification_dataset.ipynb`: Demonstrates classification dataset formatting and use of preprocessing utilities.
- `notebooks/hfdemo/tspulse_classification.ipynb`: Getting started with TSPulse classification (UEA-style datasets).
- `notebooks/hfdemo/tspulse_imputation.ipynb`: Zero-shot imputation with TSPulse (reconstruction-based filling of missing values).
- `notebooks/hfdemo/tspulse_anomaly_detection.ipynb`: Anomaly detection with TSPulse (reconstruction and/or forecast-based scoring).
- `notebooks/hfdemo/tspulse_search_simple_example.ipynb`: Intro to time-series search with TSPulse embeddings (small-scale).
- `notebooks/hfdemo/tspulse_search_with_faiss.ipynb`: Larger-scale similarity search using FAISS over TSPulse embeddings.

#### `notebooks/hfdemo/figures/` (demo images)

- `notebooks/hfdemo/figures/backbone_illustration.png`: diagram used in notebooks/docs.
- `notebooks/hfdemo/figures/forecasting.png`: forecasting illustration used in notebooks/docs.
- `notebooks/hfdemo/figures/patch-tsmixer-arch.png`: PatchTSMixer architecture image used in notebooks/docs.

#### `notebooks/hfdemo/flowstate/` (FlowState helper files)

- `notebooks/hfdemo/flowstate/dataset_properties.json`: dataset metadata used by FlowState evaluation notebooks/scripts.
- `notebooks/hfdemo/flowstate/gift_wrapper.py`: `FlowState_Gift_Wrapper` bridging FlowState outputs to GluonTS `Forecast` objects for GIFT-like evaluation.

#### `notebooks/hfdemo/tinytimemixer/` (TTM benchmarking + scripts)

- `notebooks/hfdemo/tinytimemixer/README.md`: TTM overview + links to notebooks and sample scripts.
- `notebooks/hfdemo/tinytimemixer/ttm_pretrain_sample.py`: sample pretraining/fine-tuning workflow script for TTM-style models.
- `notebooks/hfdemo/tinytimemixer/ttm_pretrain_script.sh`: shell wrapper to run the sample pretraining script with typical args.
- `notebooks/hfdemo/tinytimemixer/ttm_m4_hourly.ipynb`: fine-tuning example on M4 hourly forecasting.

##### `notebooks/hfdemo/tinytimemixer/full_benchmarking/` (benchmarks and published results)

- `notebooks/hfdemo/tinytimemixer/full_benchmarking/README.md`: how to download datasets, run benchmarking scripts, and interpret result CSVs.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/ttm_full_benchmarking.py`: main script to run zero-shot and few-shot benchmarking across a list of datasets.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/summarize_results.py`: aggregates per-run outputs into combined CSV summaries.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/granite-r1.sh`: runs benchmarking suite for Granite R1 TTM model card variants.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/granite-r2.sh`: runs benchmarking suite for Granite R2 TTM model card variants.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/research-use-r2.sh`: runs benchmarking suite for the research-use TTM model card variants.

Benchmark result artifacts (these are outputs produced by running the scripts; committed here as reference):

- `notebooks/hfdemo/tinytimemixer/full_benchmarking/combined_results-granite-r1.csv`: per-dataset per-horizon results for Granite R1 suite.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/combined_avg_results-granite-r1.csv`: horizon-averaged results for Granite R1 suite.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/combined_results-granite-r2.csv`: per-dataset per-horizon results for Granite R2 suite.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/combined_avg_results-granite-r2.csv`: horizon-averaged results for Granite R2 suite.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/combined_results-research-use-r2.csv`: per-dataset per-horizon results for research-use R2 suite.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/combined_avg_results-research-use-r2.csv`: horizon-averaged results for research-use R2 suite.

Sample benchmarking notebooks:

- `notebooks/hfdemo/tinytimemixer/full_benchmarking/sample_notebooks/ttm-r1_benchmarking_512_96.ipynb`: example notebook to benchmark TTM R1 512/96.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/sample_notebooks/ttm-r1_benchmarking_1024_96.ipynb`: example notebook to benchmark TTM R1 1024/96.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/sample_notebooks/ttm-r2_benchmarking_512_96.ipynb`: example notebook to benchmark TTM R2 512/96.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/sample_notebooks/ttm-r2_benchmarking_1024_96.ipynb`: example notebook to benchmark TTM R2 1024/96.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/sample_notebooks/ttm-r2_benchmarking_1536_96.ipynb`: example notebook to benchmark TTM R2 1536/96.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/sample_notebooks/research_use/ttm-r2_freq_benchmarking_512_96.ipynb`: research-use benchmarking notebook with frequency prefix tuning context.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/sample_notebooks/research_use/ttm-r2_freq_benchmarking_1024_96.ipynb`: same, for 1024/96.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/sample_notebooks/research_use/ttm-r2_freq_benchmarking_1536_96.ipynb`: same, for 1536/96.

##### FoundTS leaderboard correction bundle

- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/readme.md`: explains corrected benchmarking scripts for the FoundTS leaderboard and the motivation.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/ttm-b1-512.sh`: runs “TTM-B1” benchmark variant (512 context, freq-prefix tuning).
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/ttm-b2-512.sh`: runs “TTM-B2” benchmark variant (512 context, no freq-prefix tuning).
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/ttm-e-1024.sh`: runs “TTM-E” benchmark variant (1024 context).
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/ttm-a-1536.sh`: runs “TTM-A” benchmark variant (1536 context).
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/combined_results-ttm-a.csv`: per-dataset per-horizon results produced by the “TTM-A” script.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/combined_avg_results-ttm-a.csv`: horizon-averaged results produced by the “TTM-A” script.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/combined_results-ttm-b1.csv`: per-dataset per-horizon results produced by the “TTM-B1” script.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/combined_avg_results-ttm-b1.csv`: horizon-averaged results produced by the “TTM-B1” script.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/combined_results-ttm-b2.csv`: per-dataset per-horizon results produced by the “TTM-B2” script.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/combined_avg_results-ttm-b2.csv`: horizon-averaged results produced by the “TTM-B2” script.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/combined_results-ttm-e.csv`: per-dataset per-horizon results produced by the “TTM-E” script.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/combined_avg_results-ttm-e.csv`: horizon-averaged results produced by the “TTM-E” script.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/foundts_zeroshot_corrected_view.jpg`: screenshot/figure of corrected FoundTS table.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/foundts_leaderboard/foundts_zeroshot_corrected_view_avg.jpg`: averaged-view screenshot of corrected FoundTS table.

##### GIFT leaderboard evaluation bundle

- `notebooks/hfdemo/tinytimemixer/full_benchmarking/gift_leaderboard/README.md`: describes methodology and results for evaluating TTM on the GIFT-Eval leaderboard.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/gift_leaderboard/ttm.ipynb`: “quick start” notebook to run TTM models on the GIFT benchmark.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/gift_leaderboard/src/gluonts_data_wrapper.py`: adapters to represent datasets in the GluonTS format expected by GIFT tooling.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/gift_leaderboard/src/ttm_gluonts_predictor.py`: GluonTS predictor wrapper around TTM models.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/gift_leaderboard/src/utils.py`: shared utilities for the GluonTS/GIFT evaluation code.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/gift_leaderboard/result/config.json`: configuration used for the stored `all_results.csv`.
- `notebooks/hfdemo/tinytimemixer/full_benchmarking/gift_leaderboard/result/all_results.csv`: benchmark results table for GIFT evaluation runs.

##### Images

- `notebooks/hfdemo/tinytimemixer/images/ttm_moirai.png`: figure comparing TTM and Moirai used in docs/notebooks.

#### `notebooks/hfdemo/tspulse/` (TSPulse benchmarking bundles)

Top-level:

- `notebooks/hfdemo/tspulse/tspulse_repro_libs.txt`: pinned dependency versions used to reproduce TSPulse results (torch/transformers versions, etc.).

##### Anomaly detection benchmark bundle

- `notebooks/hfdemo/tspulse/anomaly_detection/README.md`: instructions to download TSB-AD datasets and reproduce benchmarking runs.
- `notebooks/hfdemo/tspulse/anomaly_detection/run_experiment.py`: main runner to evaluate anomaly detection modes (time/fft/forecast/ensemble), optional finetuning flags, and produce result CSVs.
- `notebooks/hfdemo/tspulse/anomaly_detection/triangulation_scoring.py`: script to compute “triangulated” scores across tuning/eval splits from produced CSVs.
- `notebooks/hfdemo/tspulse/anomaly_detection/utility/__init__.py`: package marker for the benchmark utilities.
- `notebooks/hfdemo/tspulse/anomaly_detection/utility/base_model.py`: base model interface used by the benchmark harness.
- `notebooks/hfdemo/tspulse/anomaly_detection/utility/datasets.py`: dataset loading/wrapping utilities for TSB-AD benchmark data.
- `notebooks/hfdemo/tspulse/anomaly_detection/utility/metrics.py`: metric computations used by the benchmark harness.
- `notebooks/hfdemo/tspulse/anomaly_detection/utility/model.py`: model wrapper(s) used for running anomaly detection modes.
- `notebooks/hfdemo/tspulse/anomaly_detection/utility/utility.py`: general helpers used across benchmark scripts.

Committed anomaly benchmark outputs (CSV references produced by the scripts):

- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-Tuning-time.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-Tuning-fft.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-Tuning-future.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-Tuning-ensemble.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-Eva-time.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-Eva-fft.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-Eva-future.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-Eva-ensemble.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-FT-Tuning-time.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-FT-Tuning-fft.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-FT-Tuning-future.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-FT-Tuning-ensemble.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-FT-Eva-time.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-FT-Eva-fft.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-FT-Eva-future.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-U-FT-Eva-ensemble.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-Tuning-time.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-Tuning-fft.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-Tuning-future.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-Tuning-ensemble.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-Eva-time.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-Eva-fft.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-Eva-future.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-Eva-ensemble.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-FT-Tuning-time.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-FT-Tuning-fft.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-FT-Tuning-future.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-FT-Tuning-ensemble.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-FT-Eva-time.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-FT-Eva-fft.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-FT-Eva-future.csv`
- `notebooks/hfdemo/tspulse/anomaly_detection/benchmarks/TSB-AD-M-FT-Eva-ensemble.csv`

##### Classification benchmark bundle

- `notebooks/hfdemo/tspulse/classification/README.md`: instructions for downloading UEA multivariate archive and running the benchmark script.
- `notebooks/hfdemo/tspulse/classification/config.json`: configuration used by the classification benchmarking script.
- `notebooks/hfdemo/tspulse/classification/full_benchmarking_script.py`: Python runner for classification benchmarking across datasets.
- `notebooks/hfdemo/tspulse/classification/full_benchmarking_script.sh`: shell wrapper to run the classification benchmarking script.
- `notebooks/hfdemo/tspulse/classification/tspulse_uea_classification_accuracies.csv`: committed benchmark output table of accuracies.

##### Imputation benchmark bundle

- `notebooks/hfdemo/tspulse/imputation/README.md`: instructions for running zero-shot and finetuned imputation scripts.
- `notebooks/hfdemo/tspulse/imputation/imputation_zeroshot.py`: script to run TSPulse zero-shot imputation and write results.
- `notebooks/hfdemo/tspulse/imputation/imputation_zeroshot.sh`: shell wrapper for zero-shot imputation.
- `notebooks/hfdemo/tspulse/imputation/imputation_finetune.py`: script to finetune TSPulse for improved imputation and write results.
- `notebooks/hfdemo/tspulse/imputation/imputation_finetune.sh`: shell wrapper for finetuned imputation.
- `notebooks/hfdemo/tspulse/imputation/utils.py`: shared utilities for loading data, masking, and scoring in the imputation scripts.
- `notebooks/hfdemo/tspulse/imputation/tspulse_zeroshot_imputation_results.csv`: committed output metrics for the zero-shot run.
- `notebooks/hfdemo/tspulse/imputation/tspulse_finetuned_imputation_results.csv`: committed output metrics for the finetuned run.

##### Search benchmark bundle

- `notebooks/hfdemo/tspulse/search/README.md`: explains the search evaluation setup for synthetic and real datasets.
- `notebooks/hfdemo/tspulse/search/datautils.py`: dataset wrappers for synthetic combinations and UCR/real data handling.
- `notebooks/hfdemo/tspulse/search/ucr_preprocessing.py`: preprocessing utilities for UCR dataset ingestion into the benchmark format.
- `notebooks/hfdemo/tspulse/search/benchmark.py`: end-to-end retrieval benchmark using TSPulse embeddings and FAISS index, outputs `results_*.csv`.
- `notebooks/hfdemo/tspulse/search/results_synth.csv`: committed retrieval metrics for synthetic dataset benchmark.
- `notebooks/hfdemo/tspulse/search/results_real.csv`: committed retrieval metrics for real dataset benchmark.

### `notebooks/tutorial/` (end-user tutorials)

- `notebooks/tutorial/install_tsfm.ipynb`: installation walkthrough for the repo/package and basic environment setup.
- `notebooks/tutorial/DataLoadingAndStatistics.ipynb`: introductory data loading and exploratory statistics on time-series datasets.
- `notebooks/tutorial/StatisticalModels.ipynb`: baseline statistical forecasting models and configuration examples.
- `notebooks/tutorial/LongHorizonForecast.ipynb`: long-horizon forecasting tutorial workflow (data prep, modeling, evaluation).
- `notebooks/tutorial/ttm_tutorial.ipynb`: TTM tutorial (forecasting, fine-tuning, evaluation).
- `notebooks/tutorial/ttm_tutorial_with_ans.ipynb`: TTM tutorial with “answers” (instructor/solution version).
- `notebooks/tutorial/ttm_channel_mix_finetuning.ipynb`: TTM fine-tuning tutorial focusing on enabling decoder channel mixing.
- `notebooks/tutorial/ttm_with_exog_tutorial.ipynb`: TTM forecasting tutorial including exogenous infusion features.

### `notebooks/thinklab/` (research/experimentation notebooks)

- `notebooks/thinklab/01_patch_tst_pretrain.ipynb`: pretraining PatchTST workflow (masked modeling / representation learning).
- `notebooks/thinklab/02_patch_tst_fine_tune.ipynb`: fine-tuning PatchTST workflow on downstream forecasting tasks.
- `notebooks/thinklab/03_patch_tst_inference.ipynb`: inference workflow for trained PatchTST models.
- `notebooks/thinklab/data/figures/patchTST.png`: PatchTST figure used in Thinklab notebooks.

### `notebooks/recipes/`

- `notebooks/recipes/energy_demand_forecasting/demand_forecast_zeroshot_recipe_minimal.ipynb`: minimal “recipe” notebook showing a zero-shot forecasting application using TTM.

### Shared notebook figures

- `notebooks/figures/patchTST.png`: shared PatchTST figure referenced by multiple notebooks.

---

## `tests/` (unit tests for `tsfm_public`)

These tests validate core toolkit behavior and model forward passes.

- `tests/__init__.py`: test package marker.
- `tests/util.py`: shared test helpers/utilities.

### Toolkit tests: `tests/toolkit/`

- `tests/toolkit/__init__.py`: package marker.
- `tests/toolkit/conftest.py`: shared pytest fixtures.
- `tests/toolkit/test_conformal.py`: tests conformal probabilistic processor behavior.
- `tests/toolkit/test_data_handling.py`: tests dataset loading via YAML configs (`load_dataset`).
- `tests/toolkit/test_dataset.py`: tests dataset windowing/padding logic (`ForecastDFDataset`, etc.).
- `tests/toolkit/test_get_model.py`: tests TTM model selection logic (`get_model`).
- `tests/toolkit/test_hf_util.py`: tests config registration helpers.
- `tests/toolkit/test_lr_finder.py`: tests LR finder utilities.
- `tests/toolkit/test_processor.py`: tests processor serialization/deserialization.
- `tests/toolkit/test_recursive_predictor.py`: tests rolling/recursive prediction wrapper.
- `tests/toolkit/test_service_util.py`: tests service packaging helpers (`save_deployment_package`).
- `tests/toolkit/test_time_series_forecasting_pipeline.py`: tests forecasting pipeline integration on DataFrames.
- `tests/toolkit/test_time_series_imputation_pipeline.py`: tests imputation pipeline behavior.
- `tests/toolkit/test_time_series_classification_pipeline.py`: tests classification pipeline behavior.
- `tests/toolkit/test_time_series_classification_preprocessor.py`: tests classification preprocessor.
- `tests/toolkit/test_time_series_anomaly_detection_pipeline.py`: tests anomaly detection pipeline (mode handling, score shape expectations).
- `tests/toolkit/test_time_series_preprocessor.py`: tests preprocessing (scaling, encoding, splits, feature construction).
- `tests/toolkit/test_util.py`: tests selection/splitting helpers.

### Model tests: `tests/models/`

- `tests/models/flowstate/__init__.py`: package marker.
- `tests/models/flowstate/hf_granite-flowstate-small_config.json`: saved config fixture used by FlowState tests.
- `tests/models/flowstate/test_modeling_flowstate.py`: FlowState forward pass and output shape tests.
- `tests/models/tinytimemixer/__init__.py`: package marker.
- `tests/models/tinytimemixer/test_modeling_tinytimemixer.py`: TinyTimeMixer forward pass and output shape tests.
- `tests/models/tspulse/__init__.py`: package marker.
- `tests/models/tspulse/test_modeling_tspulse.py`: TSPulse forward pass and output shape tests.

---

# Generated / local-only artifacts (present in this checkout, but not “source of truth”)

These are typically created by running tooling locally and are not meant to be documented as stable repo contents:

- `.venv/`: local Python virtual environment managed by `uv` (or other tooling).
- `.pytest_cache/`: pytest cache directory.
- `build/`: build artifacts (wheel/sdist outputs or intermediate build directories).
- `granite_tsfm.egg-info/`: setuptools metadata directory (generated during editable installs/builds).
- `tsfm_public/__pycache__/`: Python bytecode cache.
