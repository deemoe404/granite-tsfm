# IBM TinyTimeMixer (TTM) Model Deep Research Report

## Model overview and intended purpose

IBM TinyTimeMixer (TTM) is a family of **compact, pretrained time-series foundation models** designed primarily for **multivariate time-series forecasting** with strong **transfer learning** behavior—especially in **zero-shot** (no task-specific training), **few-shot** (small fraction of target training data), and **lightweight fine-tuning** (fast adaptation with limited compute). citeturn18view0turn1view0turn16view5

The paper frames TTM as a response to a practical gap in the emerging “time-series foundation model” ecosystem: many contemporary pretrained forecasting models (including those adapted from large language models) can do impressive zero/few-shot forecasting, but are often **computationally heavy**, **slow at inference**, and may neglect **cross-channel** and **exogenous** relationships that are central to real multivariate forecasting problems. citeturn1view0turn18view0turn19search21

TTM’s problem target can be summarized in operational terms:

- **Cold-start forecasting**: When a new target dataset has limited labels/history for model training, TTM aims to provide a usable forecast “out of the box” (zero-shot) and then improve quickly with a small amount of adaptation (few-shot fine-tuning). citeturn16view2turn13view0turn4view6  
- **Compute- and latency-constrained deployments**: TTM is explicitly positioned as “tiny” (starting at ~1M parameters) and runnable in **CPU-only** or modest hardware contexts. citeturn1view0turn4view6turn16view5  
- **Multivariate forecasting with exogenous drivers**: TTM distinguishes between **target channels** (to be predicted) and **exogenous/control channels** (drivers known or available across the forecast horizon), and includes explicit mechanisms intended to model these relationships during fine-tuning. citeturn4view0turn4view3turn13view0

Importantly, the paper formalizes multivariate forecasting as predicting future values \(Y\) for some subset of channels given a historical context \(X\), and explicitly defines **exogenous variables** as channels influencing targets with known or estimated values through the forecast horizon. citeturn4view0

Zero-shot, few-shot, and full-shot are treated as distinct operating modes:

- **Zero-shot**: evaluate directly on target data using pretrained weights (no training). citeturn16view2turn13view0  
- **Few-shot**: update only a small portion of weights (primarily the “head” in TTM’s refactored design) using a small fraction (e.g., ~5–10%) of the target training data. citeturn13view0turn4view6  
- **Full-shot**: fine-tune with the full training portion of target data, still leveraging the refactored design that freezes the backbone and adapts lightweight components. citeturn13view0turn16view7

## Architecture and design rationale

TTM’s core architectural bet is that strong transfer for forecasting can be achieved with **MLP-Mixer–style “mixing” blocks** and careful workflow refactoring—without depending on large, fully attention-based Transformers for the backbone. The paper describes TTM as being based on the lightweight **TSMixer** architecture, where mixing is accomplished via MLP blocks (within patches, across patches, across channels) interleaved with **gated attention** as a lightweight alternative to quadratic self-attention. citeturn4view0turn3view9turn20search28

### Multi-level refactoring: backbone, decoder, head, exogenous mixer

The paper defines a “multi-level” architecture with four main model components: (1) a TTM backbone, (2) a slim decoder, (3) a forecast head, and (4) an optional exogenous mixer. citeturn4view0turn5view3

Key points of this refactoring:

- The **backbone** is the main pretrained representation learner, built from efficient TSMixer-derived blocks. citeturn4view0turn13view0  
- The **decoder** uses the same general architecture family but is intentionally much smaller—about **10–20% of the backbone size**—to keep fine-tuning lightweight. citeturn4view0  
- The **forecast head** is a linear head producing future values from decoder outputs. citeturn4view0turn5view3  
- The **exogenous mixer** is an explicit mechanism for fusing known-future exogenous channels into the final forecast pipeline (described in more detail below). citeturn4view0turn4view3

This refactoring is directly tied to TTM’s workflow: during fine-tuning, the **backbone is frozen**, and the decoder/head are adapted to target-domain specifics (including channel correlations). citeturn13view0turn16view7

### Data flow and workflows (conceptual diagram)

Below is a compact, faithful “data-flow” abstraction of Figure 2 and the accompanying text:

```
Historical multivariate context X (channels c × context length sl)
   │
   ├─(per-channel instance normalization / scaling)
   │
   ├─Patching: X → patches (c × n × patch_len)
   │
   ├─Backbone (pretrained, typically channel-independent during pretraining)
   │
   ├─Slim decoder (fine-tunable; can enable channel mixing)
   │
   ├─Forecast linear head → preliminary forecasts Ŷ (c × forecast length fl)
   │
   └─(optional) Exogenous mixer:
         replace exogenous channels with known future values,
         learn lagged cross-channel effects via additional mixing,
         output final target-channel forecasts (c' × fl)
```

This structure is explicit in the paper’s component diagram and the written description of pretraining vs fine-tuning workflows. citeturn5view3turn13view0turn4view3

### Pretraining recipe: direct forecasting objective + channel-independent training

TTM pretraining is modeled as a **direct forecasting objective** (not masked reconstruction): the model is trained to predict future values over the forecast horizon using **mean squared error (MSE)** as the loss. citeturn4view1turn4view1

A distinctive pragmatic decision is that TTM is **first pretrained in a univariate / channel-independent fashion**: multivariate pretraining datasets are transformed into collections of independent univariate series, largely because different pretraining datasets have varying channel counts, making “universal” multivariate correlation modeling challenging during pretraining. citeturn4view1turn13view0

This sets up the fine-tuning stage as the place where cross-channel modeling is explicitly enabled (via decoder channel mixing). citeturn13view0turn7view0

### Backbone details: patching, multi-level adaptive patching, and mixing

TTM relies on **patching**, which the paper motivates as preserving local semantics, enabling longer effective history, and reducing computation. citeturn4view1turn13view0

To make small-capacity models work across heterogeneous datasets, the backbone introduces several mechanisms, the most important being **adaptive patching**:

- The backbone is organized into **L levels**, each with **M blocks**, where each block includes (i) a patch partition step, (ii) a vanilla TSMixer block, and (iii) a patch merging step. citeturn13view0turn4view2  
- Patch partition increases the number of patches while reducing per-patch hidden dimension, while patch merging restores shape; across levels, the number of patches is halved and patch dimension doubled. This “multi-scale” behavior is directly intended to improve generalization while staying small. citeturn13view0turn4view2  
- The paper emphasizes that adaptive patching is used **in the backbone** (not the decoder), because the decoder is explicitly designed to remain lightweight. citeturn13view0

### Multi-resolution pretraining: diverse resolution sampling and resolution prefix tuning

A central difficulty for time-series foundation models is that public datasets vary heavily in **sampling resolution**; TTM explicitly targets multi-resolution pretraining in a small model setting. citeturn1view0turn18view0turn13view0

TTM addresses resolution heterogeneity with two paired ideas:

- **Diverse Resolution Sampling (DRS)**: High-resolution datasets can dominate training because they contain more samples. TTM augments the training corpus by deriving lower-resolution variants from high-resolution series using strategies such as window averaging and decimation, with \(k\) chosen to match desired target resolutions (e.g., producing minutely and hourly datasets from a seconds-level base series). citeturn13view0  
- **Resolution Prefix Tuning (RPT)**: The model encodes the input resolution explicitly by mapping each resolution to an integer, embedding it into the hidden dimension, expanding across channels, and concatenating as a learnable prefix patch—so the model can condition on resolution without increasing core capacity. citeturn13view0turn16view7  

The paper’s ablations argue that resolution diversity/coverage materially affects performance and that DRS plus large pretraining data improves average zero-shot error; it also reports that adding a resolution prefix token improves performance, particularly when pretraining data is large and diverse. citeturn5view5turn13view0

### Fine-tuning: enabling channel mixing and modeling exogenous drivers

Fine-tuning keeps the **backbone frozen** and adapts the decoder/head. The paper states that the decoder can operate in channel-independent mode for univariate targets or with **channel mixing enabled** to capture cross-channel correlations in multivariate target data. citeturn13view0turn16view7

IBM’s Granite documentation connects this to the design intent: the pretrained Granite time-series model is trained in channel-independent mode “to be generally applicable,” and to capture inter-channel dependencies one should fine-tune and enable channel mixing in the decoder. citeturn7view0

For exogenous variables, TTM includes an explicit **exogenous mixer block**:

- Forecasts for exogenous channels are replaced by their **known future values** over the horizon.
- The resulting multichannel forecast tensor is patched into **overlapped windows** (stride 1) to learn lagged cross-channel dependencies.
- A TSMixer block with channel mixing is applied, followed by a linear head to produce final forecasts for target channels. citeturn4view3turn4view0

This mechanism is explicitly described as a practical requirement for industrial forecasting scenarios. citeturn4view3

## Open-source availability and licensing

TTM is “open” in a layered way: **code is open-source**, and **weights are released under different licenses depending on intended use**.

### Codebase availability

The primary public codebase for using and experimenting with Granite time-series foundation models (including TTM utilities, notebooks, and related components) is hosted in the entity["company","GitHub","code hosting platform"] repository `ibm-granite/granite-tsfm`, which is explicitly licensed under **Apache-2.0**. citeturn8view0turn1view3

The repository README also includes an “IBM Public Repository Disclosure” disclaimer about support/maintenance obligations, and shows ongoing releases (e.g., a “Latest” release entry dated Jan 2026). citeturn8view0

### Pretrained weights and license split

TTM weights are published via entity["organization","Hugging Face","model hub"] model cards in two main categories:

- **Research reproducibility weights**: `ibm-research/ttm-research-r2` are labeled as research-use for reproducing paper results, and the model card lists the license as **CC BY-NC-SA 4.0**. citeturn16view6turn5view2  
- **Enterprise/commercial-use Granite weights**: `ibm-granite/granite-timeseries-ttm-r1` and `ibm-granite/granite-timeseries-ttm-r2` list license **Apache-2.0**, positioned as enterprise-use Granite releases. citeturn16view5turn16view3turn18view0

IBM’s official research publication page for the NeurIPS paper explicitly distinguishes research-use weights from enterprise-use Apache-licensed weights and also points to the Granite TSFM repository for code. citeturn18view0

### Licensing and distribution summary table

| Artifact | What you get | License (as stated) | Intended usage positioning | Primary source |
|---|---|---|---|---|
| `ibm-research/ttm-research-r2` | Paper-reproducibility model weights organized by branches; research model card | CC BY-NC-SA 4.0 | Research-use / reproducibility | citeturn16view6turn14view0 |
| `ibm-granite/granite-timeseries-ttm-r1` | Granite TTM-R1 weights and model card | Apache-2.0 | Enterprise/commercial-friendly release | citeturn16view3turn5view0 |
| `ibm-granite/granite-timeseries-ttm-r2` | Granite TTM-R2 (and R2.1 branches) weights and model card | Apache-2.0 | Enterprise/commercial-friendly release | citeturn16view5turn2view0 |
| `ibm-granite/granite-tsfm` | Notebooks, tooling, utilities; Apache-2.0 repo | Apache-2.0 | Official open tooling path (with IBM disclosure) | citeturn8view0turn1view3 |

## Versions and model variants

TTM releases include both **paper-defined variants** and **Hugging Face “Granite” release series**. The naming can be confusing unless separated into: (a) *TTM-B/E/A in the paper*, and (b) *R1/R2/R2.1 releases and branch naming on model cards*.

### Paper variants: TTM-B, TTM-E, TTM-A, and TTM-Q

The paper describes three primary model sizes (plus a “Quick” variant used for secondary studies):

- TTM-Base (TTM-B): ~1M parameters, context length \(sl = 512\), patch length \(pl = 64\)
- TTM-Enhanced (TTM-E): ~4M parameters, \(sl = 1024\), \(pl = 128\)
- TTM-Advanced (TTM-A): ~5M parameters, \(sl = 1536\), \(pl = 128\)
- Quick TTM (TTM-Q): trained on a smaller data subset (~250M samples) with much shorter pretraining time citeturn4view4turn3view9

The same section reports that the (larger) pretraining setup for the primary variants uses a ~1B-sample corpus and takes ~24–30 hours on 6 A100 GPUs, while the Quick variant is reported as requiring ~4–6 hours. citeturn4view4turn4view4

### Granite releases: R1 vs R2 vs R2.1

The Granite Hugging Face model cards describe releases in terms of *training data scale* and *supported frequencies*:

- **R1**: trained on ~250M public training samples, supports minutely-to-hourly point forecasting, and is presented as an earlier release. citeturn16view3turn5view0  
- **R2**: trained on a larger pretraining dataset (~700M samples) and generally positioned as stronger than R1; still focused on minutely-to-hourly point forecasting. citeturn16view5turn16view3  
- **R2.1**: increases pretraining dataset size to ~1B samples and adds explicit support for **daily and weekly** resolutions; IBM also notes that R2.1 includes shorter context-length variants down to ~52 steps for weekly/daily settings. citeturn16view5turn16view4

### Mapping between paper naming and Granite context lengths

The Granite TTM-R2 model card explicitly maps paper variant names to context-length families:

- TTM-B → 512 context models  
- TTM-E → 1024 context models  
- TTM-A → 1536 context models citeturn16view2turn2view0

### Focused pretrained models: fixed context and forecast lengths

TTM is explicitly described as a **“focused pretrained model”** approach: rather than building one massive model supporting arbitrary context/horizon combinations, IBM releases multiple smaller pretrained models each tailored to a specific **(context length, prediction length)** setting. citeturn2view0turn14view0

The Granite TTM-R2 model card also documents the branch naming scheme as:
`<context length>-<prediction length>-<frequency prefix tuning indicator>-<pretraining metric>-<release number>` citeturn2view0turn16view1

### Version/variant comparison table

| Dimension | R1 series | R2 series | R2.1 series |
|---|---|---|---|
| Pretraining scale (stated) | ~250M samples citeturn16view3turn5view0 | ~700M samples citeturn16view5turn16view3 | ~1B samples citeturn16view5turn16view4 |
| Primary frequency focus | Minutely to hourly citeturn16view3 | Minutely to hourly citeturn16view5turn16view1 | Adds daily and weekly citeturn16view5turn16view4 |
| Typical context lengths emphasized | 512 (in early R1 releases) citeturn5view0 | 512 / 1024 / 1536 citeturn16view4turn14view0 | Includes shorter contexts down to ~52 (example cited by IBM) citeturn16view4 |
| Model-selection helper | via `get_model()` recommended citeturn5view0 | via `get_model()` recommended citeturn2view0turn16view1 | via `get_model()` recommended (IBM calls out its importance due to many variants) citeturn16view4turn16view1 |

### Context/forecast options in Granite R2 model cards (illustrative)

The R2 model card documentation explicitly references context-length families (512/1024/1536) and prediction-length families (commonly 96/192/336/720), with branch names listed for combinations and `get_model()` recommended for selection. citeturn6search9turn2view0turn14view0

| Context length | Common released horizons (examples) | Evidence |
|---|---|---|
| 512 | 96, 192, 336, 720 | citeturn6search9turn14view0 |
| 1024 | 96, 192, 336, 720 | citeturn6search9turn14view0 |
| 1536 | 96, 192, 336, 720 | citeturn6search9turn14view0 |

## Usage constraints, assumptions, and known limitations

TTM’s “tiny but effective” profile comes with explicit operational constraints documented in the model cards and IBM’s Granite docs.

### Per-channel normalization/scaling is mandatory

The Granite TTM-R2 model card states that users must **externally standard-scale data independently for every channel** prior to feeding it to the model (with a provided utility referenced as `TimeSeriesPreprocessor`). citeturn16view1turn2view0

This is not a cosmetic detail: if channels differ in magnitude and scaling is not applied consistently, both optimization and inference can degrade materially—particularly in multivariate settings where mixing across channels is enabled.

### Supported temporal resolutions (and what is not supported)

For the open Granite releases, IBM describes explicit frequency support:

- The open-source Granite TTM-R2 release supports **minutely and hourly** resolutions (e.g., 10 min, 15 min, 1 hour). citeturn16view1turn16view5  
- It is stated that other lower resolutions (e.g., monthly/yearly) are not supported in that version because a **minimum context length (512 or 1024)** is needed. citeturn16view1turn14view0  
- With R2.1, IBM states support expands to **daily and weekly**. citeturn16view5turn16view4

### Do not pad or upsample to fake a longer context

The Granite TTM-R2 model card explicitly recommends against “upsampling or prepending zeros” to artificially increase context length; it states doing so will impact performance. citeturn16view1turn14view0

This matters for practitioners who want to use very long contexts (e.g., thousands of timesteps): the official guidance suggests you should not rely on naive padding tricks to meet context requirements.

### Exogenous variables are not a pure “zero-shot” feature in the official Granite pipeline

IBM’s Granite fine-tuning page makes a sharp distinction:

- In the **zero-shot case**, the pipeline “can only handle datasets with id columns and one or more target columns,” and **advanced** use cases involving exogenous or categorical features “are not yet supported.”  
- In **fine-tuning**, you can specify additional columns (e.g., control/exogenous columns), and enable channel mixing in the decoder. citeturn16view0turn7view0

This aligns with the paper’s emphasis: TTM’s backbone is pretrained channel-independently; cross-channel and exogenous modeling is emphasized during fine-tuning via decoder mixing and the exogenous mixer. citeturn13view0turn4view3

### Tooling and library boundary: Transformers vs Granite TSFM

TTM usage is tightly connected to IBM’s Granite TSFM tooling. A public community thread from IBM Granite maintainers (Nov 2024) states that `TinyTimeMixerForPrediction` was **not yet part of the core Transformers library** at that time, and advises using the public repository instead. citeturn22view0

Separately, IBM’s Granite “Fine-tune Granite Time Series” documentation explicitly requires installing the Granite TSFM library and then using the Hugging Face Trainer workflow with the Granite model class. citeturn7view0

Given these signals, the **lowest-friction official path** remains: install and use the Granite TSFM library + Granite model cards + repository recipes. citeturn7view0turn8view0turn16view1

## Practical deployment and getting started

### Official starting points and primary references

The most “official-first” set of artifacts for a new deployment/research setup are:

- The NeurIPS TTM paper (architecture + evaluation + ablations). citeturn1view0turn19search21  
- Granite TTM-R2 model card (usage guidelines + `get_model()` + training data lists). citeturn16view5turn2view0  
- Granite TSFM GitHub repository (install options + notebooks + Apache-2.0). citeturn8view0turn1view3  
- IBM Granite documentation for fine-tuning (practical pipeline with channel mixing + control columns). citeturn7view0

### Selecting a model: `get_model()` strategy

IBM recommends using `get_model()` to automatically select an appropriate TTM variant based on **context length**, **prediction length**, and other preferences such as frequency-prefix tuning. citeturn2view0turn16view1

The model card documents `get_model()` parameters including a “force_return” option for cases when the requested configuration does not match an existing pre-trained model; options include returning a model requiring **zero padding** (“zeropad”), returning a model requiring **rolling** (“rolling”), or returning randomly initialized models that must be trained. citeturn16view2turn5view1

Because the same documentation also discourages padding/upsampling for performance reasons, “force_return=zeropad” should be treated as a last-resort compatibility option rather than a recommended best practice. citeturn16view1turn16view2

### Minimal workflow: zero-shot → few-shot → multivariate tuning

A pragmatic deployment pattern consistent with both the paper and IBM docs is:

1. **Prepare data** using the time-series preprocessor with scaling enabled; ensure you can build rolling windows of length equal to the model’s context length. citeturn7view0turn16view1  
2. **Run zero-shot** forecasting to establish a baseline quickly. citeturn16view2turn13view0  
3. **Freeze the backbone** and fine-tune the lightweight decoder/head:
   - In data-scarce contexts: few-shot (e.g., 5–10% of training data). citeturn13view0turn4view6  
   - In richer contexts: full-shot fine-tuning on all available training data (still freezing backbone). citeturn13view0turn16view7  
4. **Enable channel mixing** in the decoder for multivariate targets when target-channel interactions matter. citeturn13view0turn7view0  
5. **Enable exogenous/control variable handling** in fine-tuning when future values of driver variables are known/available. citeturn7view0turn4view3turn16view1

IBM’s Granite docs explicitly show a fine-tuning example where “decoder_mode” is set to a mix-channel setting and indices are passed for prediction vs exogenous channels, consistent with the architectural separation described in the paper. citeturn7view0turn4view3

### Lightweight pretraining as an option

Both the paper and the research-use model card emphasize that pretraining TTMs can be comparatively fast (relative to very large foundation models), and that pretraining scripts are released so users can pretrain their own models. citeturn4view4turn1view2turn14view0

This is relevant when your target deployment requires forecasting settings not covered by the released focused models (e.g., a much longer context length than any released variant).

## Applicability to hourly wind power forecasting with 36-step horizons and long context

This section evaluates fit relative to the scenario: **multivariate hourly wind power forecasting**, **forecast horizon ≈ 36 steps**, **desired context ≈ 4096**, and **exogenous weather inputs**.

### Where TTM aligns well

**Hourly resolution fit.** Granite model cards explicitly position TTM (R1/R2) for point forecasting from **minutely to hourly** resolutions (including 1-hour sampling), and add daily/weekly support in R2.1. Hourly wind power is therefore within the intended resolution band. citeturn16view5turn16view1turn16view4

**Pretraining data includes wind-related datasets.** The Granite TTM-R2 training-data list includes datasets labeled **Wind Farms Production** and **Wind Power**, among others. This does not guarantee specific downstream performance, but it does indicate that wind-related patterns appear in at least part of the public pretraining mixture used for R2. citeturn2view0

**Multivariate + exogenous support is directly addressed.** The paper’s exogenous mixer mechanism explicitly assumes future values of certain channels are known (or available) during forecasting, which matches the operational reality of wind power forecasting where numerical weather prediction (NWP) features are typically available as future inputs. citeturn4view3turn4view0

### Where there is a structural mismatch

**Context length 4096 is outside standard released contexts.** The focused-pretrained strategy means released models are tied to specific context lengths. Granite R2 commonly emphasizes 512/1024/1536 contexts (mapped to paper’s B/E/A), and IBM notes R2.1 introduces *shorter* contexts down to ~52 for weekly/daily—not longer contexts like 4096. citeturn16view2turn16view4turn14view0

**Padding/upsampling is discouraged.** Since the Granite model card discourages prepending zeros or upsampling to “virtually increase context length,” the naive workaround “pad to 4096” conflicts with official guidance. citeturn16view1turn14view0

### Practical workarounds for the 4096-context requirement

The following are engineering strategies inferred from TTM’s constraints and tooling—not direct IBM guarantees:

**Use the largest released context (1536) and shift the burden to feature design.** For hourly wind, 1536 steps ≈ 64 days of history, which already captures many seasonalities (diurnal patterns, synoptic-scale weather regimes). The remaining benefit of 4096 steps (~170 days) often relates to slower regimes, maintenance effects, or season transitions; these can sometimes be encoded via:
- longer-term rolling statistics (e.g., 7/30/90-day means/variances) as additional channels,
- calendar features (month-of-year, day-of-week),
- regime indicators derived from NWP summaries.

This aligns with the model’s strength in multivariate mixing during fine-tuning (decoder channel mixing + exogenous infusion), even if raw history must be truncated. citeturn13view0turn7view0turn4view3

**Adopt rolling/recursive horizon extension only when needed.** If your horizon were longer than the available focused model horizons, Granite provides a “rolling forecasts” capability, with the explicit caveat that rolling beyond ~2× the forecast length is not recommended. This constraint is more about horizon than context, but it matters for operational deployment design. citeturn16view1turn16view2

**Train or pretrain a custom TTM for 4096 context.** If a true 4096-step receptive field is non-negotiable, the most architecturally consistent path is to pretrain or train a custom model variant at that context length, using the released code/scripts. The paper and model-card materials emphasize that TTM pretraining is relatively fast compared to large foundation models, and the research model card explicitly positions pretraining as feasible within a day-scale workflow. citeturn4view4turn1view2turn14view0

### Horizon ≈ 36 steps: how to map to “focused” horizons

A 36-step hourly horizon is shorter than the common 96-step horizon family. Practically, two patterns are commonly used (implementation-dependent):

- Select a 96-step pretrained model and evaluate/use only the first 36 predictions (a common approach when models output a fixed horizon). The model-card ecosystem also notes that model selection is based on prediction length and context length. citeturn2view0turn16view1  
- Use `get_model()` selection behavior when providing a requested prediction length (some IBM model-card text suggests users can provide forecast lengths up to 720 and obtain a suitable model). citeturn14view0turn5view1  

For rigorous evaluation, it is important to ensure consistent horizon alignment with how your loss/metrics are computed (e.g., whether you measure on exactly 36 timesteps or on the model’s full emitted horizon).

### Exogenous weather variables: best-fit interpretation

TTM’s exogenous design assumes future values for exogenous channels are **known or available** through the forecast horizon. In wind forecasting, NWP forecast features are not “ground truth,” but they are **available inputs at prediction time**, so they naturally map to TTM’s notion of “exogenous/control” columns. citeturn4view0turn7view0turn4view3

Operationally, the IBM Granite docs also define a “control column” as an exogenous column whose values are assumed known into the future. This matches the NWP-as-input framing. citeturn7view0

A key caveat is that the IBM Granite pipeline notes exogenous/categorical features are not supported in pure zero-shot mode, so the realistic path for weather-feature infusion is **fine-tuning** (few-shot or full-shot) with the relevant exogenous/control columns enabled. citeturn16view0turn16view1

## Additional information needed to tailor model selection and configuration

To provide a precise “which model variant + which fine-tuning configuration” recommendation for your wind power application, the following concrete details materially affect the correct TTM setup:

- Sampling frequency (confirm hourly, and whether there are missing timestamps or irregular intervals). citeturn16view1turn16view5  
- Target definition: is the target **farm-level aggregate power**, turbine-level power, or multiple sites (multi-series with IDs)? (This affects whether you are modeling a multi-time-series dataset with id columns, consistent with IBM’s preprocessing pipeline.) citeturn7view0  
- Channel list grouped into: (a) target channels to forecast, (b) exogenous/control channels available over the horizon (e.g., NWP wind speed components, direction, temperature), and (c) static categorical features (site ID, turbine type). citeturn7view0turn16view2  
- Desired horizon exactly (36 steps) and whether you need **single-shot** 36-step prediction or rolling operation. citeturn16view2turn16view1  
- Desired context (4096) and the reason it is required (e.g., seasonal transitions vs slow drift), to decide whether truncation + engineered long-term channels is appropriate versus custom pretraining. citeturn16view1turn14view0  
- Input tensor conventions in your codebase (typical shapes are batch × time × channels or batch × channels × time), and whether you plan to use IBM’s TimeSeriesPreprocessor pipeline or a custom loader. citeturn7view0turn16view1