# PULSE Quality and Benchmark Standard

**Status:** normative evaluation and promotion specification.

## 1. Evidence before claims

Every quality claim must be traceable to a model hash, dataset manifest, evaluator version, configuration, hardware and raw metrics. A training loss, visual sample, successful export or passing unit test is not a model-quality benchmark.

PSNR is measured in decibels and is not a universal quality score. A target such as 35 dB has meaning only together with the exact reference data, color domain, preprocessing, resolution, crop policy and aggregation method.

## 2. Baseline hierarchy

Every candidate is compared with:
1. the original low-resolution input where meaningful;
2. a deterministic bicubic or other fixed spatial baseline;
3. a strong non-neural temporal/spatial baseline appropriate to the task;
4. the last approved PULSE model for that exact task and contract;
5. a leading publicly documented system only when a fair, legal and technically equivalent comparison is possible.

Never compare numbers produced by different color spaces, crops, scaling factors, scene splits or evaluators as if they were directly comparable.

## 3. Super-resolution metrics

Report at minimum:
- global PSNR in the declared color domain;
- mean SSIM with the exact implementation and range;
- scene-level PSNR and SSIM distributions;
- p10 scene-level gain;
- fraction of scenes with a regression;
- LPIPS or another declared perceptual metric where applicable;
- model parameter count and serialized package size;
- output parity between reference and exported runtimes.

Recommended additional diagnostics:
- edge/line preservation on a defined thin-feature subset;
- texture/frequency consistency without oversharpening;
- color and luminance error;
- halo, ringing and aliasing artifact review;
- temporal flicker, ghosting and disocclusion artifacts for sequence inputs.

Do not hide per-scene failures behind one global average.

## 4. Neural radiance denoising metrics

Evaluate against the paired converged reference render. Report:
- HDR-domain error with declared luminance/radiance normalization;
- PSNR and SSIM in explicitly declared linear or display-referred domains;
- perceptual metrics with tone-map/version declared;
- variance and residual-noise behavior;
- firefly suppression and highlight preservation;
- temporal stability and disocclusion recovery;
- performance by lighting/material category.

A denoiser that looks smooth because it erases fine lighting detail must not be described as better. Include image crops and quantitative categories for diffuse, glossy, shadow, indirect and emissive regions.

## 5. Frame-synthesis metrics

Report:
- interpolated-frame image error against the true intermediate frame;
- perceptual error and structural similarity;
- motion-compensated temporal consistency;
- artifact rate at occlusion/disocclusion boundaries;
- thin-object and particle failure rates;
- latency from the second real frame becoming available to the generated frame becoming presentable;
- real input frame cadence, generated frame cadence and dropped-frame rate separately.

Frame generation must be evaluated on variable motion and variable frame intervals. Do not equate synthetic output FPS with real game simulation/input FPS.

## 6. Statistical protocol

For every promoted architecture:
- run at least three controlled seeds when compute permits;
- use identical frozen scene splits and preprocessing for paired comparisons;
- bootstrap or otherwise estimate uncertainty at the scene/sequence level, not by treating correlated crops as independent samples;
- report mean, median, confidence interval and win/loss counts;
- preserve each seed's complete result;
- report all failed, unstable or incomplete runs.

A tiny numeric improvement with a confidence interval crossing zero is inconclusive, not a win. The minimum practically meaningful effect size must be stated before the experiment.

For a new dataset revision, keep an unchanged benchmark subset so model progress can still be compared against historical runs.

## 7. Multi-objective acceptance

A candidate may be promoted only if it meets all task-specific quality constraints and does not create unacceptable runtime regressions.

Default promotion logic:
- independent benchmark beats the incumbent by the pre-registered practical threshold;
- no unacceptable SSIM/perceptual regression;
- no unacceptable p10 scene or worst-category regression;
- no unacceptable temporal artifact increase;
- export parity and numerical stability pass;
- target device latency and memory budgets pass;
- sustained power and thermal budgets pass;
- compatibility and security checks pass.

A model may be accepted for a narrow device tier or task mode without being declared a universal upgrade. Device-specific specialization requires explicit compatibility metadata and fallback.

## 8. Runtime benchmark protocol

On physical devices, record:
- exact device model, SoC, GPU and driver;
- OS build, refresh rate, game/render resolution and quality settings;
- input resolution and output resolution;
- inference provider and precision;
- warm-up duration and measurement duration;
- P50, P90, P95 and P99 inference latency;
- full-frame critical-path latency, not only isolated kernel time;
- peak resident and GPU memory where measurable;
- memory bandwidth or traffic estimate when available;
- battery/power consumption under controlled conditions;
- thermal state at start and throughout the run;
- sustained performance after a long session;
- frame pacing, jank and dropped-frame data.

Use repeated runs and a device temperature stabilization procedure. Publish both short-burst and sustained results. A model that is fast for 30 seconds but throttles after 15 minutes is not a mobile success.

## 9. Required benchmark suite

Maintain a fixed suite with these strata:
- static high-frequency detail;
- slow camera movement;
- fast camera movement;
- independently moving objects;
- disocclusions and thin geometry;
- foliage, hair, wires and fences;
- particles and transparency;
- emissive and HDR highlight content;
- dark scenes and gradients;
- repeated patterns and moiré-prone textures;
- animation and deformation;
- variable frame timing and dropped inputs;
- low-memory and thermally constrained conditions.

Use both natural images and renderer-generated sequences. The test corpus must be independently held out and version-pinned.

## 10. Quality gates and failure states

Use explicit gate states:
- PASS: all required gates passed with valid evidence;
- FAIL: a required gate failed;
- INSUFFICIENT_EVIDENCE: required benchmark or hardware data is missing;
- INSUFFICIENT_TRAINING_SCALE: the experiment is too small to support promotion;
- INCOMPATIBLE: contract or runtime mismatch;
- NOT_RUN: no result exists.

A missing metric is not zero, and it is not a pass. A failed gate must not be bypassed by lowering a threshold after seeing the result. Any threshold change must be justified, versioned and applied to all relevant candidates.

## 11. Release evidence bundle

Every candidate package must retain:
- experiment record and model/checkpoint hash;
- dataset and split manifest hashes;
- full configuration and seed information;
- raw and aggregated task metrics;
- scene-level and category-level metrics;
- evaluator logs and evaluator version;
- export/parity report;
- runtime device matrix;
- power/thermal report;
- known limitations and rejected use cases;
- signing and package-integrity verification.

## 12. Claim policy

Allowed claims must be narrow and measurable, for example: "improved mean PSNR by X dB on benchmark revision Y under evaluator Z, with no measured SSIM regression." Avoid unsupported claims such as "20 times better", "35 dB guaranteed", "beats DLSS" or "works in every game."

Any public comparison to a commercial technology must specify title/scene, hardware, runtime version, settings, quality mode, resolution, frame pacing and measurement method. If equivalent conditions cannot be established, describe the systems separately instead of publishing a ranking.
