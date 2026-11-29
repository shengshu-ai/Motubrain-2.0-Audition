# Specification for High-Quality Embodied Data for World Models

**Data quality, distribution, and scale requirements for World Action Models (WAMs)**

| Item | Description |
| --- | --- |
| Document ID | WM-DQ-2026-001 |
| Version | V2.11 (consultation draft) |
| Revision date | 2026-11-25 |
| Prepared by | Motubrain Team, Shengshu Technology |
| Contact | [motubrain@shengshu.ai](mailto:motubrain@shengshu.ai) |
| License | [CC BY-NC-SA 4.0](../LICENSE) |
| Purpose | A specification for embodied data development and acceptance, open for industry consultation |
| Intended users | Data collectors, processors, annotators, dataset providers, model developers, and evaluators |
| Main data types | Egocentric human manipulation data (ego), data collected on physical robots, and handheld manipulation interface data (UMI-style) |

## Foreword

The value of embodied intelligence data depends on whether it faithfully, continuously, and traceably describes interactions between an agent and the physical environment and provides reliable learning signals. Training data for a World Action Model (WAM) must support both future world-state prediction and action generation consistent with those predictions. Data development must therefore center on the observation–action–outcome relationship, ensuring trustworthy individual interaction records, dataset coverage of relevant scenarios, and an effective scale usable for training.

This specification establishes coordinated requirements for **data quality, data distribution, and data scale**. Quality ensures reliable learning signals; distribution supports generalization across tasks, environments, and embodiments; scale supplies sufficient effective interaction experience. These dimensions must be developed together, using independent evaluation to establish evidence linking data improvements to model performance.

Prepared by the Motubrain Team at Shengshu Technology from its embodied data governance practice, this draft corporate technical specification is open for industry consultation. It gives collectors, processors, annotators, providers, and model users a shared quality vocabulary and acceptance basis. The main text defines data development and evaluation requirements. Appendices A and B list basic checks and execution rules, and specialized checks, respectively. Appendix C provides a dataset card, acceptance report template, status review reference, and minimal applicability configuration example; Appendices D and E provide an acceptance checklist and delivery requirements by data type. All appendices are informative. Conformity assessment depends on requirements and evidence for the declared use, rather than counts of checks or tools.

### How to use this specification

Different roles can follow the paths below to locate priority clauses and apply the appendix templates:

| Role | Priority sections | Recommended starting actions |
| --- | --- | --- |
| Data collectors | §§1, 4.1–4.6, 5.1–5.3, 7.1; Appendix E | Freeze clocks, calibration, authorization, naming, and distribution coverage plans for each data type and target use |
| Processors and annotators | §§2.5, 4.2–4.7, 7.6, 9.3; Appendices A, B | Preserve raw records and processing lineage; run automated checks and sampled annotation reviews |
| Dataset providers and deliverers | §§2.3–2.4, 4.8, 5–7, 9; Appendices C, D, E | Author a versioned applicability configuration (see Appendix C.4); deliver dataset cards, per-sample manifests, and acceptance reports by use |
| Model developers and evaluators | §§2.4, 3, 5.4–5.6, 6, 7.3, 8 | Separate training masks and scale accounting by supervision target, freeze training manifests, and validate gains with controlled evaluations |

## Contents

1. [Scope](#1-scope)
2. [Terms, conventions, and applicability configuration](#2-terms-conventions-and-applicability-configuration)
3. [Relationship between high-quality embodied data and WAM capabilities](#3-relationship-between-high-quality-embodied-data-and-wam-capabilities)
4. [Data quality requirements](#4-data-quality-requirements)
5. [Data distribution requirements](#5-data-distribution-requirements)
6. [Data scale requirements](#6-data-scale-requirements)
7. [Inspection, acceptance, and conformity assessment](#7-inspection-acceptance-and-conformity-assessment)
8. [Validating data contributions and model performance](#8-validating-data-contributions-and-model-performance)
9. [Delivery, versioning, and continuous improvement](#9-delivery-versioning-and-continuous-improvement)

- [Appendix A: Reference catalog of basic checks and execution rules](#appendix-a-reference-catalog-of-basic-checks-and-execution-rules-informative)
- [Appendix B: Reference catalog of specialized checks](#appendix-b-reference-catalog-of-specialized-checks-informative)
- [Appendix C: Dataset card and acceptance report template](#appendix-c-dataset-card-and-acceptance-report-template-informative)
- [Appendix D: Data quality and delivery acceptance checklist](#appendix-d-data-quality-and-delivery-acceptance-checklist-informative)
- [Appendix E: Delivery requirements by data type](#appendix-e-delivery-requirements-by-data-type-informative)
- [References](#references)

## 1 Scope

This specification defines embodied data requirements for training and evaluating world models, particularly WAMs. It covers collection design, raw recording, processing and conversion, annotation, dataset organization, quality inspection, delivery, and performance validation.

It primarily applies to ego, physical-robot, and UMI-style data for object manipulation and related mobile manipulation tasks. Pure navigation, legged locomotion, and similar tasks may follow the general principles but require additional state, contact, and task evaluation requirements. All three data types may contribute to training, but their observation capabilities, action sources, supervision targets, and transfer limitations must be declared separately.

| Data type | Main learning value | Usage limitations |
| --- | --- | --- |
| ego | Human manipulation processes, object interactions, task semantics, and environmental changes | Human hand trajectories are not equivalent to robot control commands; video-only data supports only the observation or auxiliary supervision targets it can substantiate |
| Physical robot | Robot states, control actions, execution feedback, and physical interaction outcomes | Distinguish control commands, target states, and measured states; declare embodiment, control mode, and latency |
| UMI-style | Manipulation trajectories, gripper behavior, and diverse environmental interactions recorded by handheld interfaces | Declare pose estimation, gripper measurement, action derivation, and robot mapping methods; recorded trajectories do not inherently satisfy the target robot's execution constraints |

UMI originates from research on the Universal Manipulation Interface. Here, “UMI-style” means handheld manipulation interface data with an explicit motion and gripper recording contract. [Research source](https://arxiv.org/abs/2402.10329)

Simulation, synthetic, and model-generated data may supplement other sources. Their origin, generation method, and validation results must be identified separately. They must not be presented as real-world recordings or counted toward real-world collection scale. Internet video alone does not automatically satisfy the embodied interaction data requirements in this specification.

## 2 Terms, conventions, and applicability configuration

### 2.1 Terms and definitions

| Term | Definition |
| --- | --- |
| World Model | A model of environmental states and their evolution, used for prediction, simulation, or decision support |
| World Action Model (WAM) | Here, a model combining future world-state prediction with action generation, without prescribing an architecture or training objective |
| Embodied data | Observations, states, actions, tasks, and outcomes recorded during interactions between an agent or operator and the physical environment |
| Episode | A continuous interaction record with traceable provenance and explicit time boundaries; the basic management and inspection unit |
| Segment | A continuous portion of an episode with a defined time range or task meaning |
| Action | A control command, target state, or derived motion quantity defined by a declared interface; these roles must be identified separately |
| State transition | A change in relevant states before and after an action; time anchors and control latency must also be specified |
| Training window | A continuous training sample extracted using a specified history length, prediction horizon, stride, and masking policy |
| Valid data | Data meeting quality, authorization, and continuity requirements for a declared training use and actually eligible for training |
| Deduplicated effective scale | Data available for a target training task after removing duplicate records and overlapping duplicate intervals under declared rules; this does not imply complete statistical independence |
| Distribution unit | A statistical unit defined by task, scene, object, embodiment, or their combination |
| Long-tail sample | An infrequent sample valuable for target capabilities, boundary conditions, or risk identification |
| Out-of-distribution (OOD) evaluation | Generalization evaluation under environments, objects, tasks, embodiments, or other conditions explicitly held out from training |
| Schema | An agreement on field names, types, units, structure, constraints, and versions |
| Data lineage | Provenance and version relationships among raw recordings, conversions, annotations, splits, and deliverables |
| Validity mask | A record of whether a signal, time interval, or training target is usable. Define validity separately for each supervision use. |
| Defect mask | Identifies intervals that demonstrably violate the requirements for a given supervision use and names the affected signals and targets. An interval retains this designation even if another use remains possible. |
| Sampling-exclusion mask | Identifies intervals left out under a declared sampling policy. Exclusion alone does not indicate a quality defect. |
| Audit mask | Identifies suspected anomalies or intervals requiring review. Until adjudicated, these intervals count as neither confirmed defects nor verified valid data. |
| Gating | Deciding whether data or windows may serve a declared use based on mandatory requirements, defect thresholds, and evidence completion |
| Gating reference axis | The time axis on which affected intervals are aggregated and training windows generated for a particular supervision use. Declare its clock, coverage, and the time interval represented by each sample. |
| Verification completion | Fulfillment of the declared inspection scope and method, distinguishing complete, partial, unverified, skipped, execution error, configuration error, and not applicable; see §7.2 |
| Acceptance status | The conclusion after aggregating mandatory checks and reviews for a declared use: satisfied, pending review, incomplete, or not satisfied; independent of program termination |

In the main text and appendices, IMU means inertial measurement unit; F/T or force/torque signals are quantities recorded by sensors or obtained through explicit calibration; FK means forward kinematics; and MBDF means Motubrain Data Format (see Appendix A). Component order for quaternions and other rotation representations, and coordinate transform direction, must be declared explicitly rather than inferred from field names.

### 2.2 Requirement language and document authority

“Shall/shall not” (and equivalent mandatory forms “must/must not”) denote a requirement; “should/should not” denote a recommendation; “may” denotes an allowed option. A pass means only that requirements within the declared scope are satisfied; it does not establish suitability for every task or guarantee model performance.

The main text sets the criteria for evaluation. Implementers shall establish a versioned **applicability configuration** for each intended use, specifying data types, mandatory modalities, metric definitions, thresholds, inspection methods, and evidence requirements. Appendices A and B list the operator IDs, catalog names, criteria, and evidence covered by this project's reference implementation. Implementers may use validated equivalent methods and shall supply the evidence required for the declared use. Authorization, complex physical consistency, task semantics, and model performance also require the independent evidence specified in the relevant sections. The references provide research and methodological background. See the [operator catalog](../catalog.yaml) for implementation variants and operator versions, and the [full-suite plan](../src/audition/suites/suite_all/plans/all.yaml) for the default plan.

### 2.3 Applicability configuration and threshold selection

Each applicability configuration shall include at least:

1. Target model use, tasks, and deployment conditions; data sources, devices, embodiments, and control modes.
2. Required and optional modalities; units, coordinate systems, time anchors, sampling frequencies, and action semantics.
3. Each metric's statistical objects, calculation method, threshold, comparison operator, minimum evidence, and inapplicability conditions.
4. Calibration data version, human reference judgments, false-positive and false-negative assessments, allowed measurement error, and scope.
5. Dataset distribution and effective scale targets, sampling plan, anomaly handling, and acceptance responsibilities.
6. A mapping from applicable main-text clauses to inspection methods and acceptance evidence, with reasons for inapplicable clauses.
7. The unified data view's semantic version, input object and capability requirements, field and stream bindings, and evidence links between native and processed data. Record storage formats, readers, and adapter versions separately in ingestion records; they do not define the applicability of semantic quality checks.
8. For each supervision use, specify mandatory checks, the objects affected by masks, the gating reference axis, interval mappings and denominators, limits on defect proportion and continuous duration, and the effect of sampling exclusions on the amount actually used.
9. Full or sampled verification scope, sampling completion criteria, handling of unverified and review items, and the primary gating and supplementary checks for each quality phenomenon, avoiding double counting or conflicting rules.

Thresholds shall reflect device accuracy, task speed, critical-event duration, and model training windows. Define time, pixel distance, physical distance, and angle separately. Image thresholds shall state resolution, bit depth, color space, and distortion treatment. Distinguish measurement error from an agreed acceptance margin: the former derives from data precision or measurement error; the latter from the user's explicitly agreed use and permitted deviation. An acceptance margin must not be described as device measurement accuracy or a physical safety margin. For both, record the value, unit, applicable quantity, basis, and configuration version. Successful computation does not verify the basis of a tolerance. Preserve original configurations and historical reports after changes, recalculating or reinspecting affected scope; do not derive tolerances solely from a target pass rate. See §4.6 for original limits versus acceptance boundaries in joint-state envelope checks.

Source authenticity, usage authorization, required modalities, action semantics, data lineage, and split isolation must not be waived by adjusting numeric thresholds or omitting checks. The configuration shall cover every applicable main-text requirement; choosing only easy-to-pass checks cannot establish conformity.

Define pass conditions for every applicable requirement. Where detectors yield only candidate anomalies, also define insufficient-evidence states and review workflows. Keep threshold calibration and method validation appropriately separate from final acceptance samples, and report applicable scenarios, reference ground truth, false positives, and false negatives. Before comparing quality metrics across organizations, confirm that configurations, denominators, and inspection methods are comparable.

For video-only, single-camera, or force-sensor-free data, identify absent modalities and inapplicable items. A missing signal declared mandatory must not be marked not applicable. Applicability depends jointly on data type, supervision objective, and delivery agreement; a missing sensor or inability to inspect does not waive an existing commitment.

### 2.4 Training uses and applicable requirements

Declare data use before inspection. The table distinguishes supervision conditions, not quality grades. The same record may pass for one use and fail for another.

| Declared use | Required data and evidence | Conditional requirements |
| --- | --- | --- |
| Observation prediction or representation learning | Provenance, permitted use, continuous observations, timing information, defect masks, and data lineage | Check text when it is used for conditioning. Ground-truth actions, hand poses, or force measurements are not required when these modalities are absent. |
| Action supervision or action-conditioned prediction | The applicable items above, plus action definitions, sources, validity, required observations or states, and spatiotemporal action–outcome correspondence | Validate derived-action methods; provide calibration or sensor evidence where geometry or contact supervision is needed |
| Joint video and action supervision | Video and action requirements met within the same valid window, with consistent cross-modal mapping | Samples unsuitable for joint supervision may serve another declared target. Set supervision masks and report scale separately for each use. |

Every use shall implement quality, distribution, scale, split, and delivery requirements. Explain when task descriptions, actions, embodiment geometry, or additional sensors are inapplicable. Narrowing the declared use must not make data that violates the original delivery agreement count as qualified for its original use.

### 2.5 Unified temporal data view and format decoupling

Define quality requirements in terms of content and semantics. Semantic quality checks shall not depend on file extensions, container layouts, or a particular intermediate storage format. When adapters provide semantically equivalent objects from different formats, use the same methods and verdict rules. Ego, physical robot, and UMI describe data types; operator applicability depends jointly on declared use, required modalities, signal semantics, and evidence conditions.

Temporal structure is the backbone of embodied interaction data, supplemented by static or interval context such as calibration, robot models, units, coordinates, provenance, and task definitions. Do not reduce every object to equal-length two-dimensional arrays at one frequency. Static assets also require appropriate structural, numerical, and semantic checks.

#### 2.5.1 Responsibilities of ingestion, data views, and quality inspection

| Layer | Responsibility | Outputs and boundaries |
| --- | --- | --- |
| Ingestion and format adaptation | Read MCAP, LeRobot, HDF5/H5, or other declared formats; validate container structure and readability; parse fields, streams, indices, and original evidence | Unified objects, capability inventory, field bindings, ingestion errors, and provenance; declare supported formats separately by adapter version |
| Unified data view | Provide logically named timelines, signals, frames, annotations, calibrations, validity, and cross-axis mappings, with interval or chunk access | Preserve native sampling and semantics; no mandatory conversion or materialization into one format, or default resampling of all streams to one frequency |
| Data quality inspection | Check finiteness, continuity, synchronization, motion, vision, tasks, and other conditions against object and capability requirements | Measurements, verdicts, evidence, and affected intervals; no direct source-container parsing or storage-format-based selection of semantic rules |
| Aggregation and use decisions | Aggregate check results against the declared use and its mandatory requirements. Resolve warnings, defects, and incomplete items. | Record completion rate, quality verdict, masks, and use restrictions separately. Successful ingestion alone does not qualify data. |

Container parseability and file completeness still require inspection, but belong to ingestion validation. Adapters handle format differences; removing these checks does not achieve meaningful decoupling. Authorization, annotation semantics, and task outcomes also require appropriate source or independent reference evidence; numeric time series alone are insufficient.

#### 2.5.2 Unified input data objects

| Data object | Required content | Main checks supported |
| --- | --- | --- |
| Episode and asset inventory | Interaction ID, raw-record links, asset roles, content identifiers, and required metadata | Completeness, pairing, deduplication, lineage, and delivery |
| Timeline | Native timestamps, clock domain, units, source indices, timestamp provenance, and sampling declarations; explicitly label axes inferred from nominal frame rate | Monotonicity, sampling gaps, actual frequency, common time range, synchronization |
| Numeric signals and states/actions | Values or chunk iteration, shapes, associated timelines, units, coordinate systems, channel meanings, and state/control/derived-action roles | Finiteness, valid coverage, jumps, limits, dynamic range, action consistency |
| Video and audio | Readable frames or samples, times or indices, encoding and resolution declarations, asset roles, and decoded scope | Decoding completeness, exposure, freezing, visual change, audio, cross-modal comparison |
| Annotations and events | Text, classes, participants, intervals or event times, referenced axes, provenance, confidence, and review basis | Instruction coverage, task boundaries, event–signal correspondence, outcomes, risk review |
| Calibration and model context | Intrinsics/extrinsics, imaging models, transform direction, validity intervals, robot/skeleton definitions, ranges, and limit sources | Geometry validity, projection, motion envelopes, sensor baselines |
| Validity and processing records | Flags, intervals, and processing versions for missing, invalid, interpolated, filled, estimated, and repaired data | Distinguish genuine valid data from processed values, measure coverage, verify processing fidelity |
| Cross-axis mapping and ingestion evidence | Source-to-target axis correspondence, errors and coverage gaps, original stream registration, declared and observed counts, and structural check results | Cross-modal alignment, mask mapping, message and sample completeness, and tracing back to source records |

Logical object names do not prescribe filenames. Distinguish raw and processed data. Adapters must not turn missing evidence into “verified” evidence or silently sort timestamps, fill zeros, discard anomalies, or erase duplicates and dropped frames. Necessary sorting, unit conversion, or resampling shall be explicit processing, recording original values, transformations, and reinspection evidence.

Native reading and conversion shall preserve source order, available native timestamps, and clock semantics, linking every processed sample to its source record, index, or traceable matching relationship. Label log time, sensor time, and inferred time separately; log time must not masquerade as unavailable sensor time. Record inputs, outputs, methods, parameters, and affected scope for sorting, resampling, interpolation, deduplication, and video timestamp correction. If original values or mappings cannot be preserved, mark affected native continuity and synchronization checks unverified. Diagnostic truncation shall record actual scope and reason per stream; partial outputs must not be accepted as complete outputs.

#### 2.5.3 Capability declarations and consistency validation

Every semantic quality check shall declare required objects, shape and semantic constraints, timelines, validity requirements, and full or sampled inspection scope. Finiteness checks need numeric values and validity semantics; sampling-gap checks need native timelines; projection checks additionally need camera models, transforms, and projected objects. The existence of a temporal array does not make every check executable.

The adaptation layer shall distinguish “truly absent,” “present but unbound,” “unsupported by the reader,” “readable but insufficiently evidenced,” and “read failure.” For specification acceptance, missing, unbound, or unsupported required fields, files, timelines, or other objects shall produce missing/insufficient-evidence warnings (`warn`), reasons, and affected requirements. Mark unperformed work unverified and preserve measured scope for inspected portions. If required verification cannot be completed, acceptance for that use is incomplete; a warning cannot authorize release. Mere absence does not automatically isolate the whole record. Confirmed absent objects still count toward asset-completeness omissions, but a missing-evidence warning is not confirmed illegal values or corruption.

This describes acceptance after evidence review; it does not imply that all raw operator reports already return `warn`. Preserve actual raw statuses, reasons, and evidence. Some implementations may currently return fail, execution error, or not applicable. At acceptance, review reasons and configuration under §7.2 and record verification and acceptance states separately, without overwriting raw results or treating missing evidence as confirmed corruption.

Where no applicable implementation can be selected or prerequisites block inspection, record skipped and the reason. Missing implementation does not make a requirement inapplicable. Inapplicability must follow the previously declared use, modalities, and conditions; inability to inspect does not waive a commitment. None of these situations counts as pass or complete. If original evidence does not accompany processed artifacts, link traceable source-check results or supplemental evidence rather than inferring that the source object never existed.

Provided objects that are empty, corrupt, non-finite, temporally reversed, length-inconsistent, or outside declared thresholds shall be recorded as confirmed defects under the relevant criteria, without downgrading them because other items are missing. Tool, permission, resource, or dependency failures are execution errors; invalid inspection configuration is a configuration error. Neither is a data defect. Record object availability, verification completion, and acceptance status separately under §7.2.

Given equivalent times, values, validity, and context, semantic checks on different storage representations shall produce consistent conclusions and equivalent evidence under the same configuration. Adapter validation shall cover units, coordinates, clock domains, missing and duplicate data, non-finite values, variable-length streams, and cross-axis mappings. Declare numerical tolerances in advance. If encoding or lossy processing changes content, shared provenance alone does not establish equivalent input.

The “input data objects” columns in Appendices A and B define dependencies, not a claim that any tool has completed unified-view adaptation. List implementation coverage, adapter support, status mappings, and validation separately in versioned implementation documentation and inspection reports. A storage implementation must not become a specification-wide restriction. If tool output differs from acceptance requirements, preserve raw results and record blocked requirements from actual evidence under §7.2; do not infer that missing objects were verified or motion exceeded limits.

## 3 Relationship between high-quality embodied data and WAM capabilities

### 3.1 From interaction records to prediction and action

WAMs learn future changes and corresponding actions from historical observations and task conditions. DreamZero illustrates the potential of joint video/action modeling for transfer across tasks, environments, and embodiments. Its results apply to specific models and experimental settings, not a universal performance guarantee for WAMs. [World Action Models are Zero-shot Policies](https://arxiv.org/abs/2602.15922)

Accordingly, reliable interaction records are central to WAM data development: temporal misalignment breaks action–outcome correspondence; coordinate or scale errors distort spatial change; incorrect instructions and outcome labels contaminate supervision; broken long sequences weaken learning of multistep processes. Clear images are only one condition and cannot replace cross-modal consistency or evidence of real physical interaction.

### 3.2 Coordinated requirements across three dimensions

| Dimension | Core question | Development focus | WAM validation direction |
| --- | --- | --- | --- |
| Quality | Is each record trustworthy, continuous, and learnable? | Authentic sources, spatiotemporal alignment, action semantics, physical plausibility, consistent annotations, traceability | Action-conditioned prediction error, action execution consistency, long-sequence stability |
| Distribution | Are target capabilities and necessary variation covered? | Coverage and proportions of tasks, scenes, objects, embodiments, interaction states, difficult conditions | Unseen environment/object/task performance, long-tail success, cross-embodiment transfer |
| Scale | Is experience sufficient and not inflated by duplication? | Qualified, deduplicated duration, trajectories, transitions, windows, and support per unit | Sample efficiency, data scaling curves, marginal benefit, capability retention |

Quality underpins broader distribution and larger scale; distribution determines the capabilities new data covers; scale ensures sufficient learning support for each capability. More low-quality records, repeated collection in one scene, or repeated training does not directly prove more effective experience. Report all three jointly; unvalidated weighted scores or product formulas should not replace them.

Open X-Embodiment provides research evidence for cross-embodiment integration and transfer; DROID demonstrates the value of diverse real-robot scenes for policy performance and generalization. They support diversity in data development but do not directly establish this specification's acceptance thresholds. [Open X-Embodiment](https://arxiv.org/abs/2310.08864), [DROID](https://droid-dataset.github.io/)

### 3.3 What makes good embodied data

Good embodied data **provides trustworthy interaction evidence for the declared learning objective, with sufficient coverage and effective experience in target scenarios**. Individual records shall be authentic, complete, spatiotemporally consistent, and semantically clear. Datasets shall offer use-appropriate diversity, effective scale, and independent evaluation conditions.

| Characteristic | Requirement | Evidence |
| --- | --- | --- |
| Trustworthy provenance and justified use | Clear sources and authorization; distinguish real, simulated, synthetic, and estimated labels | Provenance statements, usage scope, collection records, lineage |
| Complete and usable records | Readable required modalities, explicit omissions and processing changes, reconstructable valid interaction intervals | Asset inventory, completeness checks, valid intervals, change records |
| Spatiotemporal and causal consistency | Corresponding observations, states, actions, outcomes; explicit timing, units, coordinates, calibration | Synchronization and calibration evidence, action definitions, errors, coverage |
| Observable critical processes | Objects, contact, and outcomes discernible for target supervision; continuous critical events | Usable viewpoints, critical-event coverage, affected intervals |
| Accurate, unambiguous annotation | Instructions, stages, participants, and outcomes match actual events; explicit estimates and unknowns | Annotation guidelines, references, reviews, error rates |
| Distribution suited to target capabilities | Cover tasks, scenes, objects, embodiments, difficult conditions; support critical combinations | Grouped and joint coverage, long-tail support, uncovered items |
| Effective scale without inflated statistics | Account for scale by quality, use, and deduplication; continuous windows actually usable for learning | Deduplicated valid duration, independent sessions, valid windows, use allocation |
| Traceable use and verifiable effects | Reproducible training selection, isolated splits, independent evidence for performance claims | Versions, training manifests, split rules, controlled evaluations or explicit unverified claims |

High-quality embodied data shall accurately record what occurred, including success, failure, retries, takeovers, and recovery. Distinguish task failure from data corruption. Authentic, interpretable failures can support dynamics prediction, failure detection, and recovery learning; suitability for behavioral imitation depends on objectives and labels.

Clear images, high task success, or many collection hours alone cannot prove quality. Evaluation shall address reliable learning signals, target coverage, sufficient effective experience, and transparent limitations together.

The claim that “high-quality data improves WAM performance” shall be testable: under comparable models, training budgets, and independent evaluations, assess how quality improvements, distribution gaps filled, and effective scale growth contribute to prediction, control, and generalization. High-quality embodied data is an important foundation for reliable learning; actual gains also depend on model capacity, training method, and target tasks.

## 4 Data quality requirements

### 4.1 Provenance, authorization, and traceability

Record data sources, collector identity or anonymous ID, device IDs, collection time and method, authorized usage scope, and version. Distinguish real collection, simulation, synthesis, automatic annotation, and human revision. Data with fabricated provenance, confused action-label sources, or unverifiable usage authorization shall not enter the corresponding training or release workflow.

Establish sensitive-information identification, necessary de-identification, access controls, and review records appropriate to usage and delivery scope. Authorization and privacy review are admission conditions across collection, processing, and delivery. Include de-identification's effects on manipulation regions, visual occlusion, and supervision information in quality evaluation.

### 4.2 Structural, modality, and metadata completeness

Provide unique episode IDs, raw-record links, file inventories, integrity checksums, modality descriptions, and processing versions. Supply task, outcome, and calibration information as required by use, explicitly marking inapplicable items. Required files shall be readable and required declared intervals fully decodable. Timestamps, frame counts, shapes, indices, and metadata shall agree.

Verify that video, state, and action streams originate from the same collection session and corresponding interval, with correct camera roles, left/right end-effector assignments, and channel bindings. Matching filenames, lengths, or motion correlations alone cannot prove correct pairing. For repeated tasks or similar trajectories, cross-check source IDs, binding manifests, and independently visible events. Check referenced source sessions, intervals, and channels across deliverables, preserving evidence of cross-episode or left/right mismatches. Insufficient pairing evidence requires review; incomplete mandatory pairing verification cannot count as qualified for that use. Correlation candidates are not confirmed mismatches.

Label missing, invalid, interpolated, padded, and model-estimated values separately. Zeros or repeated frames must not conceal missing data, and successful conversion alone does not establish quality. Scan all required numeric values declared valid for finiteness. Checking a few rows cannot establish the absence of NaN or Inf elsewhere. Reconcile coverage against an inventory of logical objects for states, actions, and related numeric assets. Record the objects and element counts expected and checked, and explain omissions. The scan may run in blocks. Dedicated checks may cover static numeric objects such as calibration, provided they appear in the same coverage inventory. Verify the validity mask declaration and its correspondence to the data. Masks must not be rewritten after inspection to conceal anomalies.

### 4.3 Temporal synchronization and causal correspondence

Preserve native collection timestamps and declare clock sources, units, synchronization, drift compensation, and resampling mappings. Check camera-to-camera synchronization, camera-to-state synchronization, and action-command/measured-response correspondence separately. Equal frame counts do not prove synchronization.

Camera timestamps shall identify exposure, capture, or reception time. Record relevant parameters or measurement limitations when rolling shutter or other effects influence critical-event timing accuracy. Modalities may retain different native rates; acceptance verifies time mappings and target-window coverage rather than equal frame counts.

Action records shall state time anchors for command issuance, control effect, or state transitions, with available latency evidence. Preserve derivation methods for state-derived actions. Action/state counts and corresponding intervals shall follow the declared interface, without requiring every action representation to have the same count as state frames.

Inputs for a decision at time t must not contain future information unavailable at deployment. Future observations may be prediction targets or explicitly documented offline label sources, but must not masquerade as online inputs. Audit the information scope used by interpolation, smoothing, and labeling. Record input field provenance, processing windows, availability times, and prediction-target boundaries. Separate labels using future samples from online-available inputs. Missing processing lineage means unverified; timestamps no later than the decision time alone do not prove absence of future-information leakage.

Report quantiles of time offsets, the proportion exceeding tolerance, the longest continuous gap, and the critical events affected. Training windows must not cross unexplained recording breaks or backward time jumps. Preserve the original records and mappings when masking or trimming is necessary.

For signals at different sampling rates, build traceable alignment using native timing and report errors, valid coverage, and unmatched intervals. Alignment and resampling shall preserve the semantics of continuous values, discrete states, rotations, and events. Out-of-tolerance intervals must not count as valid synchronized supervision.

### 4.4 Spatial calibration and physical consistency

This section applies to uses involving poses, projection, 3D geometry, or spatial fusion across sensors.

Specify coordinate systems, length and angle units, axes, handedness, rotation representations, and transform direction. Camera intrinsics/extrinsics shall match the device, resolution, imaging model, and collection period. Reconfirm calibration applicability after installation changes.

Check both mathematical validity and observation consistency. An invertible rigid transform does not establish correct extrinsic direction. Results derived from one estimation chain are not independent verification. Reprojection shall use traceable 3D–2D correspondences and report valid observation coverage. First check direction against declared source/target frames and the transform chain, then validate against aligned independent observations. FK may provide a 3D reference only with correct embodiment, base, and camera relationships. Comparing in-frame projection rates for forward and inverse transforms yields direction-error candidates only, not sufficient failure evidence. Confirm a declared-direction mismatch only with sufficient independent correspondences, synchronization, imaging model, observation count, and predefined error criteria. If neither hypothesis explains observations or evidence is insufficient, request review rather than automatically inverting or rewriting extrinsics.

Express 2D errors in pixels or image-normalized units, and 3D errors in declared physical units. Convert between them only with explicit depth, geometry, and error-propagation conditions. Set joint, end-effector, and gripper envelopes for the relevant device and task; do not interchange human-hand, UMI-trajectory, and physical-robot limits.

### 4.5 Observation quality and visibility of critical interactions

Inspect video decodability, frozen frames, exposure, blur, compression distortion, occlusion, and actual sampling cadence. Evaluation should focus on end effectors, objects, contact regions, and critical events, rather than relying solely on whole-frame mean brightness or whole-clip anomaly rates.

Distinguish device faults from genuine difficult conditions. Natural occlusion, low light, stationary waiting, and stable grasping may belong to the target distribution; assess them against task objectives. For multiple cameras, report critical-event observability in at least one usable view where possible.

Inspection plans shall cover critical stages and events. Checks requiring adjacent samples, including continuous freezing, gaps, cadence, and longest anomaly duration, shall by default cover the complete declared interval in acceptance mode. Streaming chunks may be used while preserving adjacency across chunks. Sparse independent frames cannot replace continuity verification. For metrics allowing sampling, such as exposure and sharpness, use a predefined stratified plan spanning the beginning, middle, end, and known critical events, stating the conditions for statistical inference.

Completing a declared, applicable sampling plan may count as “complete (sampled),” recording sampling units, strata, counts, temporal coverage, and inference scope. It does not mean every frame passed. A prefix-only full-inspection run, unfinished sampling plan, or uncovered critical stage is partial completion with a warning; mandatory acceptance remains incomplete. Prefix mode is for quick diagnosis only. Preserve candidates and confirmed defects, but infer whole-clip exceedance from local anomaly rates only with a justified sampling basis. Neither full nor sampled inspection can claim verification beyond directly inspected or validly inferred scope.

Spatial resolution and sampling frequency shall suffice to identify target events. Validate the effects of downsampling, cropping, denoising, and compression on contact instants, fast motion, small objects, and long-sequence continuity. There is no universal 30 Hz requirement.

For depth maps or point clouds, declare scale, coordinate system, valid range, invalid values, and measured or estimated provenance. Check omissions, outliers, and cross-modal registration. Derived data such as monocular depth estimates shall record scale basis and uncertainty and must not be delivered as directly measured ground truth.

### 4.6 Action, state, and contact signal quality

Check action/state validity, continuity, ranges, index correspondence, and continuous anomalous intervals. Per-frame envelope checks may report abnormal frame counts, rates, and longest runs. Acceptance based on actual duration additionally requires real timelines and interval support; frame counts are not seconds. Preserve commands and measured states separately. Large commanded motion with little displacement may result from blocked contact and does not alone prove incorrect labels.

For derived actions, record coordinate transformations, differencing intervals, filtering, clipping, and compensation methods. When smoothing or clipping values, retain the originals, processing parameters, and a mask of changes. Verify whether the operation altered endpoints, contact events, or dynamic characteristics.

Label action supervision derived from hand poses or inter-finger distances as estimated. Declare the extraction method, validity mask, and mapping error. Such labels must not be presented as measured robot controls. Hand observations that fail inspection cannot yield trusted action labels. The accompanying video may still be evaluated against independent observation-quality requirements.

Where IMU, force/torque, tactile, or chassis signals exist, inspect bias, noise, saturation, drift, and timing alignment. Claims of contact-dynamics supervision shall state observable evidence and limitations. Data without corresponding sensors must not claim directly measured force or tactile ground truth.

Contact force inferred from motor current, drive-side torque, joint effort, or gripper opening shall be labeled a proxy or estimate, recording original quantities, units, transmission and geometry mappings, calibration data, and error bounds. Uncalibrated drive torque must not be labeled fingertip force in newtons or used for universal cross-device force thresholds. Force/torque bias and drift apply only with clear units, contact state, and gravity-compensation conventions. Stationary does not mean contact-free, and drive-side no-load readings are not automatically F/T sensor zero bias.

Stationarity, low speed, and holding an object are interaction states, not inherent defects. Use task phase, participating components, and independent evidence to distinguish normal states, use mismatch, and device faults. Record sampling-policy exclusions separately from actual defects; reduced sampling weight does not mean corruption.

Evaluate motion according to physical meaning and representation, accounting for sampling rate, noise, and processing. Do not combine incomparable translation, rotation, or differently unitized signals into one numerical verdict. Rotation jumps should use geodesic angles between relative rotations and actual time intervals; component differences are diagnostics with stated limitations. Validate state-derived actions by representation: Euclidean increments against adjacent state differences, pose increments by transform composition. Actual control commands need not equal measured state differences.

Relative outlier scores based on a clip's median and dispersion generate candidates only. They cannot independently prove physical violations or plausible absolute change throughout the clip. For gating, provide a device/dataset baseline calibrated on independent data, its scope, and a lower bound on change with clear units or scale; record how degenerate baselines are handled. Near-zero dispersion must not amplify tiny numerical errors. Hard workspace and joint limits require traceable provenance. List measurement tolerances or agreed acceptance margins separately under §2.3; a relaxed pass does not mean original limits were never exceeded. Quantiles cannot replace a declared maximum-value constraint.

Joint-state envelope checks shall preserve both original limits and acceptance boundaries. With an outward absolute tolerance, position boundaries are “lower limit minus tolerance through upper limit plus tolerance”; velocity and torque boundaries are their respective absolute limits plus tolerance. Declare comparison operators, units, and physical quantities in the configuration. A position acceptance margin does not automatically apply to velocity, torque, or control commands. Without a configured tolerance, no allowed exceedance may be assumed. Reports shall separately record the original limit source, model and joint-mapping versions, units and zero-reference basis, measurement error or acceptance margin and its rationale, reporting exceedance magnitude and affected scope relative to original limits as well as the verdict relative to acceptance boundaries. An original-limit exceedance does not automatically prove device failure; passing relaxed boundaries proves neither safe operation nor compliance with original hard limits. Physical executability or safety evaluation requires separate review against device and task requirements. Missing original exceedance statistics, zero-reference evidence, or limit provenance shall be recorded as insufficient evidence; a relaxed pass cannot substitute for them.

With sufficient skeleton definitions, point order, units, and reference ranges, confirmed keypoint-estimation failure is a defect for geometry supervision and dependent derived actions. Include it in defect and valid-duration statistics for those uses; do not relabel it a sampling-policy exclusion. Without references or with insufficient temporal clues, preserve audit candidates without claiming skeleton accuracy. Evaluate video, independent commands, and other supervision separately.

### 4.7 Task semantics, annotations, and outcome consistency

When supplying task or language supervision, define objectives, manipulated objects, constraints, start/end boundaries, and outcome criteria. Long tasks should include stages and critical events. Use consistent definitions for success, failure, partial completion, unknown, and human takeover; takeover intervals must not count as autonomous success.

Automatic or model-assisted annotation shall record the model, prompt template, version, and meaning of confidence scores, validating reliability on independent human-reviewed samples. A model score of 0.95 is not a verified 95% accuracy. Critical outcomes should be confirmed from continuous processes and necessary sensor evidence; use human review if a few sampled frames are insufficient.

Human annotation shall provide guidelines, review proportions, and disagreement resolution, reporting agreement and sampled error. Syntactically valid text is not necessarily semantically correct. Language, sentence length, or expression style alone must not determine low quality.

### 4.8 Quality metrics and defect reporting

| Metric | Definition | Reporting requirements |
| --- | --- | --- |
| Required asset completeness | Episodes meeting required-asset requirements / inspected episodes | Also report missing types and counts |
| Required-check evidence completion | Required check instances fully completing the declared verification plan after evidence review / applicable required instances expected to complete | Separate full and sampled inspection. Unverified, partial, skipped, and error instances remain in the denominator but not the numerator. Exclude inapplicable items only after confirming use and delivery conditions. Review each item under §7.2 rather than substituting program fields |
| Tool report completion | Required instances marked complete by the tool / applicable required instances counted by that tool | State tool, version, denominator, and inapplicability rules. Completed reports may lack evidence, so this cannot replace evidence completion |
| Sample quality outcome proportions | Episodes in each quality verdict and acceptance status, by use / episodes inspected for that use | List quality and acceptance separately, not as one set of proportions. Pass rates exclude warnings, unverified, and skipped items; list authorized-use counts separately |
| Annotation error rate | Confirmed incorrect annotation units in sampling / sampled units with completed review | State units, sampling method, sample size, and confidence intervals |
| Spatiotemporal consistency | Timing, reprojection, and pose errors and exceedance rates | State dimensions, valid coverage, quantiles, and longest anomalous intervals |
| Valid-duration retention | Quality-valid interaction duration by supervision use / original interaction duration submitted for that use | Separately report defects, unverified intervals, sampling exclusions, and actually selected duration. Policy exclusions are not quality loss. Do not double-count simultaneous views; see §7.3 |

Report metrics by source, device, task, and collection batch. Explain inapplicability and exclude it from the relevant denominator; unperformed checks are not passes. With a zero denominator, report “not applicable” or “insufficient evidence,” never 100%. Assess detector false positives and false negatives separately; candidate anomalies are not actual defect rates.

Verdicts, defect descriptions, and affected intervals shall agree, recording measurements, units, threshold basis, and evidence. Distinguish confirmed defects, candidates, and uncovered scope. Warnings must not conceal confirmed corruption, illegal values, or declared-threshold violations. Mere object absence follows §2.5.3: warn and keep acceptance incomplete, without authorizing release. See §7.2 for statuses and handling.

Freeze submission manifests and statistical scope before processing. Record received, excluded, reworked, and delivered counts and exclusion reasons separately. Failed samples already submitted must not silently disappear from the original batch denominator. Report pre- and post-rework results separately.

#### 4.8.1 Measurement conventions for key metrics

Each quantitative metric shall have a versioned metric card specifying use and applicable objects, inputs and provenance, time/spatial references, computation, statistical units, numerator/denominator, full or sampled scope, thresholds and comparison operators, missing/inapplicable handling, results, and evidence. Also record relevant uncertainties, such as device accuracy, time-mapping error, or sampling error. Results with different sources, algorithms, or denominators are not directly comparable. Set thresholds through the applicability configuration under §2.3; the following definitions prescribe no industry-wide values.

| Metric | Objects and computation | Coverage, verdicts, and evidence |
| --- | --- | --- |
| Required-check evidence completion | Numerator: applicable required instances fully completed after §7.2 review. Denominator: applicable required instances expected for the declared use. Separate full and sampled checks; identify each instance's object and scope | Keep unverified, partial, skipped, and error instances in the denominator. Exclude inapplicable instances only with justification. A zero denominator means no applicable objects or insufficient evidence, not 100%. Also report raw tool statuses and conventions |
| Cross-modal time-matching error | Match target samples to declared reference times under traceable shared-clock or cross-clock mapping using predefined rules. Record error units, direction, quantiles, maximum, and out-of-threshold matches / valid matches | Specify capture/exposure/reception/control-effect anchors, matching/interpolation, duplicate-match rules, allowed temporal support, and comparison operators. Report expected, valid, and unmatched counts and reasons. Without mapping or sufficient coverage, report measured scope and blocked portions; a matched-subset pass does not verify the whole range |
| Original joint-limit exceedance | Compare bound joints, units, and valid states per frame to original limits. Record per-joint exceedance, affected frames, longest runs, and duration where real temporal support exists. Aggregate joint anomalies by frame union; rate = abnormal frames / valid expected frames with a basis for judgment | Record expected/inspected joints and temporal coverage, original bounds, sources, zero references, and units. Separately list missing limits or temporal support; do not fill uninspected scope with zeros. Do not apply position bounds to continuous joints. Compute duration using sample support and gap rules |
| Joint acceptance-boundary verdict | Use the same joints and expected scope, record measurement tolerance or agreed margin under §2.3, compare to corresponding relaxed boundaries, and report measurements and verdicts separately for each physical quantity | Also report original-limit exceedance, acceptance boundaries, tolerance units and basis, comparison operators, and configuration version. Acceptance does not replace physical safety evaluation. Missing required evidence means unverified or partial |
| Valid-duration retention | By use, numerator = duration of the union of quality-valid intervals; denominator = submitted expected time range. Do not double-count overlapping views/intervals from one session | Declare time basis, open/closed interval convention, last-sample support, gaps, and cross-axis mappings. Separate defects, unverified, and sampling-excluded ranges. Policy exclusions are not quality loss. Without reliable time support, nominal frame rate must not masquerade as actual duration |

Example: Of 100 expected reference samples, 80 have valid matches and 20 are unmatched. If 4 of the 80 exceed the predeclared threshold, the exceedance rate within matched scope is 4/80 = 5%, and match coverage is 80/100 = 80%. List reasons for the 20 unmatched samples. The 5% does not establish a pass over the whole range. This illustrates calculation only, not a universal threshold.

## 5 Data distribution requirements

### 5.1 Distribution design and target capabilities

Design dataset distribution for the target deployment scope, defining coverage dimensions, classification rules, target proportions, minimum support, and known gaps. General pretraining should broaden interaction diversity; domain adaptation should strengthen target scenes and critical boundaries. Balance need not mean equal counts in all classes; reflect deployment frequency, learning difficulty, and risk.

### 5.2 Coverage dimensions

| Dimension | Content to describe | Typical units |
| --- | --- | --- |
| Tasks and skills | Grasping, placing, pushing/pulling, insertion, opening/closing, tool use, bimanual cooperation, multistep combinations | Task classes, skill classes, task chains |
| Environments and scenes | Locations, layouts, backgrounds, lighting, workspaces, distractors | Physical locations, independent scenes, layout versions |
| Objects and physical properties | Classes, instances, sizes, materials, rigidity/flexibility, deformability, available physical properties | Object classes, independent instances, property groups |
| Embodiments and interfaces | Human hand/robot/UMI, end-effector types, degrees of freedom, sensors, control modes | Embodiment types, device instances, interface versions |
| Initial states and interaction processes | Poses, relative relationships, contact modes, action directions, speeds, durations | State ranges, interaction modes, critical events |
| Outcomes and difficult conditions | Success, failure, recovery, takeover, occlusion, disturbances, long-tail cases | Outcome classes, failure modes, recovery types |
| Collectors and batches | Collector or policy, location, date, operating style, hardware/software versions | Anonymous participants, collection sessions, batches |

Freeze taxonomy versions and distinguish class counts from instance counts. New wording, viewpoints, or background textures must not automatically count as new skills, object instances, or independent scenes. Unmeasurable physical properties shall be marked unknown or estimated, not counted as measured.

For multilabel classification, report label incidence and corresponding data amounts, avoiding summing labels as sample counts. List unknown/missing labels separately, recording classification methods, versions, and sampled agreement.

### 5.3 Joint coverage and long-tail support

Single-dimension class counts do not establish combined capability coverage. Select critical combinations based on target capabilities, such as task × material, skill × embodiment, scene × lighting, or failure mode × recovery strategy. Count valid duration, deduplicated episodes, and collection sessions per unit.

Coverage = target units meeting their minimum effective support / the target unit set predefined in the applicability configuration. Report uncovered and under-supported units. One occurrence does not automatically provide sufficient coverage. Additional deployment-frequency- or risk-weighted coverage may be reported with disclosed weights and rationale.

Prioritize long-tail gaps with clear task value. Valid failures, recoveries, disturbances, and varied initial states help characterize interaction boundaries. Do not systematically remove them merely to raise overall qualification or demonstration success rates.

### 5.4 Mixing, sampling, and distribution shift

Report raw, post-inspection, and actual training sampling distributions separately. State mixing ratios, measurement units, and sampling weights for ego, physical-robot, UMI, simulated, and synthetic data. Reconcile action and modality semantics before assigning training objectives to different sources.

Analyze whether filtering disproportionately removes fast motion, low light, occlusion, specific embodiments, or failure/recovery samples. If quality processing removes target units, collect replacements or revise use, recording reasons. Higher sampling weights alone do not add deduplicated effective data to a unit.

Before training, compare target and delivered distributions where possible. At minimum report major class proportions, uncovered units, maximum source share, and group differences. Distribution distances shall state classification granularity, smoothing, and threshold provenance; a single distance does not replace coverage review.

Report usable scale and distribution separately for video, action, and joint supervision, each with its own validity mask. Missing or unreliable action labels need not exclude otherwise usable video. Padded actions must be excluded from the action loss. This division of uses draws on Dyna-2's organization of video and action data. Its benefits require validation in the target setting. [Dyna-2 technical report](https://www.dyna.co/dyna-2)

### 5.5 Dataset splits and leakage control

Isolate training, validation, and test sets at traceable source level. Segments, multiple views, resampled, transcoded, augmented, and near-duplicate derivatives of one raw recording shall share one split group.

Hold out locations, object instances, task combinations, or embodiments according to the generalization being tested, and disclose rules. Random frames from the same scene cannot alone prove cross-environment generalization. For cross-embodiment claims, disclose whether the target embodiment participated in pretraining or adaptation.

Freeze and version split manifests. Use validation for threshold/policy selection; do not repeatedly tune on independent tests. After test-driven data improvements, use new independent evaluation or disclose reuse. Also state known overlap risks with external pretraining data.

### 5.6 Reproducible training data selection

Preserve per-training-run manifests identifying episodes, valid intervals, quality conclusions, processing versions, and selection conditions, freezing the corresponding metadata snapshot. This follows Dyna's practice of experiment-specific manifests. [Dyna-2 infrastructure report](https://www.dyna.co/research/dyna-2-infrastructure)

To implement §5.4, distinguish intended manifest proportions from actual reading proportions. Log read failures, replacements, repeated sampling, and omitted shards, checking effects on task, source, and supervision distributions. A reconstructable manifest does not replace actual sampling consistency verification.

## 6 Data scale requirements

### 6.1 Levels of scale accounting

| Level | Definition | Usage requirements |
| --- | --- | --- |
| Raw collection scale | Duration, episode count, and native sample counts by source | Represents collection effort; preserve session links and avoid duplicate import counts |
| Qualified data scale | Duration and episodes meeting required quality conditions for the declared use | Exclude data with incomplete mandatory inspection. Separately report passing data and warning-bearing data that meets mandatory requirements and is authorized for use, disclosing restrictions |
| Deduplicated effective scale | Qualified scale after removing duplicates, overlapping intervals, and inapplicable portions | Primary training-resource measure; disclose deduplication algorithms and uncertainty |
| Training supply | Number of samples and state transitions obtainable under fixed windowing rules | Disclose history length, prediction horizon, stride, sampling frequency, and masking conditions |
| Actual training consumption | Samples, tokens, steps, and repeat epochs actually read | Describes compute budget; must not count as newly collected experience |

Storage bytes, video frames, and tokens may supplement reports but cannot alone establish embodied interaction scale. Multiple cameras recording one hour simultaneously still represent one hour of interaction; modality data volumes may be listed separately.

Scale by supervision use may overlap, but total duration shall be the union of original sessions and valid intervals. One hour serving both video and action supervision may count as one hour for each use, while total interaction remains one hour. Report intersections separately rather than simply summing uses.

### 6.2 Effective scale calculation and deduplication

For the target use, first identify intervals satisfying required modalities, quality, authorization, and continuity; then deduplicate and merge intervals. Sum deduplicated valid duration by original session ID and interval union. Do not count one interval repeatedly across files, cameras, or windows.

Use traceable time intervals and declare open/closed conventions and last-sample duration handling. Irregular or gapped samples cannot be measured simply as frame count / nominal frame rate. Independent simultaneous interactions by different collectors may be counted separately.

Record exact duplicates, overlapping same-source data, and reviewed near-duplicates separately. Repeated real trials of one task may offer independent variation; semantic similarity alone is insufficient for deletion. Preserve cluster IDs, retention rules, thresholds, sampled false-match reviews, and excluded volume.

Derived windows do not add original duration. Cropping, augmentation, and repeated sampling increase supply or consumption, not deduplicated effective scale. Deduplicated records may still have temporal/session correlations; also disclose independent session counts and scene support.

### 6.3 Continuous windows and long-sequence scale

Count usable training windows using the declared history length, prediction horizon, sampling interval, stride, and validity mask. A window must contain all modalities it requires and must not cross recording breaks or invalid intervals. Padding does not count as a valid observation. Where windows overlap, report their count, overlap, and effective interaction duration covered. Window count alone does not measure independent interactions.

For long sequences, separately report continuous valid-duration distributions, multistep task counts, critical-event coverage, and complete task-chain proportions. Many short clips do not automatically replace long-sequence experience. Irrelevant waiting in long videos should not all count as effective manipulation, but task-required waiting, observation, and stable holding shall remain.

### 6.4 Expansion strategy and marginal benefit

This specification sets no universal WAM minimum hours, trajectories, or data volume. Determine scale targets from model capacity, training budget, task complexity, distribution support, and independent evaluation.

First satisfy quality and support in critical distribution units, then expand progressively where possible. Robotic imitation-learning research finds that environment/object diversity matters in its studied tasks and that more demonstrations under one condition may show diminishing returns. Validate the conclusion on the target WAM before using it for collection decisions. [Data Scaling Laws in Imitation Learning for Robotic Manipulation](https://arxiv.org/abs/2410.18647)

Each expansion should report added valid duration, independent scenes/objects/tasks, changes in critical-unit coverage, and cost per effective data unit, evaluating marginal benefits under §8. When performance plateaus, analyze quality, distribution, scale, and training-budget constraints separately rather than only collecting more repetitions.

## 7 Inspection, acceptance, and conformity assessment

### 7.1 Inspection stages and methods

| Stage | Main checks | Required evidence |
| --- | --- | --- |
| Before and during collection | Device baselines, clocks/calibration, authorization, task protocols, online signal status | Collection protocols, device/calibration versions, session logs |
| Ingestion and preprocessing | Provenance, required assets, native timelines, structure, applicability configuration | Asset inventory, integrity validation, prerequisite reports |
| During and after processing | Unit/coordinate mapping, cropping/resampling, signal quality, cross-modal consistency, processing changes | Processing versions, raw-to-output mappings, quality reports |
| After annotation | Text versus actual process, stage boundaries, participants, outcomes, critical events | Annotation versions, sampled checks, disagreements and revisions |
| Before delivery | Mandatory requirement completion, distribution, effective scale, split isolation, use restrictions | Dataset statistics, per-sample manifests, acceptance reports |

Inspection may be automatic, manual, or combined. Structural and quantifiable conditions should use full inspection; semantics, critical outcomes, and complex physical consistency require independent references and necessary human review. Methods shall match requirements, stating scope, error, and uncovered portions. Automation alone does not establish trustworthy conclusions.

Model-assisted inspection shall record tool/model versions, input scope, configuration, time, and evidence, validating reliability on independent samples. Providers and acceptance parties shall agree before inspection on handling insufficient evidence and disputed results.

Track processing, annotation, and quality inspection completion separately. Generated artifacts do not establish quality, and complete annotation fields do not establish correct semantics. After local repair or relabeling, reconfirm that relevant inspection conclusions remain valid for the current version.

### 7.2 Result statuses and handling

Tie each conclusion to a specific check, window, episode, or batch and its declared use. Record the raw tool result, evidence-based verification status, quality verdict, and resulting acceptance status separately. Finishing execution, producing a report, or computing a mask does not establish verification. A check that passes does not clear the entire sample. Acceptance based on batch sampling does not establish that every sample was inspected individually. Preserve the raw status and identify physical requirements for which the tool supplied no evidence.

| Verification completion | Meaning and counting rules |
| --- | --- |
| Complete | The declared applicable plan was fully executed and evidence satisfies the method's decision requirements. Specify full or sampled inspection. Only these instances enter the evidence-completion numerator |
| Partial | Some objects or intervals verified, but not the whole declared scope. Preserve local evidence and confirmed defects; exclude from the completion numerator |
| Unverified | Required objects, bindings, adapter capabilities, or decision evidence are missing; no valid verification of the requirement. Record omissions and evidence limitations |
| Skipped | Blocked by dependencies, lacking an applicable implementation, or not scheduled/executed. Record blocked checks and prerequisites; not equivalent to inapplicable |
| Execution error / configuration error | Tool, dependency, permission, resource, or execution failure, or invalid configuration. Classify separately; neither a data defect nor a pass |
| Not applicable | Previously declared use, modalities, and conditions establish that the check is not required. Explain before excluding from its denominator. Missing or unsupported data alone does not justify this status |

Use the following quality verdicts. A completed candidate review may warn; unverified or partial work may also warn about insufficient evidence, but shall explicitly link completion status. Do not count all warnings as complete. Skipped, execution-error, and configuration-error instances have no quality verdict.

| Verdict | Meaning | Handling |
| --- | --- | --- |
| Pass (`pass`) | Meets the corresponding requirement within the completely verified declared scope | Preserve scope and evidence, distinguishing full, sampled, and subcondition-only coverage |
| Warning (`warn`) | Candidate anomaly, condition requiring attention, or evidence limitation; also missing, unbound, or unsupported objects under §2.5.3 | Not a pass. Distinguish completed candidate review, partial, and unverified. Missing mandatory evidence keeps acceptance incomplete |
| Fail (`fail`) | Confirmed corruption, illegal values, incorrect correspondence, or threshold violations against the declared use | Does not meet that use's requirement; repair and reinspect where possible. Preserve fail when partial verification already proves a defect, while listing uninspected scope |

Record completion by independently verifiable requirement or subitem. A complete asset inventory confirming a missing file may be recorded as complete inventory with a missing-file warning. Dependent content verification remains unverified, and required asset completeness still fails to satisfy acceptance. Completing an existence check must not make content verification or usage acceptance complete.

| Input or evidence condition | Required conclusion and limitations |
| --- | --- |
| Declared use does not require the modality or semantics | Confirmed items may be not applicable; do not retrospectively narrow requirements to waive failures |
| Required field, file, signal, or timeline confirmed absent | Record missing-evidence warning, omission statistics, and affected requirements. Blocked verification is unverified or skipped; mandatory acceptance remains incomplete. Do not automatically isolate the whole record |
| Original evidence omitted from processed deliverables | Link source results or supplementary objects for the same provenance, version, and scope. A processed-output pass cannot replace native continuity evidence |
| Object unbound or reader unsupported | Record binding/adaptation limits and unverified warning. Do not infer bad source data or source absence |
| Provided object corrupt or violating criteria | Fail within confirmed scope. Distinguish corruption from execution failure before treating read failures as missing-evidence warnings |
| Detector yields candidates only or method has evidence limits | Warn with scope. If mandatory conclusions remain unknown, acceptance is incomplete; completed candidate reviews needing resolution enter pending review |

Aggregate acceptance per declared use: **not satisfied** when a mandatory violation is confirmed; **incomplete** when no such failure is confirmed but mandatory objects are missing or verification is partial, unverified, skipped, errored, or misconfigured; **pending review** when mandatory verification is complete but unresolved candidates affect use; **satisfied** only when all mandatory requirements are met and reviews closed. Advisory warnings may remain with reasons they do not affect mandatory requirements. Where confirmed failures coexist with incomplete work, acceptance stays not satisfied while retaining the incomplete list; one status must not hide either fact.

Raw tool statuses and aggregates describe only what the tool actually executed. If complete, pass, or not-applicable fields cannot express evidence limitations, separately list blocked subitems and actual verification status in acceptance records. Publish each tool's definitions, version, and mappings in implementation documentation. Tool completion is not evidence completion.

The acceptance party, or a reporting workflow implementing equivalent review rules, shall preserve raw operator conclusions and reasons and separately determine evidence-verification status and usage acceptance from declared use, mandatory requirements, actual evidence, and coverage. Do not infer causes from status names or keywords alone. If reports cannot distinguish causes, record pending investigation and blocked requirements; mandatory verification cannot be complete. Automatic or human review shall record rationale, responsible reviewer, review version, and raw evidence references. Where tools lack necessary mapping capabilities, add human or external checks rather than assuming automatic review. See Appendix C.3 for common raw-report-to-acceptance review mappings and examples.

Review evidence status and completion item by item against the declared plan: confirm applicability and expected scope, then objects, bindings, method, thresholds, and coverage; preserve confirmed defects and uninspected subitems. Only sufficient mandatory evidence across the entire declared scope supports complete. Save reviewed results separately from raw reports with traceability. Raw complete, pass, or not applicable cannot automatically substitute for this review.

A warning policy must not turn a confirmed defect against a mandatory requirement into a pass or exempt it from gating for that use. Report advisory checks separately where the configuration permits, while retaining every mandatory failure. Distinguish absence, permission errors, tool errors, and damage to existing objects. Training selection shall check applicable mandatory results at sample, dataset, and run level, together with report completeness and the input, configuration, and tool versions. Incomplete, stale, or untraceable evidence cannot authorize final release. Bind training masks and selection records to the same input and inspection version. Replace old outputs when a decision changes.

Acceptance records shall at least link input version, use, mandatory requirements and applicability basis, method/tool versions, expected and inspected scope, raw results/reasons, evidence references, reviewed verification status, quality verdict, usage acceptance, reviewer, and review time. Distinguish human-added evidence/conclusions from raw tool output. Unknown causes remain pending investigation rather than automatically becoming missing data or corruption.

Completion rates, pass rates, and failure details shall identify whether they describe raw operator reports or reviewed acceptance results. Count collection failures, data defects, evidence-contract failures, processing errors, and task failures separately. Group dependent outcomes from one missing input by root cause if useful, while preserving all affected checks. Aggregation itself adds no independent defect count.

When multiple methods inspect one phenomenon, the configuration shall name the primary gate and define supplementary scope, evidence strength, and differences. A pass by another method must not override a confirmed defect under the same conditions; candidates and confirmations must not share severity by default. When only statistics, measurements, or interval selection are complete, record calculation completion and pending aggregation scope without expanding tool success into quality acceptance. Coexisting allowed local defects and an individual pass require explicit allowed scope and final gating evidence.

These principles are storage-format independent. Appendix warnings, optional items, and aggregation rules do not waive mandatory main-text requirements.

### 7.3 Frame, window, and episode decisions

Record the source object, timeline, index domain, time base, interval convention, affected supervision uses, and supporting evidence for each mask type. Aggregate observation prediction, action supervision, hand geometry, and contact targets separately. The same frame can be invalid for one use and valid for another. A joint supervision window must satisfy every participating target and the cross-modal mapping requirements over the same interval.

| Mask type | Effect on quality, scale, and use |
| --- | --- |
| Defect mask | Merge defect intervals for each affected use. Use their union to determine defect proportion, continuous defect duration, and intervals meeting quality requirements. Count each interval only once. |
| Sampling-exclusion mask | Exclusions do not add to the defect proportion. Intervals meeting quality requirements remain in the quality-qualified scale even when a sampling policy removes them from the amount actually selected. |
| Audit mask | Candidates do not count as confirmed defects. List unresolved intervals affecting mandatory conditions as pending review, and exclude them from verified-valid claims. Keep the decision and mask-change record after review. |

Interval selection can serve sampling or quality gating. Interpret the evidence according to the declared use. For filters based on the distance from a hand or end effector to a camera, a violation can enter the defect mask only when the coordinates, timing relationship, and applicable quality constraint substantiate it. Enabling a filter alone does not establish a defect, device failure, or unusable imagery.

Specify a gating reference axis for each declared use, usually its training sampling axis. Recover each defect mask's time intervals and project them onto the reference axis using traceable shared-clock relationships or cross-clock mappings. Record mapping error, coverage, and unmatched intervals. Take a union directly only for masks on the same axis and index domain. Across domains or axes, do not combine masks by index, length ratio, or maximum frame proportion. Define the time represented by states, transitions, video frames, and windows, including the duration of the final sample and interval endpoint conventions. Sampling gaps must not extend valid coverage.

Document the projection rule in the configuration, for example whether any overlap counts or a minimum overlap fraction must be reached. Verify its effect on short critical events. For gating, divide the duration of the union of projected invalid intervals by the predeclared time range due for inspection. A frame-count ratio is equivalent only on a uniformly sampled, fully covered common axis. Retain source-axis diagnostics. Do not reduce the defect rate by shrinking the denominator after inspection or excluding bad frames. If time support, a mapping, or a threshold is missing, record unverified evidence or a configuration error as appropriate. Do not report a zero defect rate or a pass. A mask contract conflict is an execution error and does not add a data defect.

Preserve the declared units and sufficient precision in time coordinates and cross-clock mappings so that a large time origin does not erase differences between adjacent timestamps. Time unsupported by observations between anomalous samples is unobserved. It counts as neither continuously anomalous nor verified normal. Report the time support and gap rules used for the longest continuous duration. If the available support cannot establish whether the continuous-duration limit was crossed, mark the result unverified.

For each use, report the time meeting quality requirements, the time actually selected, defect time, and time awaiting verification or review. Deduct overlapping policy exclusions and defects only once. Qualified scale and effective duration must use full-inspection or sampling evidence consistent with §7.4. An empty audit mask, zero-filled unchecked intervals, or a default assumption of validity cannot establish either measure. Durations for different uses cannot simply be added as independent interaction time.

Check continuous anomaly duration and the effect on critical events as well as the overall anomaly proportion. Brief misalignment during grasp contact or the task outcome can invalidate an entire window. Set thresholds in advance for the use and event. Training windows must not cross recording breaks, unexplained time reversals, defect intervals for that use, or ranges lacking mandatory evidence. Sampling exclusions apply only to their declared selection policy. Decide separately for each use whether to reject the record, retain it for another use, or keep valid segments.

### 7.4 Sampling, review, and batch acceptance

Fully inspect required asset structure, numeric validity, and index contracts within declared expected scope. For video observation quality, distinguish continuous metrics from sample-eligible ones under §4.5. Semantics, annotation, and complex physical consistency may use predefined sampling specifying population, units, strata, size, acceptable error, and confidence level, including rare classes. Review suspected anomalies separately; do not mix targeted reviews into unweighted population error estimates.

Account for within-session correlation rather than treating adjacent frames as many independent observations. Systematic issues require broader reinspection across related devices, calibrations, annotation versions, or batches, tracing delivered artifacts and updating conclusions. No observed errors in a sample does not mean no population errors.

Separate candidate-review samples from samples estimating population error. Unequal-probability stratified sampling requires design-weighted estimates; a pooled error rate cannot directly support population inference. Reports shall distinguish full inspection from sampled inference and must not generate per-check passes for individually uninspected episodes.

Batch acceptance requires frozen configuration; completed, satisfied sample- and dataset-level mandatory checks; disclosed warnings and evidence limitations; agreed distribution/effective-scale targets; traceable splits and lineage; and complete delivery materials. Warning-bearing data meeting mandatory requirements may be delivered for the declared use but must not be relabeled pass. High scores elsewhere cannot offset serious source errors, missing authorization, critical action-semantic errors, or train/test leakage.

Batches authorized under predefined sampling may count qualified scale based on batch acceptance, identifying which requirements use full checks and which use inference. Per-sample manifests shall state sampling inclusion and link batch reports. Unsampled samples are not expected check instances for that sampled item and must not be falsely marked inspected/pass.

Providers shall submit configurations, evidence, and defect handling; acceptance parties shall review scope and conformity claims. Reports shall assign preparation, review, and acceptance responsibilities. Preserve original evidence and adjudication reasons for disputed samples; reinspect under the same configuration where needed.

### 7.5 Conformity statements

Limit statements to dataset version, use, configuration, inspection and sampling scope, and known limitations. For example: “Dataset version X satisfies this specification under configuration Y for use Z.” If mandatory requirements are not all covered, list partial conformity and unmet items rather than claiming full conformity.

A qualified sample does not establish dataset coverage; accepted datasets do not establish validated model performance. Provide separate §8 evidence for the latter.

### 7.6 Per-sample inspection records

Deliver machine-readable per-episode manifests linked to input version and applicability configuration. Each check shall at least record requirement, method/version, execution result, verification completion and full/sampled scope, quality verdict, acceptance by use, measurements/units, thresholds, evidence references, and disposition. Nonquantifiable human judgments shall record rationale and review responsibility.

For a defect that can be localized, record the affected camera or signal channel, original time interval, and corresponding frame indices, transition indices, or Boolean mask. Specify the time base, index origin, endpoint convention, and mask length. For missing original samples, record the expected time and available neighboring source indices. A frame index introduced by resampling must not be presented as an original index.

Record completion separately from pass/warn/fail. An empty anomaly list does not prove completion. Window exclusions, cropping, repair, or smoothing shall link outputs to raw data, conversion versions, changed intervals, and reinspection so training users can reproduce selection. This cross-modal auditing and per-sample localization approach also draws on embodied data auditing practice. [We Looked at the Data](https://pantheon.inc/research/we-looked-at-the-data)

## 8 Validating data contributions and model performance

### 8.1 Validation design

Public claims that data improvements enhance WAM performance require traceable controlled experiments. Test the three dimensions separately where possible, including interactions when feasible:

| Comparison | Main controls | Questions to report |
| --- | --- | --- |
| Quality improvement | Fix model, budget, evaluation; match task distribution/effective scale or report scale changes separately | Do alignment, annotation, or cleaning improvements benefit prediction/control? |
| Distribution expansion | Match quality, effective scale, and budget where possible; vary coverage/proportions | Do new environments, objects, or interaction modes improve target generalization? |
| Scale growth | Maintain quality and comparable distribution; use multiple effective-scale levels | Does performance keep improving, and when does it saturate? |

If filtering changes quality, scale, and distribution together, add matched-subset controls or state that results support the overall approach only, not one factor. Distinguish fixed-compute from sufficiently trained scale comparisons, reporting steps, sample repetitions, and compute consumption.

Scale experiments should use nested subsets, comparable source proportions and quality rules, and fixed evaluations, checking residual task/distribution shifts. If video and action-labeled data expand separately, report effective scales independently. This follows Dyna-2's scale experiments without presupposing growth curves or universal mixing ratios. [Dyna-2 technical report](https://www.dyna.co/dyna-2)

### 8.2 Evaluation metrics

| Capability | Recommended evaluation | Required limitations |
| --- | --- | --- |
| World prediction | State/trajectory errors at multiple horizons, contact/critical-event prediction, visual temporal consistency | Perceptual similarity and video quality do not replace physical correctness |
| Action-conditioned consistency | Outcome error given actions; compare outcome changes under different actions in controllably reset scenarios | A single observed trajectory cannot establish complete counterfactual ground truth |
| Closed-loop execution | Success, progress, completion time, takeover rate, abnormal contact/constraint violations | Define termination, takeover handling, and failure |
| Generalization and recovery | Unseen scenes/objects/task combinations/embodiments, recovery after failure | Disclose training overlap and target-domain adaptation amount |
| Long-sequence stability | Multistep completion, accumulated error, drift/interruption during extended execution | Specify task length and evaluation horizon |
| Data efficiency | Effective data needed for a fixed target, performance gain from added effective scale | Also disclose training compute and statistical uncertainty |

Action error shall specify representation, units, normalization, horizon, and aggregation weights. Report translation, rotation, and gripper errors separately where possible. With multiple valid actions, single-reference trajectory error cannot replace task outcomes and closed-loop evaluation. Threshold accuracy should include continuous errors or multiple thresholds to reduce dependence on one cutoff.

### 8.3 Reproducibility and limits of conclusions

Record model/initialization, known pretraining scope, training configuration, sampling weights, seeds, checkpoint selection, test version, and robot/control configuration. Disclose trials per group, task weights, and confidence intervals. Use independent training runs or repeated evaluation where possible, accounting for task/session correlations.

Report overall and critical-group results, regressions, and failures. Do not directly rank numbers from different evaluation conditions. Disclose differences lacking statistical support; do not claim untested improvement percentages or universal scaling laws.

Providers lacking model-validation access may deliver quality, distribution, and scale evidence with an explicit “model performance not yet validated” statement. Passing inspection, many hours, or numerous checks cannot replace performance-gain evidence.

## 9 Delivery, versioning, and continuous improvement

### 9.1 Minimum deliverables

Each delivery shall include a dataset card, asset/checksum inventory, schema and modality descriptions, applicability configuration and clause-to-evidence mapping, calibration/coordinate documentation, lineage, inspection/review reports, distribution and scale statistics, split manifests, and usage scope. Repairs, relabeling, deduplication, or use changes require change manifests and impact scope. Performance claims require corresponding evaluations.

Reports shall be reproducible from the same data version and configuration. Processing completion, generated artifacts, and successful inspection execution are separate from acceptance and cannot replace quality, distribution, or effective-scale evidence.

### 9.2 Continuous improvement

Establish a collection → inspection → distribution analysis → training → independent evaluation → gap-filling loop where possible. Map model feedback to tasks, scenes, and defect types before deciding repairs, relabeling, collection, or sampling changes. Recompute quality, distribution, and effective scale after each filter/repair to avoid better metrics at the expense of critical coverage.

### 9.3 Version maintenance and change responsibilities

When definitions, scope, methods, or thresholds change, record reasons, impact, and reinspection needs. Validate input requirements, applicability, measurement error, and review plans before adopting new acceptance methods. Method/tool updates shall not automatically change historical conformity.

Link every record to collection, definition, processing, and inspection versions. Mixed-version datasets shall declare compatibility and identify samples needing reprocessing. Historical passes do not automatically transfer to changed outputs. This follows Dyna's per-sample version tracing. [Dyna-2 infrastructure report](https://www.dyna.co/research/dyna-2-infrastructure)

## Appendix A: Reference catalog of basic checks and execution rules (informative)

The bundled converters use Motubrain Data Format (MBDF) as the common episode layout for downstream checks.

Appendices A and B cover the 60 operator IDs registered in the full suite (`all`). Appendix A contains 40 basic checks, run configuration checks, and use-specific audits. Appendix B contains 20 specialized checks. Entries retain their original IDs and are grouped by the object inspected. FMT-001, FMT-006, FMT-008 and EXT-050 each have three implementations. FMT-010 has two. The input format and execution stage select among 69 implementations. Each ID counts once in the catalog below.

**Automated-check coverage boundary**: The 60 operators in Appendices A and B primarily cover automatable structural, timeline, motion, camera, video, and basic annotation-format checks under §§4.2–4.7. Provenance, authorization, and privacy (§4.1), observation-based spatial reprojection (§4.4), task and outcome semantic correctness (§4.7), dataset distribution and split isolation (§5), deduplicated effective scale (§6), and controlled model-performance evaluation (§8) require independent evidence and human review per Appendix D; completing the full suite does not by itself establish conformity with all clauses of this specification.

“Applicable data types” identifies potential data sources. “Input data objects” lists the evidence needed to run the check. For example, two physical-robot episodes may have different cameras and signals. Automatic configuration binds assets for each episode. Interpret results using the bindings, parameters, and applicability conditions recorded in the report. Source-side LeRobot checks below refer to the v3 layout. After conversion, checks use the signals, videos, and calibration in the common output format.

The operator IDs and implementations in these appendices follow the bundled [operator catalog](../catalog.yaml). The check column gives the catalog name and, where useful, a short description. A variant identifier (`variant_id`) distinguishes implementations that share an ID. Use the catalog name to find a check and the method and decision columns to determine what it verifies.

Checks are numbered consecutively in catalog order, from 1–40 in Appendix A and 41–60 in Appendix B. Use the operator ID to locate the implementation and its inspection results.

| Prefix | Meaning | Main scope |
| --- | --- | --- |
| FMT | Format and structure | Structural checks on data, fields, timelines, and artifacts such as video and instructions |
| FLT | Filter | Asset presence, alignment, joint stillness across signals, and displacement |
| CAM | Camera | Intrinsics, extrinsics, and calibration |
| VID | Video | Decoded frame exposure |
| TASK | Task | Task-text validity |
| CFG | Configuration | Inspection configuration, inputs, dependencies, and execution prerequisites |
| EXT | Extended checks | Specialized checks on timing, motion, video, tasks, structure, and cameras |
| BIZ | Business rules | Interval selection, segmentation, and audits for specific uses |

Apply the following conventions throughout Appendices A and B in conjunction with §§7.2 and 7.3.

1. **Execution and verification.** Read the execution status, verification status, and verdict together. A confirmed violation produces `fail`. If the only reasons are missing-evidence reasons recognized by the framework, the result is `warn` and unverified. Conditions with specific criteria, such as source container corruption, follow the relevant operator rule. State the coverage of partially verified checks. Review findings can also produce `warn`. Record configuration and infrastructure errors separately as execution errors. Use “not applicable” only when an explicit applicability rule or configuration supports it.
2. **Thresholds and scope of a pass.** A `pass` covers only the conditions evaluated. Identify whether a threshold comes from the device, task configuration, or suite defaults. State the scope of measurements, spike-only checks, and checks that decode only a video prefix. Record acceptance status under §7.2 when mandatory applicable checks are incomplete or lack sufficient evidence.
3. **Masks and aggregation.** Record defect, sampling-exclusion, and audit masks separately, with their reference axes, intervals, and affected uses. Sampling exclusions and audit flags do not automatically enter the defect rate. Aggregate according to the selected plan and its mandatory requirements. Retain the individual verdicts in the report.

### A.1 Data structure and completeness checks (7 items)

See §4.2. Source checks read the original container or input manifest. Output checks read the converted assets and their declarations.

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | FLT-001 | Asset integrity<br>Asset integrity check | Check configured signal keys, camera keys, video files, and readable structured annotation objects exist | ego, physical robot, UMI | Required signal, camera, video, annotation assets | Pass when required assets are present and readable. Warn on absence and record damage as a read or structural error. This check does not verify video decoding, signal values, or calibration accuracy. |
| 2 | FMT-001 | Required source matching completeness<br>`lerobot` · Metadata and required source matching completeness (LeRobot source-format variant)<br>`source` · Metadata and required source matching completeness<br>`mbdf` · Required MBDF source presence | For native MBDF, check the required native signal and nonempty video inventory. Match sources against the required-source list. For LeRobot v3, check declared metadata, episode rows, table columns, and video files. For message sources, match by channel or role and check message counts. | ego, physical robot, UMI | Asset inventory, required streams, role bindings | A missing required source produces an unverified warning. Fail on undeclared sources when extras are forbidden, or on a matched message source with no messages. A pass covers the configured source list. |
| 3 | FMT-002 | Episode matching uniqueness and group binding | Extract grouping keys from the run input manifest and check whether one group matches multiple inputs. For MCAP, container metadata may resolve ambiguity. | ego, physical robot, UMI | Run input manifest, grouping key, and available source metadata | Fail if a grouping key cannot be extracted or ambiguity remains when unique matching is required. When that constraint is disabled, record remaining conflicts. An empty manifest is not applicable. |
| 4 | FMT-006 | Within-group source lengths, rows, and shapes<br>`lerobot` · Within-group source lengths, table row counts, and stacked shapes (LeRobot source-format variant)<br>`source` · Within-group source lengths, table row counts, and stacked shapes<br>`mbdf` · Shared MBDF signal frame-axis consistency | For native MBDF, compare signal lengths on each declared shared frame axis. For LeRobot v3, compare the episode's actual row count with its declared length. Check selected columns for null rows and vector shapes. For message sources, compare message counts within each group declared to share an axis. | ego, physical robot, UMI | Same-axis streams, counts, shape declarations | Fail on row or group-count differences beyond tolerance, null rows, or invalid vector shapes. Record when no declared episode length was available for comparison. Message sources without declared groups have no group comparison. Warn when a declared group member is missing. |
| 5 | FMT-008 | Encoded video frame information completeness<br>`lerobot` · Encoded video frame information completeness (LeRobot source-format variant)<br>`source` · Encoded video frame information completeness<br>`mbdf` · Encoded MBDF video packet integrity | For native MBDF, check whole-file MP4 packet boundaries, payload sizes and frame counts against the configured reference signal. For readable LeRobot v3 videos, check packet boundaries, encoding, declared frame counts, and the episode's video frames against its data rows. For encoded message streams, check packet counts, sizes, and encoding. | ego, physical robot, UMI | Encoded frame indices, payloads, paired counts (ingestion evidence) | Fail on malformed packets, a codec declaration mismatch, or a frame-count difference beyond the configured tolerance. For LeRobot, no declared video or no corresponding file is not applicable. If some files are missing, list them. The available videos may still pass. FMT-001 separately records missing required sources. A pass covers only the encoded structure inspected. |
| 6 | FMT-017 | Signal key uniqueness and reserved names<br>PT output key uniqueness and reserved paths | Check for duplicate signal declarations, misuse of reserved validity-mask suffixes, collisions between camera and other signal keys, non-calibration entries in the calibration file, and duplicate artifact paths. | ego, physical robot, UMI | Signal names, validity keys, and asset paths | Naming/path conflicts fail. Applies to agreed output structure, not arbitrary format namespaces |
| 7 | FMT-034 | Artifact existence and manifest consistency<br>Existence of local artifacts required for writing | With a conversion manifest, check path scope, existence, size, optional checksums; also check required artifacts | ego, physical robot, UMI | Asset manifest, outputs, checksums | Missing files warn; existing path/size/checksum mismatches fail. Without a conversion manifest, only required existence is checked, not manifest/checksum agreement |

### A.2 Timeline and synchronization checks (7 items)

See §4.3. Distinguish four kinds of evidence: the presence of a timeline, matching sample counts, overlapping endpoint ranges, and synchronization at individual time points.

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | FLT-002 | Video length and signal alignment<br>Video length and signal alignment check | Check nonempty reference signals, shapes, video counts; distinguish same-axis length from cross-axis mapping. Numeric samples may support quick diagnosis | ego, physical robot, UMI | Signals, video frame axes, cross-axis mappings | Same-axis length/shape violations fail; missing cross-axis mappings warn as unverified. Preserve non-finite values found by sampling; absence in a sample does not prove full finiteness. EXT-030 and specialized full scans cover required finiteness. Mapping existence does not establish synchronization |
| 9 | FMT-005 | Segment reference axis and interval validity | Convert boundaries to frame intervals; check reversal, emptiness, bounds, overlap using timeline, metadata, or signal length | ego, physical robot, UMI | Segment intervals, reference axis, length | A missing segment file is not applicable. Fail on file corruption, inverted, out-of-bounds, or overlapping intervals, or a violation of the nonempty interval requirement. An indeterminate reference length produces an unverified warning. |
| 10 | FMT-009 | Timestamp alignment input completeness | Check nonempty main/required aligned axes, bound-signal lengths, and declared manifest lengths | ego, physical robot, UMI | Required axes, bound signals | Fail when a known signal or manifest length disagrees with the timestamp count. A missing or empty required timeline produces an unverified warning. Retain the underlying cause of a read failure due to corruption. List unreadable bound signals in the details. |
| 11 | FMT-010 | Timestamp sequence validity<br>`mbdf` · Timestamp sequence validity<br>`lerobot` · Timestamp sequence validity (LeRobot source-format variant) | For LeRobot v3, check finiteness, ordering, and minimum sample count in each episode's original timestamp column. Optionally audit deviations from the nominal period. For converted outputs, check ordering and minimum sample count on their timelines. | ego, physical robot, UMI | Timestamp sequences, sampling declarations | Fail on decreasing timestamps, disallowed duplicates, or too few points. A non-finite value in the source column fails. Warn if a configured source-period tolerance is exceeded. The converted-output variant is not applicable if the output supplies no timeline. |
| 12 | FMT-011 | Common time range across sources | Intersect endpoint ranges of strictly increasing axes; check overlap duration and main-stream samples within it | ego, physical robot, UMI | Multiple axes, minimum overlap | No overlap, too-short overlap, or no main-stream samples fails. Checks endpoint ranges, not internal continuity gaps |
| 13 | FMT-012 | Frame alignment tolerance and interior gaps | Compare master timestamps in the common range with each follower using nearest time or interpolation bracket width. | ego, physical robot, UMI | Master and follower timelines, per-stream tolerances | Fail on interior gaps or when no usable aligned range exists. Edge frames may be trimmed under the configured policy. The check applies to the delivered timelines. |
| 14 | FMT-013 | Interpolation input shapes<br>Interpolated data convertibility | Require at least two samples and a supported channel count for signals to be interpolated. The default requires a 2D array. With the 2D constraint disabled, treat a 1D sequence as one channel. An empty list of supported dimensions accepts any channel count. | ego, physical robot, UMI | Signals, times, dimensions for interpolation | Input shape violations fail. Does not inspect interpolation algorithms, discrete-event semantics, rotation interpolation, or outputs |

### A.3 Motion and pose checks (4 items)

See §§4.4 and 4.6. Displacement, stillness, and action dimensions each have their own reference and decision criteria.

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 15 | FLT-004 | Prolonged simultaneous stationarity<br>Static joint frame detection | Align the signals first. By default, compute each channel's rate of change from adjacent timestamps. A transition is still only when every channel is below the threshold. Acquisition gaps break a run. Automatic configuration enables scale estimation for a single state vector without declared units. If estimation is enabled and fixed scales are absent, normalize each channel by its episode P95−P5 span. Use the full observed range if that span is zero, or 1 for a constant channel. | ego, physical robot, UMI | Multichannel numeric signals, timelines, scales | Mark continuous stillness only when it exceeds the configured duration. The normal mode produces a sampling-exclusion mask. Scales inferred from the episode produce an audit mask only. In default timestamp mode, missing timing or scale information that prevents evaluation produces an unverified warning. Explicit nominal-rate mode compares per-step changes and converts duration using the nominal frame rate. A defect measurement for per-use aggregation requires gating to be enabled and the constraint source, version, description, and affected uses to be declared. |
| 16 | FLT-007 | Maximum pose displacement from the first frame<br>Camera origin distance check | Take the first three position coordinates of the selected signal. Compute each frame's 3D Euclidean displacement from the first frame and report the maximum. The camera origin may also be obtained from camera extrinsics. | ego, physical robot, UMI | Position trajectories, units, declared distance constraints | Fail when maximum displacement exceeds `max_distance` (meters). Equality is within the limit. Without a limit, report the measured maximum and an unverified warning. For example, a device configuration specifying 2.83 m applies only to that device. Fail on an empty sequence, too few position coordinates, or non-finite coordinates. |
| 17 | FMT-007 | Pose shape, rotation, and timeline<br>Raw pose shape and timeline | Check declared pose shapes and mathematical rotation validity; require axis bindings when mandated and check existing axis lengths/order | ego, physical robot, UMI | Poses, rotation representation, timelines | Fail on invalid pose shape, rotation, or non-finite values, or on length or ordering violations in an existing timeline. Record a defect mask for invalid frames where applicable. Valid poses with no timeline produce an unverified warning. |
| 18 | FMT-014 | Action channels, indices, and dimensions<br>Action source values, indices, and dimensions | Check action-array dimensions, selected source indices, total channel count, signal lengths, and the default values at padded positions identified by available masks. | ego, physical robot, UMI | Action channels, indices, lengths, validity | Fail on incorrect dimensions, indices, or mask shape, or on a signal-length difference beyond tolerance. Fail on non-default padded values only when default padding is enforced. Action units and physical provenance are outside scope. |

### A.4 Camera parameter and calibration checks (5 items)

See §4.4. Identify each camera, imaging model, image dimensions, and the static matrix or frame range inspected.

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 19 | CAM-001 | Camera intrinsic numeric validity<br>Camera intrinsic validity check | Check finite intrinsics, positive focal lengths, focal ratio, last matrix row, principal point; check distortion finiteness/declared bounds when available | ego, physical robot, UMI | Intrinsics, imaging model, distortion declarations | Fail on invalid matrices or distortion coefficients, missing coefficients required by the declared model, a principal point outside the image, or a focal ratio or distortion value outside its declared bounds. Checking the principal point against the image requires video dimensions. An off-center principal point triggers review by default and may fail if centering is required. If coefficients lack plausibility bounds or the imaging model is missing, report completed and blocked checks and issue a partially verified warning. |
| 20 | CAM-002 | Pinhole horizontal field of view<br>Camera field-of-view check | Compute horizontal FOV from focal length, principal point, video width; compare configured range and aggregate per-frame extrema | ego, physical robot, UMI | Pinhole intrinsics, image size | Compute field of view only for a declared, supported pinhole model. Fail outside the allowed range. Warn on nonzero intrinsic skew or missing video dimensions. An undeclared model, a fisheye model, or another unsupported model produces an unverified warning. A pinhole result cannot establish a pass for those models. |
| 21 | CAM-003 | Extrinsic rigid-transform validity and mounting distance<br>Camera extrinsic validity check | Check finiteness, orthogonality, determinant, homogeneous last row, counts; verify declared mounting distance with references | ego, physical robot, UMI | Extrinsics, base references, mounting constraints | Fail on rigidity or count violations, or a verified mounting distance above its limit. Mathematical validity does not establish the coordinate frame or direction. See §4.4 for independent observation of direction. Where mounting distance is required but context is insufficient, record it separately as unverified even if matrix checks pass. |
| 22 | FMT-018 | Intrinsic shapes and model declaration<br>Camera intrinsic constructibility | Check static/per-frame intrinsic shapes and declared versus required rectification model | ego, physical robot, UMI | Intrinsics, model, dimensions | Shape/model mismatch fails; undeclared model warns. CAM-001 checks numeric validity. No post-crop/resize geometry accuracy validation |
| 23 | FMT-019 | Extrinsic shapes and temporal adaptation<br>Camera extrinsic constructibility and timeline coverage | Check matrix shapes, matching per-frame lengths, allowed single-frame broadcasting, or overlapping-time mapping conditions | ego, physical robot, UMI | Extrinsics, representation, timelines | Nonadaptable input fails; unavailable reference axis warns. Single-frame broadcast does not prove a stationary camera; temporal overlap does not establish full synchronization |

### A.5 Video and image quality checks (4 items)

See §4.5. Distinguish evidence from video stream headers, packet counts, and counts of frames actually decoded.

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 24 | FMT-022 | Crop declarations and output dimensions<br>Image transform shape and crop validity | Check nonempty crop after normalized-bound clamping, and minimum output width/height | ego, physical robot, UMI | Crop declarations, original/output size | Empty crops or undersized output fail; unparseable declarations warn. Does not verify calibration updates or retention of critical manipulation regions |
| 25 | FMT-023 | Decoded output video frame counts<br>Video graph batch and stream EOF consistency | Decode each stream to its end. Compare the decoded count with the conversion mapping, falling back to the header frame count when the mapping declares none. Among streams still lacking a declaration, compare actual decoded counts with each other. | ego, physical robot, UMI | Decoded frames, expected counts | Fail on zero decoded frames, a decoded count differing from the declared value by more than the tolerance, or unequal actual counts among multiple undeclared streams. If decoding throws an error after at least one frame and the counts still agree, the report can pass. The stream's error field retains the exception. |
| 26 | FMT-024 | Video output uniqueness, non-emptiness, and counts<br>Video output uniqueness, non-emptiness, and frame count alignment | Require exactly one same-named video per stream in the selected directory, no duplicate/empty manifest entries, and consistent counts/differences | ego, physical robot, UMI | Video manifest, content IDs, counts | Missing video warns; duplicate entries, zero frames, or excessive differences among existing videos fail. Counts use headers or nonempty packets, not full pixel decoding. No arbitrary-shard reconstruction |
| 27 | VID-002 | Black and poorly exposed frame ratios | Measure nearest-rank P99 luma and the fractions of dark and bright pixels at full resolution. | ego, physical robot, UMI | Decoded RGB frames for each camera | Fail when a complete video exceeds the configured black-frame or exposure ratio (default 1% each). A prefix alone cannot establish a whole-video ratio. |

### A.6 Task and instruction checks (8 items)

See §4.7. FMT-025–027 and FMT-029–032 are optional in the full suite. Each produces its own report. Their results do not determine the overall status.

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 28 | TASK-001 | Task text format validity<br>Task text validity check | Parse the string, object, or list under the configured key as task text. Check normalized characters, configured length, placeholders, and the presence of a Unicode letter or digit. | ego, physical robot, UMI | Task text, language constraints | A missing file produces an unverified warning. Fail on a missing configured key, an empty message, or a type, length, or text-format violation, recording the reason. The check verifies text usability only. Agreement with the video requires separate evidence. |
| 29 | FMT-025 | Instruction list and field structure | Normalize content into a nonempty segment list of text or objects with instruction fields; optionally check annotation levels separately | ego, physical robot, UMI | Instruction lists, field definitions | Missing files, required levels, or fields warn; existing wrong types, empty lists, or corrupt JSON fail. Structure only; semantics require separate inspection |
| 30 | FMT-026 | Preliminary instruction boundary derivability<br>Boundary derivability for multiple instructions | For multiple segments, check at least one start/end/count field exists; optionally allow one boundary-free segment to implicitly cover the clip | ego, physical robot, UMI | Instruction intervals, boundary derivation evidence | Pass when at least one segment has a frame field or a single segment qualifies for implicit coverage. Multiple segments with no frame fields and no way to locate them produce an unverified warning. A pass does not establish that both boundaries can be determined for every segment. |
| 31 | FMT-027 | Instruction frame field integer types<br>Instruction frame field integer convertibility | Check that explicit start-frame, end-frame, and frame-count fields have integer type under the delivery schema, using the same convention as FMT-032. | ego, physical robot, UMI | Instruction frame fields, schema | Supplied frame fields must be strict integers. Fail on Booleans, floats, or numeric strings. A missing start or end produces an unverified warning. No type decision is made for an absent optional frame count. |
| 32 | FMT-029 | Instruction interval start/end order<br>Instruction interval ordering | Derive intervals from boundaries/counts and total frames when needed; check end is not earlier than start | ego, physical robot, UMI | Instruction intervals, reference length | Reversed intervals fail; nonderivable boundaries or unknown required total count warn. Not a standalone bounds, duration, or task-semantic check |
| 33 | FMT-030 | Continuous instruction interval coverage | Within annotation levels, group by declared actor and check required coverage for gaps, overlaps, order; allow concurrent groups | ego, physical robot, UMI | Intervals, levels/actors, coverage requirements | In the original order, the next segment must start one frame after the preceding closed interval ends. Fail on gaps, overlaps, or out-of-order intervals. With full coverage enabled, require a start at frame 0. With a subject field configured, check within each subject group and warn as unverified if the field is missing. FMT-031 checks the final endpoint. |
| 34 | FMT-031 | Instruction final frame alignment | Compare final segment boundary with declared task end; otherwise use reference video/metadata end, respecting interval convention | ego, physical robot, UMI | Final instruction, task end, reference axis | With full coverage enabled, fail if the last frame differs from the expected endpoint. With it disabled, record alignment and allow a pass. An unknown required total frame count produces an unverified warning. A configured endpoint outside the reference axis is a configuration error. |
| 35 | FMT-032 | Strict instruction artifact structure<br>Pre-write instructions.json validation | After conversion, read the written instructions.json and audit the segment list, instruction fields, explicit integer boundaries, and interval order against the writer contract. | ego, physical robot, UMI | Text, integer frame intervals, schema | Fail on an invalid text or frame-field type, an inverted interval, or another contract violation. Missing fields alone produce an unverified warning. Require explicit integer boundaries under the writer contract without inferring absent bounds. FMT-030 checks continuity and the required start, and FMT-031 checks the final frame. |

### A.7 Configuration and execution prerequisites (3 items)

These checks run once per inspection run. Record configuration errors and blocked inputs or dependencies. Count data defects separately.

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 36 | CFG-001 | Concurrency and cache parameter validity<br>Concurrency and cache runtime parameter assertions | Check allowed positive-integer concurrency/cache/batch resource values and optional concurrency ceiling | ego, physical robot, UMI | Runtime resource configuration | Violations are configuration execution errors. Does not check remaining resources or guarantee completion capacity |
| 37 | CFG-002 | Configuration references and object types<br>Configuration reference and object type integrity | Check modes, strict option types, converter registration/format match, explicit object references/types | ego, physical robot, UMI | References, adapters, object declarations | Invalid run mode, strictness setting, converter format or parameters object, explicit reference, or object type is a configuration error. Report the configuration groups actually inspected. Run parameters are checked even in the absence of explicit references. |
| 38 | CFG-003 | Input locations and format support<br>Input location configuration and format parsing support | Check nonempty manifest, valid locations/format declarations, corresponding support; optionally path existence | ego, physical robot, UMI | Input manifest, locations, adapter capabilities | Empty manifests, invalid locations, unknown/unsupported formats are configuration execution errors. Direct inspection requires installed native readers; a converter alone is insufficient. Conversion mode separately checks conversion capability. No content decoding or authentic role-binding verification |

### A.8 Use-specific interval selection and specialized audits (2 items)

These checks support sampling and review under the selected configuration. Deliver the text list, reference signal, or coordinate range used.

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 39 | BIZ-INSTRUCTION-SLICE-MASK | Instruction segment sampling exclusion<br>Instruction segment sampling exclusion mask | Map segments matching configured text lists to a reference signal frame axis and mark excluded | ego, physical robot, UMI | Instruction intervals, text policy, reference axis | Match text exactly after trimming leading and trailing whitespace. Clip closed intervals to the reference frame axis and emit a sampling-exclusion mask. Well-formed segments can pass even when none match. The mask does not participate in defect gating. |
| 40 | BIZ-XYZ-DISTRIBUTION | Audit of the end effector's 3D position distribution<br>End-effector position distribution audit | Take the first three columns of each selected signal. For each axis, report the mean, minimum, maximum, P1, and P99. Compare the absolute coordinate extremes with the configured limit. | ego, physical robot, UMI | 3D positions, coordinate declarations, ranges | Warn on coordinates beyond the bound or missing inputs. Fail on observed non-finite values. This audit does not independently verify the coordinate frame, units, or workspace baseline. |

## Appendix B: Reference catalog of specialized checks (informative)

This appendix covers 20 implemented checks. EXT-050 reads native MBDF episode containers directly and inspects LeRobot and MCAP containers before conversion. The others use the required signals, videos, or calibration in the converted output. When a conclusion depends on device limits, expected task behavior, or a sampling protocol, include the applicable declaration. For a video-prefix audit, state the range actually decoded. Follow Appendix A for applicability, evidence coverage, and masks.

### B.1 Timelines and synchronization (2 items)

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 41 | EXT-026 | Actual signal frequency<br>Actual signal frequency check | Compare mean frequency/median period to declarations; report jitter, gaps, inter-modality rate ratios | ego, physical robot, UMI | Native axes, expected rates | Declared frequency/period tolerance violations fail. Jitter/gaps are separate statistics/audits; modalities need not share rates |
| 42 | EXT-027 | Multi-stream endpoint time coverage<br>Multi-stream time coverage and start offset | The common interval runs from the latest start to the earliest end. The coverage denominator is the duration of the declared reference stream, or the span from the earliest start to the latest end across all streams if no reference is declared. Also report each stream's start offset and tail gap. | ego, physical robot, UMI | Multiple axes, coverage requirements | No common interval or declared coverage violation fails; without thresholds, statistics only. Does not verify valid samples at every instant within overlap |

### B.2 Motion and pose (5 items)

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 43 | EXT-006 | Gripper recording validity and opening range<br>Missing gripper opening records | Per side, check validity flags and whole-clip/window dynamic ranges against expected active sides | Physical robot, UMI | Gripper signals, validity, expected sides | For a side expected to actuate, fail if the entire episode lacks valid records and warn if valid records show too little motion. Without an actuation requirement, record a constant signal without a finding, but still warn if there are no valid samples. Mark long periods of low activity with an audit mask. The check is not applicable when all declared gripper signals are absent. |
| 44 | EXT-007 | Motion derivatives and spike audit<br>Motion signal velocity/acceleration anomalies and spike patterns | Compute positional/joint derivatives from actual time gaps; check configured limits and return spikes. Rotation uses adjacent angular magnitudes for angular speed and its change | ego, physical robot, UMI | Motion, real axes, derivative limits | Warn and emit audit masks for spikes or any declared speed or acceleration limit violation. Without limits, audit spikes only. Record partial or unverified coverage for missing or short signals. The check is not applicable when all declared signals are absent. |
| 45 | EXT-008 | Gripper spikes and ranges<br>Gripper opening spikes and range anomalies | For continuous opening, check declared range/return spikes; for discrete switches, allowed levels/short alternating intervals | Physical robot, UMI | Gripper signals, ranges or levels | Fail on continuous openings outside declared bounds and tolerance, or discrete readings outside the allowed levels. Warn on out-and-back spikes or rapid reversals. Without a continuous range, audit spikes only. Record reduced coverage for missing sides or short sequences. The check is not applicable when all declared gripper signals are absent. |
| 46 | EXT-009 | End-effector motion envelope<br>End-effector motion envelope violations | Compare declared position bounds, linear speed, and angular speed per frame. For each axis, compute the episode's range as maximum minus minimum. By default, the full suite checks only a ±5 m position bound on each axis (scope set to sanity). | ego, physical robot, UMI | End-effector poses, axes, envelopes | Fail when a violation persists for the configured duration or the whole-episode range exceeds its limit. Audit shorter violations. The default is a numeric sanity check. Declare device-specific bounds to check the workspace. Speed bounds require at least two samples. Record partial or unverified coverage when samples are insufficient. The check is not applicable if all specified poses are absent. |
| 47 | EXT-030 | Full required numeric object finiteness<br>Full finiteness scan of valid values | Scan all floating-point and complex elements of selected numeric signals for NaN and positive or negative infinity. Exclude positions marked invalid by an alignable validity mask. Report the scope actually scanned. | ego, physical robot, UMI | Expected numeric inventory, validity | Fail when the fraction of non-finite elements among inspected elements exceeds `max_nan_inf_ratio`, which defaults to 0. Even within tolerance, retain masks for non-finite frames that can be localized. Warn as unverified when selection or exclusion leaves required signals unscanned. |

### B.3 Video and image quality (6 items)

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 48 | EXT-014 | Consecutive repeated video frames | Measure adjacent-frame mean absolute luma differences. Count successive transitions at or below the repeat threshold. | ego, physical robot, UMI | Decoded frames, optional video timestamps | Warn on five or more consecutive repeated transitions by default. Static scenes may trigger this audit. |
| 49 | EXT-015 | Nominal frame rate and visual cadence audit<br>Nominal frame rate and actual visual cadence mismatch | Compare temporal sampling with container rates; identify periodic duplicate frames/time jumps in decoded scope | ego, physical robot, UMI | Frames, sampling axis, nominal rate | Warn on periodic repeated frames, jumps in time intervals, or measured frame rate differing from nominal beyond tolerance. Without a timeline, retain the available visual evidence only. Record partial coverage if decoding was limited to a prefix. |
| 50 | EXT-019 | Continuous low-visibility exposure intervals | Measure continuous runs of black, underexposed or overexposed frames, affected windows and overlap with declared key intervals. | ego, physical robot, UMI | Decoded frames, video rate, optional key intervals | Warn when a run exceeds one second by default or a key interval is affected. The configured exceedance verdict may be fail. Masks identify low-visibility frames for audit. |
| 51 | EXT-040 | Brightness range audit<br>Brightness range check | Convert decoded 8-bit RGB pixels to luma using BT.601. Compute mean luma in the configured region of interest, or over the full frame if none is set. Always assess low contrast from P95−P5 over sampled pixels of the full frame. | ego, physical robot, UMI | Frame brightness, valid regions | Warn when the fraction of frames with out-of-range mean luma or the fraction with low contrast exceeds its respective limit. Dynamic range is the within-frame P95−P5 luma span. Report coverage when only a prefix was decoded. Luma statistics do not establish whether critical objects are discernible. |
| 52 | EXT-043 | Periodic brightness and color cast audit<br>Flicker and color cast check | Analyze periodic peaks in decoded luminance; measure color-channel ratios against reference gains | ego, physical robot, UMI | Color/luminance time series | Warn when detrended luma shows a periodic peak meeting the criteria or the proportion of frames with a color cast exceeds the limit. With too few frames or an unknown frame rate, mark flicker as unassessed and still check color cast. An overall pass in that case does not rule out flicker. Report coverage if only a prefix was decoded. |
| 53 | EXT-044 | Video bitrate and size audit<br>Encoded bitrate and file size plausibility | Read container size, duration, bitrate, encoding, dimensions; compute bits-per-pixel metrics | ego, physical robot, UMI | Bitrate, size, duration | Bits per pixel equals bitrate divided by the product of width, height, and frame rate. Warn below configured thresholds. Record insufficient evidence if bitrate or bits per pixel cannot be derived. Only container metadata is inspected. |

### B.4 Tasks and instructions (1 item)

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 54 | EXT-020 | Task text field adaptation audit<br>Task text adaptation contract | Check separate raw/mapped task fields; detect suspected status/time/metadata contamination using configured rules | ego, physical robot, UMI | Task text, field declarations, raw text | Flag task text matching a metadata pattern for review. Missing required mapped fields or required raw text produce an unverified warning. If the raw field is optional and absent, note this in the summary and continue checking available text. No task text and no raw field is not applicable. |

### B.5 Task execution and sample validity (1 item)

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 55 | EXT-022 | Idle prefix/suffix audit<br>Excessive idle prefix/suffix | Locate initial/final waiting from adjacent changes or endpoint-relative offsets; configured holding signals may exclude stable grasps | ego, physical robot, UMI | Motion, axes, task endpoint evidence | The default adjacent-step mode emits an audit mask for leading and trailing idle frames. Endpoint-offset mode emits a sampling-exclusion mask for waiting intervals and can pass with a waiting note. Warn when the idle fraction exceeds the limit, no manipulation event is found, or evidence is insufficient. Neither mask participates in defect gating. |

### B.6 Data structure and completeness (4 items)

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 56 | EXT-050 | Source container structural integrity<br>`lerobot` · LeRobot container integrity check (LeRobot source-format variant)<br>`mcap` · MCAP container integrity check<br>`mbdf` · MBDF episode container integrity | For native MBDF, read episode JSON and tensor containers and validate the required root types. For LeRobot, check the episode Parquet file marker and footer, readability of the info, episodes, and tasks metadata, and the episode row count. On v3 the task table is read from the path declared in metadata, defaulting to meta/tasks.parquet; on v2 it is meta/tasks.jsonl. For MCAP, inspect the container summary and message count. | ego, physical robot, UMI | Raw container, structural/readability records (ingestion) | Fail on a damaged container, missing or corrupt required LeRobot metadata, or a record count below the configured minimum. An absent or unsupported LeRobot version produces an unverified warning. Warn if an MCAP summary is required and absent. A pass covers the container layer only. |
| 57 | EXT-053 | Specified metadata field completeness<br>Metadata field completeness | Check configured files/field paths for existing nonempty values; distinguish omissions from parsing/read failures | ego, physical robot, UMI | Metadata, paths, requirements | A missing required file or field, or an empty field, produces an unverified warning. Fail if an existing file cannot be parsed because it is corrupt. A pass means every configured field has a value. |
| 58 | EXT-054 | Required file manifest completeness<br>Required asset manifest completeness | Match configured patterns, minimum counts, empty-file rules; count extras | ego, physical robot, UMI | Asset inventory, count/nonempty requirements | The number of usable files matching each item must reach the required minimum. Fail if the count is short and a matching file violates the nonempty requirement. If absence alone accounts for the shortfall, warn as unverified. Extra files do not affect the verdict. |
| 59 | EXT-055 | Video capture parameter baselines<br>Capture baseline compliance | Compare encoding, pixel format, resolution, axis/container rates against configuration/metadata; check downsampling declarations | ego, physical robot, UMI | Encoding, dimensions, sampling, protocol baselines | Fail when actual parameters differ from declarations, or when the measured rate falls below the supplied native rate without declared downsampling. Warn when no parameters can be compared, a video is absent, or its container metadata is unreadable. Record the comparisons performed. |

### B.7 Camera parameters and calibration (1 item)

| No. | Operator ID | Check (description and catalog name) | Method | Applicable data types | Input data objects | Decision and coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | EXT-062 | First-frame resolution and calibration declarations<br>Resolution and declaration consistency | Read the stream header, decode the first frame, and compare its dimensions with the declaration. Check the principal point, display rotation tag, and pixel aspect ratio only for a single 3×3 intrinsic matrix. Per-frame intrinsics skip these three checks. | ego, physical robot, UMI | First frame, dimensions, calibration declarations | Fail if decoded dimensions differ from declarations or the principal point lies outside the image. Warn on an off-center principal point, display rotation, non-square pixels, or an assumed pre-resize calibration resolution. Decode only the first frame. Omit any dimension comparison for which no size was declared. |

## Appendix C: Dataset card and acceptance report template (informative)

The dataset card identifies the version, intended uses, and scope of the delivery. The acceptance report gives a conclusion and supporting evidence for each use. An evidence item may be cited once if its version and coverage are clear. If mandatory evidence is missing, enter “unverified,” give the reason, and identify the affected scope. For “not applicable,” cite the relevant condition in the applicability configuration.

### C.1 Dataset card

| Category | Information to enter | Source material |
| --- | --- | --- |
| Identity and scope | Dataset name and version, provider, delivery date, declared uses, applicability configuration version, and scope submitted for inspection and delivered | Version records, applicability configuration, asset and checksum manifest |
| Provenance and conditions of use | Source types and proportions, collection method and period, equipment, authorization scope, privacy handling, and use restrictions | Provenance statement, authorization and review records |
| Modalities and processing | Mandatory and optional modalities, field definitions, native and output rates, time anchors, units, coordinate frames, action semantics, and calibration version. Record conversion, estimation, and repair methods and the mapping from source to output. | Schema, equipment documentation, calibration and processing records |
| Distribution and scale | Target and observed distributions, critical combinations, long-tail gaps, and unknowns. Under §6, report raw scale, qualified scale, deduplicated effective scale, and available training windows separately. Identify overlap across uses and statistical denominators. | Distribution and scale statistics, deduplication and windowing rules |
| Splits and training selection | Group splits by session and duplicate cluster. Check near duplicates and overlap with external evaluation data. Record valid intervals, sampling rules, and the actual training manifest if training has taken place. | Split manifests, overlap review, sampling and training records |
| Maintenance | Known limitations, applicable versions, change and withdrawal procedures, and contact | Version and change records |

### C.2 Acceptance report

| Record | Evidence and reporting convention |
| --- | --- |
| Automated inspection scope | Link the run ID, input manifest, software and operator versions, resolved plan, and parameters. Record actual coverage by episode, camera, or signal. For partial video decoding, give the inspected frame range. |
| Individual and aggregate results | Read execution status (`execution_status`), verification status (`verification_status`), and verdict (`verdict`) separately from the raw report. Retain reasons, observations, thresholds actually used, and masks. Preserve measurements when no verdict is issued. Record the tool's overall status and counts by status separately. |
| Completion rate | The tool's completion rate (`summary.counts.completion_rate`) divides fully verified mandatory instances by selected, applicable mandatory instances. If the denominator is zero, enter “no applicable instances.” Under §7.2, separately record the evidence completion rate for the declared use, its numerator, denominator, and blocked requirements. Include the independent verification and human review that the use requires. |
| Sampling and independent review | List requirements, evidence IDs, sampling population, selected samples, methods, and conclusions. For human or model-assisted annotation, record instructions, tool or model versions, estimated error rates and confidence intervals, and adjudication of disagreements. List targeted reviews separately. |
| Conclusion and disposition by use | Under §7.2, enter “satisfied,” “not satisfied,” “incomplete,” or “pending review.” List confirmed defects, blocked requirements, affected intervals, review responsibility, and reinspection after repair. Link per-episode details under §7.6. Attach the independent evaluation report required by §8 for a model-performance claim. If no evaluation took place, enter “unverified.” |

Example statement for a declared use:

> Dataset [version], declared use [use], applicability configuration [version], scope of acceptance [batch, episodes, or intervals]. Acceptance status: [status]. Supporting evidence: [report and independent evidence IDs]. Outstanding or inapplicable requirements: [clause, reason, and affected scope].

For example, a batch may require verification that camera distortion coefficients lie within a device-specific range. If CAM-001 checks the intrinsic matrix and confirms finite coefficients but has no distortion bounds, retain its partially verified result. If all other mandatory requirements are satisfied, enter “incomplete” for this use. List the cameras affected and the device bounds still required.

### C.3 Reference mapping from raw tool reports to usage acceptance

Used with §7.2, this section summarizes common review conventions for translating raw automated-tool reports into evidence-verification statuses and usage acceptance conclusions. These mappings govern usage acceptance, do not waive mandatory evidence, and do not imply that any tool performs all mappings automatically.

| Raw report and review findings | Evidence verification and usage acceptance |
| --- | --- |
| Required object, units, limit mapping, or model file missing; no confirmed use violation | Preserve raw warn, fail, error, or not applicable and reasons. Blocked subitems are unverified, or skipped/errored according to execution. List missing-evidence warnings; acceptance is incomplete, without inferring numerical exceedance |
| Required illegal values, corruption, incorrect correspondence, or applicable-limit violations confirmed | Preserve defect evidence and raw results. Fail the confirmed requirement; acceptance is not satisfied. List any other uninspected scope separately |
| Confirmed violation and insufficient mandatory evidence coexist | Preserve all failures, missing evidence, and original reasons. Acceptance is not satisfied, with an incomplete list; do not downgrade confirmed defects to warnings |
| Report says warn + complete but decision evidence is insufficient | Keep the operator completion flag. Review affected subitems as partial or unverified. Incomplete mandatory verification means incomplete acceptance and exclusion from the evidence-completion numerator |
| Report says not applicable but the declared use requires the item | Preserve the raw status and reason. Separately record blocked requirements and unverified status under the delivery agreement. Keep incomplete items in the applicable mandatory denominator; tool inapplicability cannot waive acceptance |
| Pass means only policy/statistical calculation completed | Preserve pass and calculation scope. Do not infer quality gating completion. Review independent gate evidence/results when required by the use |

Common review examples:

| Example | Raw result and evidence | Reviewed usage acceptance |
| --- | --- | --- |
| Required model file missing, no other confirmed violation | Preserve raw status, missing-file reason, and blocked joints; limit verification is unverified | Incomplete, with a missing-evidence warning; no claim of joint exceedance |
| Joint limits/mappings sufficient; a joint exceeds the declared acceptance boundary | Preserve limit provenance, measurements, tolerance, exceedance scope, and tool result | Not satisfied; list any other incomplete mandatory scope separately |
| Tool says not applicable but delivery agreement requires the signal | Preserve raw status/reason; separately record expected requirement and missing evidence | Incomplete; retain the requirement in the applicable mandatory denominator |
| Policy calculation complete, mandatory gates lack evidence | Preserve calculation results and pending scope; do not equate calculation success with gate pass | Incomplete until mandatory gates complete or evidence justifies inapplicability |

### C.4 Minimal applicability configuration example

The example below illustrates a minimal versioned applicability configuration for “dual-arm tabletop physical-robot teleoperation → joint video and action supervision” (see §§2.3 and 2.4). Values are illustrative only and do not prescribe industry-wide thresholds; actual deliveries shall specify full parameters and clause-to-evidence mappings from device documentation, task protocols, and sampling designs.

```yaml
config_id: dual-arm-tabletop-joint-v1
spec_version: WM-DQ-2026-001/V2.11
declared_use: joint_video_and_action_supervision
data_type: physical_robot
embodiment: dual_arm_6dof_parallel_gripper
control_mode: teleoperation_joint_target_30hz

modalities:
  required: [cam_high, cam_left_wrist, cam_right_wrist, qpos, action, gripper_left, gripper_right, task_text]
  optional: [instruction_segments]
  inapplicable:
    - item: contact_force_ground_truth
      reason: No wrist 6-axis F/T sensor; direct force supervision is not claimed

timing_and_gating:
  reference_axis: state
  time_unit: s
  camera_to_state_tolerance_ms: 50.0        # Based on hardware sync error and 30 Hz frame period
  max_defect_duration_ratio: 0.02           # Computed after projecting onto reference_axis per §7.3
  max_continuous_defect_s: 0.5

thresholds_and_bounds:
  FLT-007: {signal: endpose_left, max_distance_m: 1.2, basis: device_workspace_spec_v2}
  VID-002: {max_black_ratio: 0.01, max_exposure_ratio: 0.01}
  EXT-030: {max_nan_inf_ratio: 0.0}
  CAM-001: {model: opencv_brown_conrady, distortion_bounds_ref: camera_calib_v3}

independent_evidence_and_sampling:
  provenance_and_privacy: required_batch_signoff        # §4.1
  reprojection_check: stratified_5pct_per_calib_batch   # §4.4
  task_and_outcome_audit: stratified_10pct_min_50_eps   # §4.7; allowed error <= 2% (95% CI)
  distribution_and_scale: batch_report_required         # §§5 and 6
```

## Appendix D: Data quality and delivery acceptance checklist (informative)

For each declared use, enter an evidence ID, scope, and conclusion for each row using the statuses in Appendix C.2. The operators listed are examples of supporting evidence. Use the actual inspection report to determine coverage. Identify the affected requirements and intervals if a promised signal is missing or mandatory verification is blocked.

| Item | Evidence in the inspection report | Additional checks by the provider or accepting party | Section |
| --- | --- | --- | --- |
| Provenance, authorization, and privacy | Locate submitted records in the input manifest. | Verify provenance, use and redistribution rights, privacy treatment and review, and remaining restrictions. | 4.1 |
| Assets and session binding | Check required sources, containers, fields, and artifact manifests. FMT-002 locates input grouping-key conflicts. | Reconcile inspection inputs with the delivery manifest. Use collection sessions or independent event evidence to confirm stream identities, viewpoints, and left/right assignments. | 4.2 |
| Timing and action correspondence | Use FMT-010, EXT-026, and EXT-027 to check temporal order, sampling frequency, and endpoint coverage. | Verify clock relationships, correspondence at individual times during critical events, and latency from command to measured response. | 4.3 |
| Calibration and spatial geometry | Check intrinsics, extrinsics, declared dimensions, and configured bounds. Identify cameras and frames covered. | Verify coordinate frames, units, calibration versions, and threshold sources. Provide independent observations or reprojection validation as the use requires. | 4.4 |
| Video and interaction visibility | Review decoded frame counts, brightness, flicker, and inspected intervals. | Verify that critical events, targets, and manipulation sites are discernible in the required views. Record occlusions and reviewed intervals. | 4.5 |
| Motion, actions, and additional sensors | Review numeric finiteness, motion spikes, declared motion limits, and gripper ranges. Identify the limits actually evaluated. | Confirm the sources of commands, targets, and measured states, together with device limits and action semantics. For contact, force, or tactile supervision, supply sensor calibration, units, errors, and valid coverage. | 4.6 |
| Tasks and annotations | Check text usability, instruction fields, and frame intervals. Record optional check results. | Verify task, acting subject, and outcome against collection records or video. Link sampling and adjudication records. | 4.7 |
| Defects, coverage, and disposition | Locate failures, warnings, partial or unverified results, skips, and execution errors. Distinguish defect, sampling-exclusion, and audit masks. | For each use, review applicability decisions, critical-event impacts, blocked items, and reinspection after repair. Reach a per-sample conclusion or a batch conclusion supported by the sampling design. | 4.8, 7 |
| Distribution, scale, and splits | Link independent statistics through input IDs and intervals on identified timelines. | Review target distribution and long-tail gaps, deduplicated effective duration, joint windows, sampling rules, split isolation, and leakage audits. | 5, 6 |
| Model performance and delivery | Link the versions, configuration, and report used in this inspection. | For performance claims, check the independent evaluation. Verify deliverables under §9.1 and record acceptance responsibilities, use restrictions, and version changes. | 8, 9 |

## Appendix E: Delivery requirements by data type (informative)

Identify the declared use and mandatory evidence under §2.4, then use this table to supply material specific to the collection method. The first three rows distinguish collection sources. The last three describe record characteristics that can overlap. For example, egocentric video with model-estimated hand trajectories requires both an egocentric source description and an estimated-label description.

| Source or record characteristic | Information to disclose at delivery | Evidence to verify for the declared use |
| --- | --- | --- |
| Egocentric (ego) | How the camera is worn or held, viewpoints, events, hand visibility, and provenance of any hand labels | For observation prediction, verify event visibility and continuity. For hand or action supervision, also verify valid label intervals, coordinate frames, and mappings. |
| Physical robot | Robot and end effector, collection mode, commands, targets and measured feedback, clock, and calibration. Mark autonomous, teleoperated, and takeover intervals. | Link observations, actions, and outcomes from the same interaction. For displacement, speed, or range limits, identify the device, units, reference position, and basis of the limit. |
| UMI-style | Handheld interface, pose estimation method, scale, gripper records, and derived-action calculation | Verify trajectory and gripper errors and valid intervals. A claim of transfer to a specific robot requires additional validation of coordinate mappings, reachability, and execution constraints. |
| Video-only or action-free records | Modalities actually supplied, observation use, timeline, and task evidence | Inspect for the observation use. If action supervision was promised and actions are absent, record the requirement as blocked. Padded values cannot serve as action ground truth. |
| Estimated or derived labels | Original observations, estimation or derivation method, version, uncertainty, and designation of estimated versus measured fields | Provide an independent reference, error estimates, and valid range. Correct shape and finite values establish only structural and numeric properties of the labels. |
| Simulated, synthetic, or model-generated records | Generation source, environment and method versions, label provenance, and scope of validation against real scenes | Report generated scale separately. For claimed use in real tasks, disclose domain differences, validation conditions, and known limitations. |

When a dataset supports multiple uses, record valid intervals and evidence separately for each. Joint video and action supervision requires correspondence between both modalities within the same window. Geometry or contact supervision requires applicable calibration or sensor evidence. For mixed sources, report effective scale and sampling proportions by source and use, treating overlapping intervals under §6.1. If mandatory evidence is insufficient, record the conclusion for the original use under §7.2. When the use changes, report the new scope, effective scale, and restrictions separately.

## References

These studies inform concepts and methods rather than directly establishing numerical thresholds. Interpret findings within their tasks and experimental settings.

1. Ye, S., et al. **World Action Models are Zero-shot Policies**. 2026. [Paper](https://arxiv.org/abs/2602.15922). Background on joint world prediction and action modeling for WAMs.
2. Open X-Embodiment Collaboration. **Open X-Embodiment: Robotic Learning Datasets and RT-X Models**. 2023. [Paper](https://arxiv.org/abs/2310.08864). Cross-embodiment organization and transfer.
3. Khazatsky, A., et al. **DROID: A Large-Scale In-the-Wild Robot Manipulation Dataset**. 2024. [Project and paper](https://droid-dataset.github.io/). Diverse real-robot scene data development.
4. Chi, C., et al. **Universal Manipulation Interface: In-The-Wild Robot Teaching Without In-The-Wild Robots**. 2024. [Paper](https://arxiv.org/abs/2402.10329). Handheld collection and robot transfer.
5. Lin, F., et al. **Data Scaling Laws in Imitation Learning for Robotic Manipulation**. ICLR 2025. [Paper](https://arxiv.org/abs/2410.18647). Experiment design for diversity, repeated collection, and expansion benefits.
6. Gupta, S. **We Looked at the Data**. Pantheon Research, 2026-09-24. [Article](https://pantheon.inc/research/we-looked-at-the-data). Embodied anomaly types, cross-modal audits, per-sample delivery methods.
7. Dyna Robotics. **Training Dyna-2 at million-hour scale, repeatably**. 2026-08. [Article](https://www.dyna.co/research/dyna-2-infrastructure). Inspection, training manifests, and version tracing; specific engineering choices are not specification requirements.
8. Dyna Robotics. **Dyna-2: A 1-Million-Hour Scaling Law for World-Action Models**. 2026-08. [Technical report](https://www.dyna.co/dyna-2). Supervision-use separation and scale experiment design; specific model results are not extrapolated as universal industry laws.
