# Flight and language evidence

See the [workflow and interpretation](../../flight_language_review.md).

- `episodes.jsonl`: all 1,017 camera episodes, intended tasks, observed events,
  timestamps, feasibility metrics, source hashes and blank manual-language fields.
- `trials.jsonl`: 179 unique retained rigid-body traces (239 source entries),
  including failures; 103 pass dynamics/task checks and 76 are rejected.
- `missing_evidence.json`: 123 older stress-report entries without retained raw
  traces, plus one recorded incomplete build/execution. These are not passes.
- `acados_qualification.json`: final latest-controller sweep, 10/18 passing,
  no tuning admitted; source, solver and downstream-patch provenance included.
- `recording_reaudit.json`: fresh saved RGB/state/PhysX/mask checks for all 17
  previously qualified geometric-controller examples.
- `video_time_audit.json`: frame count, frame timing and video-duration checks for
  all 1,017 review videos. Segment labels use the same simulation clock.
- `summary.json`: scope, verification outcomes and artifact hashes.

Relative source paths resolve from the repository root. Large raw outputs remain
local. The portable records contain no manually reviewed labels yet. The working
labeling page is `outputs/synthetic/language_review_20261120/index.html`; rebuild
it with the documented catalog export command when the source outputs are present.

The new acados trials used CPU dynamics only. Existing recordings were audited
without launching Isaac. No 1,000-episode controller-driven replacement dataset
was generated, because the required CPU qualification did not pass.
