# DroneVLN website plan and course handoff

**Working title — Can a drone follow directions through a warehouse?**

This is a planning package for the C106A/206A final project. It covers language-guided drone navigation in simulation and the work that made the experiments possible. It does not publish a site. The evidence snapshot is repository revision `4bae68b`, plus the explicitly identified workstation records. Confirm the team's project boundary before converting any of this material to first-person claims.

## Start here

| Deliverable | What to use it for |
|---|---|
| [Technical dossier](project-dossier.md) | Long-form source material, design rationale, coordinate conventions, control, data lineage, experiments, results, failures and next experiments. Sections T01–T15 are stable handoff units. |
| [Visual and video plan](media.md) | Specific clips and stills, captions, edit sequence, diagram briefs, hosting decisions and accessibility checks. |
| [Matched run index](matched-runs.csv) | 42 rows pairing the scored flights with their four source feeds and three comparison edits. Use the paths and outcomes to find evidence and build a later gallery. |
| [Existing video library](../videos.md) | Human-readable galleries for every matched start, the earlier experiments and the free-camera films. |

**Best lead.** Give the reader one instruction, “Fly through the right opening of gate 2, then look at the dinosaur.” Show the two flights from the blue mat [side by side](../evidence/warehouse_blue_mat/videos-30fps/gate_2_right_to_dinosaur/2-worlds.mp4). Astra completes the route. DroneVLN gets 16 of 16 plans accepted and still misses the opening. Ask how a controller can follow commands accurately while the mission fails. Use that question to introduce the rest of the system.

**Draft summary for the landing page**

> We tested whether a drone could turn a sentence, an onboard image, its pose and a map into a sequence of short flights. A learned drone policy and a general-purpose model issued waypoints to the same simulated aircraft. We checked what the aircraft actually did, including whether it cleared the entire gate and stopped with the requested object in view. In the photo-based warehouse layout, Astra finished 10 of 11 missions and DroneVLN finished one. Moving the launch positions over the blue mat brought Astra down to five completions. DroneVLN still finished one, on a different task. The change exposed a problem that an accurate waypoint tracker alone could not solve.

Pair this with a visible **simulation · known map · inference paused** label. This paragraph deliberately features the strongest controlled comparison. Link the complete trial table beside it. If the course work stopped earlier, move later experiments to a dated extension page and change the lead accordingly.

## Scope decisions to resolve before writing in the team's voice

1. **Course and time boundary.** The supplied EECS/BioE/ME C106A/206A instructions say *Spring 2026*. The repo dates many of these experiments to November and December 2026. Ask which term, milestone and submission rules apply, which work was shown at Showcase and which work belongs in a later update. Preserve dated evidence. Do not backdate results. The brief refers to a separate project guidelines document. Request that and the actual lectures before asserting course coverage.
2. **Hardware boundary.** The strongest demonstrated system here is simulated autonomy, a real transmitter controlling a simulator, and actual flight-controller software running in software-in-the-loop (SITL). The brief calls for a working demo on real hardware and permits video for safety. Confirm the approved demo scope with staff. Obtain evidence of whatever the team actually demonstrated, including photos and component details. No evidence here establishes autonomous physical aircraft flight.
3. **Authorship.** Collect team number, designation, names, short bios, contributions, credits for inherited work, source links and publication permission. Confirm who collected the scene, flew, designed assets, trained, integrated, tested and edited. Names in code and filenames alone cannot assign student credit.
4. **Access.** Decide which repo revision and assets can be linked publicly, whether each video may be redistributed, and where large files will be hosted. A tracked file, a private dependency and a public download have different access conditions. Keep the Google Slides sharing requirement separate from the intended public website audience.

## Reader journey and proposed repo structure

Use a short report with seven clearly marked sections, one searchable or filterable evidence gallery, and a deeper technical appendix. A reader should be able to understand the experiment on a phone without waiting for the first MP4. Someone grading the class connections should be able to follow a figure to its derivation, implementation and test. A technical reviewer should be able to find a failure with the same ease as a success.

The following is a **future** layout. Only the planning material under `docs/vla/website/` is needed now. Directory names below the future `website/` root denote responsibilities and can be adapted to the selected static site tool.

```text
docs/vla/website/                 planning package and editorial handoff
  README.md                       this plan, rubric and decisions
  project-dossier.md              technical claim inventory
  media.md                        shot list, captions and figure briefs
  matched-runs.csv                pair key, results, source records and media locations
  course-map.md                   later, reviewed lecture-to-evidence mapping
docs/vla/evidence/                existing experiment reports, CSV, checks and master media
drone_vla/  flightstack_sim/      existing executable implementation
configs/vla/  assets/             scene definitions and versioned source assets
scripts/  checkpoints/            runbooks, setup, model restoration and provenance
website/                          future GitHub Pages source only
  index                           brief overview and links to all seven sections
  content/                        introduction, design, implementation, results,
                                  conclusion, team and additional materials
  gallery/                        filtered runs, stable links to one matched pair
  methods/                        diagrams, derivations, protocols and limitations
  data/                           reviewed public figures, claims and media manifest
  assets/                         small approved posters, photos, SVGs, captions
  transcripts/                    accessible text with speaker and visual cues
.github/workflows/                later, build and deploy the approved static output
```

- Keep raw experiments in their current locations. Cite a pinned revision and use project-relative links. Preserve original run IDs when assigning short public labels. Never deploy the entire repository, `docs/` or `outputs/`. Check project-path links from a subdirectory such as `/isaac_drone_vla/`.
- Plan for a build that consumes only reviewed public content. Keep assistant notes, unresolved attribution, credentials, private photos, recordings, training environments and model archives outside the deployable tree. Check repository visibility before sharing the plans themselves.
- Treat the CSV here as a snapshot. Regenerate or compare it against the four study CSVs when results change. A future public manifest should add public URLs, exact instruction, version, accessibility files and rights status. Avoid a second hand-edited copy of the scores.
- Keep the most useful evidence on the report page. Put all 42 pairs and alternatives in the gallery. Offer a lightweight static table even if interactive filters are added. Secondary views should link back to the question and pass criteria.

## Section-by-section editorial plan

The row IDs follow the supplied report headings and subparts. Word counts are editorial targets for the public report, not requirements. Keep the technical detail in the appendix and link directly to it.

| Section and target | What the reader should learn | Required coverage and evidence | Suggested artifact |
|---|---|---|---|
| **1. Introduction** · 180–250 words | Why a task can fail even after the landmark appears in view | **1a** Goal of instruction following. **1b** Spatial grounding, timing, safe traversal, task progress and stopping. **1c** Potential inspection, inventory and training applications with explicit assumptions. T01, T02. | One readable command, a view of the actual scene, M11 and a link to the narrated film. |
| **2. Design** · 350–500 | What had to work and which trade-offs mattered | **2a** Criteria table with observable tests. **2b** Known map, measured pose, two waypoint policies, shared executor. **2c** Short horizon vs progress, speed vs braking, realism vs throughput, paused vs live. **2d** Robustness to starts, resource cost, software recovery and unanswered physical durability. T01–T07, T14. | Architecture and timing diagrams. Explain where the feedback loop closes. |
| **3. Implementation** · 600–900 plus appendix | How to build, run and measure the complete loop | **3a** Verified physical devices vs digital plant, with photographs and diagrams. **3b** Parts table with roles, versions, supplier or source and credit. **3c** Code and dependencies, launch scripts, map, data and model pipeline. Document actual ROS and asset formats. **3d** One numbered end-to-end walkthrough. T02–T11, T15. | Transmitter photo pending, scene layers, annotated waypoint transform, matched training examples, code links. |
| **4. Results** · 400–600 plus charts | Which missions worked under which conditions | **4a** Counts per setup, task-family breakdown, latency, passage and failure analysis. **4b** Pictures, a linked purpose-and-action video and readable scorecards. T10–T14. | Full summary table, one matched success, one matched failure, one controlled start change, link all trials. |
| **5. Conclusion** · 200–350 | What the evidence warrants and what failed | **5a** Revisit each design criterion. **5b** Difficulties with fast references, state alignment, partial gate exits and scoring. **5c** Workarounds, ideal sensors, prompt hints, simulation clock and prioritized tests. T14–T15. | One failure annotated at the decisive event, brief roadmap with measurable tests. |
| **6. Team** · 50–90 per person | Who did which work | **6a** Confirmed names, short bios and approved portraits if desired. **6b** Specific work, collaborators and evidence. Separate prior infrastructure, pilot, calibration, model and asset credits. | Team cards and acknowledgments with links approved by the team. |
| **7. Additional materials** · indexed | What can be examined and reproduced | **7a** Code, relevant launch files and robot descriptions if used. **7b** Original CAD if designed. **7c** Verified data sheets. **7d** Photos, videos, score data and runbooks. **7e** Accessible public project links. T15 and media plan. | A dependency and artifact table with access status, links, revision and license. |

### Decisions for the later site author

- Put a two-sentence answer and the most diagnostic clip before the history. Build from the system's purpose to a single flight, then compare cohorts. Avoid a chronology of repository commits.
- Put a small **What the model sees** panel beside **What the viewer sees**. Include a real inference image and a map excerpt. Identify replay interpolation and post-production labels. Keep the world camera out of the policy-input diagram.
- In Results, label each number with the exact policy, scene, start group and denominator. Show both the earlier 40-start reversal and the checkpoint experiment in a separate subsection. Expose their differences before readers compare percentages.
- Use a visible date or revision beside added work after Showcase. Provide a short “Shown at Showcase / Added later / Still planned” table using team-confirmed dates. No run should silently appear in two totals.
- For any unneeded deliverable such as custom robot CAD or a URDF, say which model format was actually used and why. Verify applicability with the team. A supplied USD gate does not prove the team fabricated a gate.

## Handoff for mapping to class material

Use the table to direct the next agent's search. These are candidate connections, **not claims about lectures**. Use the actual course notes to supply exact topic names, notation and page references. Retain only links supported by both sources.

| Candidate topic | Where to look | A concrete connection to demonstrate | Boundary to preserve |
|---|---|---|---|
| Rigid transforms and frames | T03–T05 | Rotate a forward-left displacement into the map, derive the inverse, check a 90° example. | The model's offset frame uses yaw only. Camera orientation uses the full attitude. |
| Camera projection and calibration | T03, T04, T12 | Relate a 3D object to its projected view and explain how registered photographs constrain a floor position. | Measured simulator state and offline photo registration do not establish online localization. |
| Configuration space and collision checking | T05, T06, T12 | Draw an aperture shrunk by the vehicle radius and the admissible interval along its normal. | A point crossing and a complete finite-body exit are different tests. |
| Dynamics, actuation and feedback | T02, T06, T07 | Identify state, reference, plant, actuator lag and measurement bias. Follow a disturbance around the loop. | Do not credit team members with upstream control theory or present simulated performance as hardware qualification. |
| Interpolation and trajectory generation | T06, T09 | Contrast continuity at a collection knot with endpoint braking in the online executor. | Show exactly which implementation has continuous acceleration. |
| Time, sampling and software integration | T04, T07, T08 | Place exposure, control ticks and request wall time on separate axes. | Observation cadence, playback fps, firmware steps and inference rate are distinct. |
| Planning and sequential decisions | T08, T11–T14 | Express route completion as an ordered sequence of passage and dwell predicates. | An evaluator tracking phase does not give that phase to a policy. |
| Learning from demonstration and testing | T08–T11, T13 | Compare achieved labels, action range, split strategy and closed-loop distribution shift. | Treat ML topics as extensions when the course has no direct coverage. |
| Experimental design and uncertainty | T10–T14 | Explain controls, a paired launch change and confounds across benchmarks. | Repeated frames in a trajectory are correlated and each start has only one rollout per backend. |

Suggested next file, `course-map.md`, should contain one row per proposed connection with **course source and page**, **exact course term**, **project unit**, **equation or mechanism**, **evidence path and symbol**, **implementation vs analogy vs future extension**, **figure**, **website section**, **student contribution to verify** and **confidence / unresolved question**. Add a short list of exclusions. Examples worth excluding without new evidence include online SLAM, a proved closed-loop stability bound, an aircraft safety guarantee and real-world autonomous success.

**Prompt to pass to the next agent**

> Read this plan, the technical dossier, the media briefs and the matched run index. Use the supplied course notes and assignment documents as the authority on what was taught. Build a source-cited mapping in `docs/vla/website/course-map.md`. For each candidate, show the actual line of reasoning or calculation, point to the relevant code and measurement, and propose one figure or sentence for the report. Explain where the analogy ends. Mark material from prior infrastructure, other collaborators and post-Showcase work. Preserve distinctions between human simulator flight, synthetic controller flight, policy flight and free-camera replay. Keep the four matched cohorts and the historical studies separate. Identify missing team, hardware and lecture evidence explicitly. Recommend the strongest three to five connections for the main page. Keep other verified topics in an appendix. Stay in planning mode.

## Presentation and publishing checklist

The following dates and logistics are from the supplied **Spring 2026** brief. Confirm applicability before scheduling anything.

- **Slides** — Google Slides link via the Ed form by May 7 at 11:59 pm, no PDF. Show team number, names and 106A/206A designation on slide one. Verify Berkeley-wide viewing/editing for slides and embedded media. Allow the stated two to three hours for video encoding. Check the ambiguous instruction about edits after submission against the current Ed post.
- **Showcase** — 13 minutes total, with ten for presentation plus demo and about three for questions. Prepare for roughly ten minutes of setup, bring adapters, restore shared equipment and attend the other presentations in the assigned block. Everyone speaks. A six-minute talk could spend 45 seconds on the goal, 75 on design, 90 on implementation, 90 on results and 60 on failures and extensions. Reserve four minutes for the approved working demo. Identify which portion is live and which is recorded. A film alone does not establish compliance with the hardware requirement.
- **Website** — the brief lists the URL on Gradescope by May 15 at 11:59 pm. Include purpose and action in the linked video material, visible project images, all seven sections, major changes after Showcase and working supporting links. Test as an unauthenticated visitor as well as with the required campus access.
- **Before build** — confirm scope and attribution, complete the course mapping, collect missing photos, hardware documentation and permissions, approve the narrative and shortlist, then create the future site source. Build the landing page and results first, follow with implementation and methods, add team and materials, and finish with gallery and accessibility testing. Deploy only after public-content review.
- **Before sign-off** — check each quantitative claim against its cited cohort, every clip against its logged outcome and all legends against actual left/right orientation. Check clarity without autoplay or sound. Verify direct links, transcripts, small-screen tables, keyboard navigation, mobile playback, captions, video seek, poster fallback and links after a clean build. Have each member confirm their contribution and the physical-demo wording.
