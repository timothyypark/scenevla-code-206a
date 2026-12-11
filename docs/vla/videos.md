# DroneVLN and Astra videos

Each 30 fps gallery lists missions by instruction. Each row has four individual feeds and three comparisons in playback order: DroneVLN cockpit/world, DroneVLN world beside Astra world, and Astra cockpit/world.

| Gallery | Matched starts | Original feeds | Comparisons |
|---|---:|---:|---:|
| [Warehouse Night 2, blue-mat starts](evidence/warehouse_blue_mat/videos-30fps/README.md) | 11 | 44 | 33 |
| [Warehouse Night 2, photo-matched layout](evidence/warehouse_photo_layout/videos-30fps/README.md) | 11 | 44 | 33 |
| [Warehouse Night 2, original prism layout](evidence/warehouse_prisms/videos-30fps/README.md) | 11 | 44 | 33 |
| [Earlier Ben-3ep checkpoint comparison](evidence/ben_checkpoint_comparison/replays-30fps/README.md) | 9 | 36 | 27 |

## Reels and earlier evaluations

- Ben-3ep single-backend and comparison reels. [DroneVLN](evidence/ben_checkpoint_comparison/openvla.mp4) · [Astra](evidence/ben_checkpoint_comparison/astra.mp4) · [Side by side](evidence/ben_checkpoint_comparison/paired.mp4) · [27 short mission clips](evidence/ben_checkpoint_comparison/clips/)
- Earlier Codex/OpenVLA evaluations. [40 matched starts with the map overlay](evidence/controller_robustness/matched-starts.mp4) · [Calm-flight recordings](evidence/calm_flights/README.md) · [Codex task videos](evidence/codex_task_eval/videos/)
- On the project workstation the 40 individual map-overlay clips are under `outputs/waypoint_validation/matched-map-videos/clips/`. The earlier calm-flight solo and paired clips are under `outputs/waypoint_validation/calm-flights/video/`, and the individual Codex task recordings are under `outputs/waypoint_validation/codex-task-eval-v1/video/`.

## Warehouse Night 2 free-camera flythroughs

| Film | Camera move | Duration |
|---|---|---:|
| [Aisle approach](evidence/warehouse_flythroughs/aisle.mp4) | Starts 17 m down the aisle of the full million-Gaussian reconstruction, glides toward the flag and turns toward the workbenches. | 36 s |
| [Exterior cutaway](evidence/warehouse_flythroughs/cutaway.mp4) | Starts about 31 m from the course center and descends into a presentation crop of the reconstructed floor and walls. | 30 s |

Both films are clean, single-view 1920 × 1080 videos at 30 fps. The cutaway uses 720,688 original Gaussians; its floor and walls are visible from outside because the surrounding reconstruction and roof are cropped for this shot. Earlier local flythroughs are in `outputs/warehouse_night_2_flythroughs/`, under `diagonal_sweep`, `inward_orbit`, and `figure_eight`.
