# Codex and OpenVLA-Mini on the original controller missions

## Waypoint accuracy on 400 matched camera frames

Both models returned predictions for every frame. The 400 image files and their pose and instruction records matched byte for byte or field for field. Each of the 20 families contributed four frames from each of five held-out episodes. The table gives mean errors against the controller's achieved future pose. [Codex per-frame results](codex/exposures.csv) · [OpenVLA per-frame results](exposures.csv)

| Horizon | Codex position | OpenVLA position | Hold position | Codex heading | OpenVLA heading | Hold heading |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 s | 10.48 cm | 0.27 cm | 2.63 cm | 3.78° | 0.14° | 1.56° |
| 1.0 s | 20.97 cm | 0.52 cm | 5.23 cm | 7.33° | 0.29° | 3.12° |
| 1.5 s | 30.35 cm | 0.75 cm | 7.78 cm | 10.72° | 0.42° | 4.66° |

At 1.5 seconds, OpenVLA was closer in position on 370/400 frames and closer in heading on 303/400. For the 122 examples where the expert moved more than 10 cm, OpenVLA was closer in position on all 122. Mean errors on those moving examples were 1.57 cm for OpenVLA, 32.55 cm for Codex and 20.39 cm for holding still. Codex beat the stationary position baseline on 27 of the 400 frames, all in that moving subset.

OpenVLA had the lower mean position error in 19 of the 20 families. The remaining family was the facing-away dog search, which the expert performs by rotating in place. Codex matched its zero translation on all 20 sampled frames. Mean heading error there was 10.78° for Codex and 0.41° for OpenVLA. [Codex family, motion and horizon breakdown](codex/waypoint-errors.json) · [OpenVLA breakdown](waypoint-errors.json)
