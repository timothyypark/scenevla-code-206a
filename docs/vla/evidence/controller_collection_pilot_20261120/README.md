# Qualified new task examples

All three examples passed all three CPU stress cases, actual Isaac/PhysX flight,
recording integrity and rendered attention. See [summary.json](summary.json) and
[qualification.json](qualification.json). They are a pilot for the separate
1,000-flight campaign, not evidence that the full campaign has finished.

| Preliminary instruction | Video | Sampled RGB |
| --- | --- | --- |
| Turn toward the dinosaur, approach it, and observe it | [Watch](review_videos/approach_dino.mp4) | [Frames](contact_sheets/approach_dino.jpg) |
| Pass gate 2's lower opening, turn around, approach and look at the dog | [Watch](review_videos/gate_two_then_dog.mp4) | [Frames](contact_sheets/gate_two_then_dog.jpg) |
| Pass gate 2's upper opening, then gate 1's lower opening | [Watch](review_videos/gate_two_then_one.mp4) | [Frames](contact_sheets/gate_two_then_one.jpg) |

[Episode records](episodes.jsonl) contain language drafts, timestamped segments,
executed events, metrics, source paths and hashes. Codex inspected these contact
sheets and refined the three preliminary descriptions. Full-video/manual label
review remains pending. Numbered gate identity and exact passage completion come
from synchronized execution evidence, not readable numbers in the pixels.

Videos/JPEGs use Git LFS; run `git lfs pull` after cloning. Raw lossless RGB,
120 Hz state, 480 Hz physics traces and masks remain in
`outputs/synthetic/collection_pilot_20261120`.
