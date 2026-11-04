# End-to-end fixtures

- `fall.json`, `adl.json`: the skeletons of two own recordings, `replay/corridor_side_2`
  (a fall) and `replay/corridor_walk_1` (walking), as extracted for training with
  MediaPipe Pose Landmarker heavy. Only landmarks, no images.
  Shape: `{"name", "source", "frames": [{"t_ms", "landmarks": [33][3] | null, "visibility": [33] | null}]}`.
- `fall.webm`, `adl.webm`: blank 4:3 videos of the same length at 15 frames/s (WebM, which
  Playwright's Chromium plays). Made with
  `ffmpeg -f lavfi -i color=c=gray:s=160x120:r=15 -t <seconds> -c:v libvpx -b:v 20k fall.webm`.

The test plays a blank video with `window.__SG_POSE_FIXTURE__` set, so the app takes the
poses from the fixture instead of running MediaPipe (`src/monitor/fixtureEngine.ts`).

Why these clips: with bundle 3.0.0-rc.2 the fall clip's probability reaches 1.0 (23 windows
above the alert threshold) and the walking clip stays under 0.02, so the test checks the
product's plumbing rather than a borderline model decision. If a future model changes
that, pick clips that it scores clearly.
