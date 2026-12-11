# Real-World Test Set Collection Guide

## 1. The 8 Gesture Classes (`docs/examples/`)

| Folder Name | Reference | Pose Definition | Count |
| :--- | :---: | :--- | :---: |
| `stop` | ![stop](examples/0_stop.jpg) | Open palm facing camera (all 5 fingers extended) | 8–10 |
| `forward` | ![forward](examples/1_forward.jpg) | Index finger pointing up (other fingers curled) | 8–10 |
| `backward` | ![backward](examples/2_backward.jpg) | Closed fist facing camera | 8–10 |
| `left` | ![left](examples/3_left.jpg) | Two-finger gun (index + middle extended, thumb up) pointing to **your left** — **must point RIGHT in the saved photo** | 8–10 |
| `right` | ![right](examples/4_right.jpg) | Two-finger gun pointing to **your right** — **must point LEFT in the saved photo** | 8–10 |
| `speed_up` | ![speed_up](examples/5_speed_up.jpg) | Thumbs up | 8–10 |
| `slow_down` | ![slow_down](examples/6_slow_down.jpg) | Thumbs down | 8–10 |
| `no_or_other_gesture` | ![no_or_other](examples/7_no_or_other_gesture.jpg) | Mix: 4–5 non-command gestures (peace, OK, rock, 3–4 fingers), 2–3 relaxed/partial hands, 2–3 empty backgrounds | 10–12 |

> **⚠️ Watch Out for Mirrored Selfies (`left` vs. `right`):**  
> Use your **rear camera** (or turn off *Mirror Front Camera*) and visually verify your saved photos against `docs/examples/3_left.jpg` (points **right**) and `docs/examples/4_right.jpg` (points **left**).

---

## 2. Quick Shooting Rules

- **Vary conditions within each class:** Mix **normal / dim / bright** lighting, **plain / cluttered** backgrounds, slight angle/distance changes, and both hands (no burst-mode duplicates).
- **One hand only** in command classes `0–6`, with normal background around the hand (don't over-crop).
- **Skip `mute`** (finger on lips) in `no_or_other_gesture` — it collides with `forward`.
- **Format:** `.jpg` or `.png` only (iPhone users: export as JPEG, no `.heic`).

---

## 3. Folder Structure & Submission

Put each person's photos in their own folder named by NetID (or `friend_01`, etc.):

```text
<your_netid>/
├── stop/                  # e.g., normal_plain__01.jpg, dim_cluttered__02.jpg
├── forward/
├── backward/
├── left/
├── right/
├── speed_up/
├── slow_down/
└── no_or_other_gesture/
```

**Tagging lighting & background** (pick whichever is faster):
- **Filename prefix:** `{bright|normal|dim}_{plain|cluttered}__<name>.jpg` (double underscore `__`), **OR**
- **Subfolders:** e.g. `stop/dim/cluttered/IMG_001.jpg` (untagged images default to `normal` / `plain`).

**To submit:** Zip your `<your_netid>/` folder into `<your_netid>.zip` and share it in our group chat / shared drive (do **not** commit raw images to Git).
