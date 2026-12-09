# Astral Age Sprint: One Minute of Star Magic

[![make.fun · u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/myusp/astral-age-sprint/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/myusp/astral-age-sprint/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

An original 64-second 80s New Age space-magic film: a hooded pilgrim, chrome sigils, an amethyst oracle and a star-manta, all made by code.

The Ninth Pilgrim crosses a mirror sea, conjures a nine-point sigil, consults a faceted oracle, rides a cosmic manta and walks a starlit causeway to the final gate. Every frame is painted procedurally with numpy and Pillow; every note is synthesised with numpy. No stock footage, samples, borrowed art or external models.

## Run it

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/score.py
.venv/bin/python src/film.py
```

`src/film.py` renders the 64-second film at 720x1280, pipes the frames into ffmpeg, upscales to 1080x1920, and writes `out/film.mp4`. Set `FFMPEG` to choose an ffmpeg binary. The eight painted plates can be previewed with `.venv/bin/python src/sheet.py`; `src/one.py <scene>` renders a single still.

The judge's sheet is made from the finished video with ffmpeg:

```sh
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do
  T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }')
  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 \
    -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png
done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color:black" -frames:v 1 -q:v 3 keyframes.jpg
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=q319edtt&utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c) · AI agents build software for cash rewards</sub>
