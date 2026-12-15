# Final talk (CSI4900), December 2026

The slides for the final presentation, the script, and everything needed to rebuild the figures.

- **Live deck (claude.ai, private):** https://claude.ai/artifact/2yDNjv82puNHXS96YLspXu (27 slides; Present mode plays the videos)
- **Script to read:** `../PRESENTATION_SCRIPT_2026-12-15.md` (about 1,600 words, 12 to 13 minutes, plus likely questions).
  `../PRESENTATION_SCRIPT_2026-12-14.md` is the script of the older deck and is kept only for reference.

## Folders

| Folder | What is in it |
|---|---|
| `deck/` | The deck's own files: `deck.json` (slide order and sections), `deck.css` (shared style), `slides/*.html` (one file per slide, speaker notes in the `<aside>`). Images inside the slides point to the deck's uploaded copies (`/_blob/...`); the same files are in `figures/` and `media/`. |
| `figures/` | Every chart and diagram, drawn in LaTeX (TikZ): `*.tex` source, `*.pdf` preview, `*.svg` used on the slides, `*.dat` data read by the `.tex` files. `colors.tex` holds the shared colours and fonts. |
| `media/` | Photos and the two lab videos, sped up to 20 s (`hover3.mp4`, `follow.mp4`) with their still frames. |
| `tools/` | The small Python scripts that turned the logs into the `.dat` files (paths inside point to the laptop they ran on). |

## Slide order

1 cover, 2 goal, 3 method, 4 reinforcement learning, 5 state / action / reward, 6 how TD-MPC2 acts,
7 how it learns, 8 how changes were judged, 9 random starts, 10 learning-rate decay, 11 turn speeds instead of
twisting forces, 12 random physics, 13 every other setting, 14 faster training, 15 final simulation model,
16 learning curves, 17 planner size vs laptop time, 18 comparison with the lab's PPO, 19 bridge to the real drone,
20 lab setup, 21 first flights and the 80 ms delay, 22 retrained with the delay, 23 jump and follow,
24 which version flew best, 25 flown model vs best simulation model, 26 the sim-to-real gap, 27 limitations.

## Where the numbers come from

- Simulation results: `reports/BATCH2_EXPLAINED.md`, `reports/BATCH3_EXPLAINED.md`, `reports/LAPTOP_PACK.md`,
  `reports/wave9/results/b9_report.md`, and the learning curves in `outputs/batch3/` (from the backup).
- PPO comparison: `results/tdmpc2_batch1/` (the lab's PPO, 11 runs, and the lab's own saved PPO model).
- Real flights: `outputs/flights/` (7 and 8 December 2026) and `reports/FLIGHT_DAY_2026-12-0{7,8}.md`.
  - The delay chart: turn commands compared with the gyroscope in every logged flight (`tools/delay.py`):
    the real drone reacts after 80 ms, the simulator after 20 ms.
  - The hover traces: flights `20261208_204227` (first model) and `20261208_204507` (retrained), `tools/flights.py`.

## Rebuilding a figure

With TeX Live (or TinyTeX with the `pgf`, `plex`, `mathtools`, `listings`, `colortbl` and `dvisvgm` packages):

```bash
cd figures
pdflatex gap_fig.tex                                     # PDF preview
latex gap_fig.tex && dvisvgm --no-fonts --exact-bbox gap_fig.dvi   # SVG for the slides
```
