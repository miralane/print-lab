# Print Lab

Turns a drawing into an imitation sun print (cyanotype) at 4K: 3840 px on the long edge, 300 dpi.
The look is inspired by hand-coloured cyanotype books; it copies the technique, not anyone's artwork.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Then open http://127.0.0.1:8765. Put your artwork (PNG or JPG) in `input/` and pick it in the app.
Exports are saved to `out/exports/` with a `.json` of the settings beside each PNG.

## What the app controls

- **How it prints:** dark marks turn white, or darks take the colour.
- **Colour:** 12 ground colours, with an optional drift into a second colour.
- **Layers:** two extra see-through print passes, each on the darks, mid-tones, lights, coloured areas or whole page.
- **Texture:** mottle, paper grain, brush direction, specks, bleed, contrast.
- **Light and water:** uneven exposure, tide lines and drips.
- **Paper:** colour, surface, optional brushed border.
- **Hand colour:** watercolour or gouache, a wash over the white areas, glow.

## Files

- `app.py`, `index.html`: the local app.
- `printfx.py`: the print engine. The preview is drawn small but uses the same random pattern as the 4K export.
- `tonal_round.py`, `cyano_round.py`, `experiments.py`: batch scripts that render contact sheets (early experiments, including a linocut mode).
- `make_test_drawing.py`: draws `input/test_drawing.png`.
