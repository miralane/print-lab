# Print Lab

Turns a drawing into an imitation sun print (cyanotype) at 4K: 3840 px on the long edge, 300 dpi.
The look is inspired by hand-coloured cyanotype books; it copies the technique, not anyone's artwork.

## Use it

**In the browser:** https://miralane.github.io/print-lab/

Nothing to install. The print engine runs inside the page (Python through Pyodide), so your artwork never leaves
your device. The first visit downloads the engine, which takes up to a minute. Export asks where to save in Chrome
and Edge; other browsers put the file in Downloads.

**On your own computer (faster):**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Then open http://127.0.0.1:8765. Put your artwork (PNG or JPG) in `input/` and pick it in the app.

## What the app controls

- **How it prints:** dark marks turn white, or darks take the colour.
- **Colour:** 12 ground colours, with an optional drift into a second colour.
- **Layers:** two extra see-through print passes, each on the darks, mid-tones, lights, coloured areas or whole page.
- **Texture:** mottle, paper grain, brush direction, specks, bleed, contrast.
- **Light and water:** uneven exposure, tide lines and drips.
- **Paper:** colour, surface, optional brushed border.
- **Hand colour:** watercolour or gouache, a wash over the white areas, glow.

## Files

- `index.html`: the page, used by both versions.
- `worker.js`: the in-browser engine.
- `app.py`: the local server.
- `lab.py`: turns the page's controls into engine settings (shared by both).
- `printfx.py`: the print engine. The preview is drawn small but uses the same random pattern as the 4K export.
- `tonal_round.py`, `cyano_round.py`, `experiments.py`: batch scripts that render contact sheets (early experiments, including a linocut mode).
- `input/sample_botanical.png`: the sample shown on the shared page, from Mira Lane's *Botanical Experiments* (miralane.com). Artwork © Mira Lane; it is not covered by any licence on the code.
- `make_test_drawing.py`: draws `input/test_drawing.png`, a plain line drawing for testing.
