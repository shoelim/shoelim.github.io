# Media sources for /arexblog/

Not needed to serve the post; these regenerate its media. Paths at the top of each script point to the build machine.

- `build_nb.py` (+ `sharp_cell.md`, `sharp_cell.py`): builds `AREX_Figure2_minimal.ipynb` from the 2-D benchmark notebook (two-moons target; SharpEuler from its official implementation, github.com/aditiii12/SharpEuler at commit b22a65c).
- `figures.py`: `figure2.png`, `affine_flow.png`, `arex_overview.png` from the notebook run (net.pt + a pickle of samples).
- `render.py` + `moons_model.py`: the 72 s summary video (1280x720, 30 fps). Needs pdflatex + pdftoppm, ffmpeg,
  and the site's Inter / Source Serif 4 fonts converted to TTF. `--preview 3.5,21` writes single frames.
- `crop_gallery.py`: the seed gallery (256-px tiles cropped from the paper's Figs. 3 and 10-12) and its manifest.
- `arex_index.template.html` + `assemble.py`: the page with the gallery manifest embedded.

To replace the seed gallery with full-resolution images (NFE 4-10, any prompts), run `gallery/make_gallery.py`
from a clone of github.com/glasgow233/AREX on one GPU and copy its output folder over `arexblog/gallery/`;
the page loads `gallery/manifest.json` at run time, so no HTML change is needed.
