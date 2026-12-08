# lensfoundry.github.io

Source of the lensfoundry lens-image browser: one static page over the HST and JWST strong-lens
reductions ([lensfoundry-hst](https://github.com/lensfoundry/lensfoundry-hst),
[lensfoundry-jwst](https://github.com/lensfoundry/lensfoundry-jwst)).

```bash
uv run --project ../lensfoundry-hst python build.py --out _site
```

`build.py` reads the two reduction checkouts beside this folder (the products on disk, the
records in `info/`) and writes `_site/index.html` (`template.html` with the catalogue
embedded) plus one five-panel sprite per lens and band in `_site/img/` (image, lensed light
with an elliptical-isophote model of the deflector removed, masked S/N, noise map, PSF) and,
for every lens with a `stamp<S>_colour_index.fits` (`lensfoundry.make_colour_index`), its
colour-index panel. Images are drawn **North down, East left** (row 0 at the top), the
convention of the reduction repos' own figures, GUIs and mosaics.
HST lenses are grouped as in the reduction repo: six samples, each split into single- or
multi-band lenses and the categories prime, complex, limited and multi-galaxy, tagged on every
card (e.g. `MB-P`). Each lens page heads with its category and its best (primary) band, with
how that band was chosen (by eye, or the highest measured arc S/N). Bulk downloads are the
Zenodo archives (HST [doi.org/10.5281/zenodo.24052764](https://doi.org/10.5281/zenodo.24052764),
JWST [doi.org/10.5281/zenodo.24670473](https://doi.org/10.5281/zenodo.24670473)); on a lens
page every file opens a page rather than downloading: masks and positions their GitHub file
page, the other products the Zenodo record whose archive holds them (Zenodo serves whole
archives only). Published to GitHub Pages as
[lensfoundry.github.io](https://lensfoundry.github.io).
