# A Gentle Introduction to the Quasar Workbench

This guide is for people who are new to Python, new to astronomy data, or
both. No prior knowledge is assumed. If you already know what a FITS file is,
skip ahead to [Your first run](#3-your-first-run).

The basic idea in one sentence: **you give the workbench a spectrum of a
quasar, and it tells you what the quasar is, how far away it is, how massive
its black hole is, what it would look like, and — with one extra command —
shows you an actual photograph of it.**

---

## 1. What am I even looking at?

A few words you will meet constantly:

- **Spectrum** — light from an object split by wavelength, like a rainbow with
  a brightness measurement at every colour. Quasars paint bright peaks
  ("emission lines") onto their rainbows at very specific colours. Those peaks
  are fingerprints: hydrogen always glows at the same colour, everywhere in
  the universe.
- **Redshift (z)** — because the universe expands, light from distant objects
  arrives stretched to redder colours. The further away (and older) the
  object, the more stretched. A redshift of z = 1.5 means the light left when
  the universe was less than half its current age. This is why one number
  tells you the *distance* *and* the *lookback time*.
- **FITS file** — the standard file format of astronomy. Think of it as a
  folder that contains a table of numbers (wavelength, brightness, noise) plus
  a header of descriptive text ("who was observed, when, with what"). It is
  not an image format you can double-click; that is what this tool is for.
- **OBJ_ID / source_id** — Euclid's ID number for each observed object. It is
  a huge number like `2689353840663761572`. It is the "name" you use to pick
  an object out of the data.
- **S/N (signal-to-noise)** — how much signal you have compared to noise.
  S/N = 20 is crisp; S/N = 5 is a whisper in a loud room. This tool tells you
  the S/N so you know how much to trust the answer.

---

## 2. Setting up (one time, about five minutes)

1. **Install Python 3.10 or newer.** On Windows/Mac, download it from
   [python.org](https://www.python.org/downloads/) and tick "Add Python to
   PATH" during installation. On Linux it is usually already there.

2. **Get this code.** Click the green **Code** button at the top of this
   GitHub page, choose **Download ZIP**, unzip it somewhere — or if you are
   comfortable with the terminal:

   ```bash
   git clone https://github.com/aGnRechter22/nisp-quasar-observatory
   cd nisp-quasar-observatory
   ```

3. **Install the scientific libraries** (numpy, scipy, matplotlib, astropy —
   the workbench itself needs no extra downloads):

   ```bash
   python -m pip install -r requirements_nisp.txt
   ```

That's it. There is nothing to configure. Everything else is one command at a
time.

> **Using the terminal for the first time:** open Terminal (Mac/Linux) or
> PowerShell (Windows), navigate to the folder with `cd path/to/folder`, and
> run commands as shown below. Everything after the python script name is a
> "flag" — an instruction telling the tool what you want it to do.

---

## 3. Your first run

You do not need any data files to start. The workbench can download a real
Euclid spectrum straight from the European Space Agency's archive, using just
an object's ID number.

### Option A — let the tool fetch the data (easiest)

Make a text file called `my_ids.txt` with one ID number per line:

```
2689353840663761572
```

Then run:

```bash
python nisp_quasar_workbench.py --fetch-obj-ids my_ids.txt --release q1
```

The tool contacts the archive, downloads the spectrum into a folder it
creates, analyses it, and writes a set of plots and tables into an output
directory (`nisp_quasar_output/` by default). Open the PNGs by double-clicking
them.

### Option B — analyse a spectrum file you already have

```bash
python nisp_quasar_workbench.py spectrum.fits --obj-id 2689353840663761572
```

This produces the basic picture and quality diagnostics.

### Option C — see a photograph of the quasar (yes, really)

```bash
python nisp_quasar_workbench.py spectrum.fits --obj-id 2689353840663761572 --vis-cutout
```

The tool finds the Euclid VIS (visible-light) image covering that position in
the archive, downloads a small square of it centred on your quasar, and marks
it with a green circle. The committed example
[`examples/01_single_quasar/vis_cutout.png`](examples/01_single_quasar/vis_cutout.png)
shows what that looks like.

---

## 4. Reading the output

The tool always explains what it did, in the terminal, as it goes. The files
it writes are numbered so they read like a story:

| File | In plain words |
|---|---|
| `01_observed_spectrum.png` | The rainbow itself: brightness against wavelength. Spikes are emission lines; the tool draws where it *expected* each line to fall |
| `02_snr_quality.png` | How trustworthy the data is, bin by bin. Where this dips, the instrument was struggling, and the tool ignores those parts |
| `06_template_match.png` | The classification "report card": how well a known quasar template fits compared with star templates, at every possible redshift |
| `vis_cutout.png` | An actual photograph of your quasar taken by Euclid's visible-light camera |
| `quasar_artistic_render.png` | A physically ray-traced view of the quasar in three panels: the top panel traces real light rays through curved spacetime around the black hole (the black shadow, the photon ring, the bent-over far side of the disk and the Doppler-bright side all come from Einstein's equations, not from painting); the middle panel zooms out to the broad-line region, where clouds orbit outside the disk at the radius measured by reverberation mapping; the bottom panel shows the torus, narrow-line region and host galaxy in a stylized wide view |
| `quasar_artistic_render_labeled.png` | The same picture with small labels and leader lines naming each feature — shadow, photon ring, Doppler sides, BLR clouds, torus, and so on. Start here if the plain render looks like abstract art |
| `emission_line_measurements.csv` | The measured fingerprint lines: how bright, how wide, which element |
| `line_redshift_consistency.csv` | A cross-check: each line voted on the redshift *independently*. If they disagree wildly, be suspicious |
| `quasar_derived_properties.csv` | The headline physics: black-hole mass, accretion rate, dust, bolometric luminosity |
| `snr_limits_guide.png` | (from `--snr-survey`) A three-panel map of what Euclid can and cannot do with quasar spectra right now: the S/N of the whole population at each redshift, which chemical fingerprint line is usable where, and how close the faintest objects sit to the instrument's hard sensitivity wall |

**How to read the terminal output:** scroll up. The tool prints the
classification first, then S/N, then any caution notes, then the physics. The
caution notes are not errors — they are the tool telling you, in the words of
the actual Euclid science papers, how much to trust this particular answer.
A spectrum with S/N of 5 gets more caveats than one with S/N of 30, and that
is exactly as it should be.

**The three classifications, in plain words:**

- **QUASAR** — the quasar template clearly beats the star templates. Quote it.
- **STAR** — the star template clearly wins. It is probably a star in our
  galaxy pretending to be interesting.
- **AMBIGUOUS** — it is a whisper, not a shout. The tool refuses to guess.
  This is a feature: many real discoveries hide here, and the tool gives you
  the evidence (Δχ², per-line votes, S/N) to decide yourself.

---

## 5. The three things you will do most

**1. "What is this object?"** — classification + redshift:

```bash
python nisp_quasar_workbench.py spectrum.fits --obj-id <ID> --match-templates
```

**2. "How big and how far?"** — add a redshift to get the physics:

```bash
python nisp_quasar_workbench.py spectrum.fits --obj-id <ID> --z 1.495
```

(Use the redshift from step 1. With `--z` you also get the independent
line-by-line redshift check — look for "all detected lines agree" in the
output, which means the redshift has earned your trust.)

**3. "Show me."** — the photograph and the painting:

```bash
python nisp_quasar_workbench.py spectrum.fits --obj-id <ID> --z 1.495 --vis-cutout --art
```

The full all-in command used for the committed example:

```bash
python nisp_quasar_workbench.py spectrum.fits \
    --obj-id 2689353840663761572 --release q1 \
    --match-templates --z 1.495 --vis-cutout --cutout-size 10 --art
```

---

## 6. All the buttons

| Flag | What it does | When to use it |
|---|---|---|
| `--obj-id <ID>` | Which object in the file to analyse | The file is a Euclid multi-object product |
| `--hdu <n>` | Use table number `n` from the file | The tool tells you there are several spectra in the file |
| `--z <number>` | You already know the redshift | Unlocks all the physics: masses, luminosities, line fits |
| `--auto-z` | Rough redshift guesses from line patterns | First look at an unknown spectrum; it will not silently pick one for you |
| `--match-templates` | Classify quasar vs star, find the best redshift by matching templates | Almost always; this is the main engine |
| `--vis-cutout` | Download and render a real Euclid image of the target | You want to *see* it, or check morphology |
| `--cutout-size <arcsec>` | Size of the image square (default 12″) | Make it bigger to see the neighbourhood |
| `--cutout-ra <deg>` / `--cutout-dec <deg>` | Center the image on coordinates you choose instead of the spectrum source | Looking at a nearby known object, e.g. a lens galaxy |
| `--art` | Draw the artistic rendition | Requires `--z`; the reward at the end |
| `--fetch-obj-ids FILE` | Download spectra for the IDs in FILE from the ESA archive | You have IDs but no files |
| `--dr1-cone RA DEC R` | Find every source with a spectrum inside a circle (RA, Dec in degrees, radius in arcmin) | You want to explore a patch of sky |
| `--release q1/dr1` | Which Euclid data release to query | Default `dr1`; use `q1` for the Quick release fields |
| `--batch-verify FILE` | Classify a whole list of known quasars and report the recovery rate | Testing how the tool performs on your sample |
| `--lens-screen` | Hunt for foreground galaxies (intervening absorbers) between us and the quasar | Gravitational-lens hunting; needs `--z` or `--match-templates` |
| `--lens-pairs` | Search a whole tile for close pairs of identical spectra (two images of one quasar) | Batch lens candidate search |
| `--snr-survey [N]` | Survey the whole quasar catalogue: how bright are the spectra, at each redshift, and where are the instrument's hard limits? Downloads N extra spectra and re-measures them | Planning: deciding what is detectable before you commit observing or follow-up time |
| `--out DIRNAME` | Write results to a named folder | Keep different targets in different folders |
| `--template-dir DIR` | Use your own template spectra instead of the built-in ones | Advanced: testing custom templates |

---

## 7. When things go wrong

**"OBJ_ID 123 was not found in the META HDUs of this file."**
The file holds many spectra and the ID you gave is not among them. Run the
command without `--obj-id` and the error will list what *is* in the file —
or use `--hdu 3` to pick a table by number (the tool tells you the numbers).

**"This file contains 3 combined spectra. Use --obj-id..."**
Good news: the file has three objects in it. Pick one with `--obj-id`, or
analyse a specific table with `--hdu 1`.

**"no spectrum published" / "nothing to analyse".**
Not every object in the Euclid catalogues has a released spectrum. The tool
is being honest rather than making something up. Try another ID, or another
release (`--release q1` vs `--release dr1`).

**"WARNING: --vis-cutout needs coordinates"**
Give the tool a way to know where on the sky the object is: pass `--obj-id`
(so it can look the position up in the archive), or fetch the file with
`--fetch-obj-ids`.

**The connection to the archive fails.**
The ESA services are shared with the whole world and occasionally busy or
briefly down. Wait a few minutes and try again. Downloaded spectra are cached
in your output folder, so a re-run does not re-download what you already have.

**The classification is AMBIGUOUS and I wanted QUASAR.**
Look at the printed S/N and the caution notes. At Euclid's survey depth many
real quasars sit near S/N ≈ 5, and the tool will not inflate confidence to
make you happy. Check the line-consistency table: if the lines vote with the
template redshift, you have real evidence in hand.

---

## 8. Word list

| Word | Meaning |
|---|---|
| AGN | Active Galactic Nucleus — the general family; quasars are the brightest members |
| BAL | Broad Absorption Line — a wide dip carved out of an emission line by fast wind material |
| Continuum | The smooth rainbow underneath the spikes |
| Eddington ratio | How close the black hole is feeding to its theoretical maximum; ~1 means "flat out" |
| Emission line | A bright spike at a fixed colour, made by a specific element (Hα = hydrogen, Mg II = magnesium) |
| FITS / HDU | The astronomy file format / a numbered table inside it |
| Flux | Brightness per unit wavelength, here in units of 10⁻¹⁶ erg/s/cm²/Å |
| M_BH | Black-hole mass, in solar masses (M☉) |
| Redshift (z) | Stretching of light by cosmic expansion; bigger = further = older |
| S/N | Signal-to-noise; how clearly the signal rises above the noise |
| Template | A model spectrum (archetypal quasar or star) slid along wavelength until it matches yours |
| θ_E (Einstein radius) | How far a lensed image appears from the lensing galaxy — literally the size of the light-ring |

---

## 9. Where to go next

- [`examples/README.md`](examples/README.md) — three fully worked examples
  with the real output images committed, so you can compare your first run
  against a known-good one.
- The [main README](README.md) — full documentation of every feature, the
  science papers behind each confidence note, and the honest list of what the
  tool cannot (yet) do.
- The strong-lens walkthrough in [`examples/03_strong_lens/`](examples/03_strong_lens)
  — if it made you curious, `--lens-screen` and `--lens-pairs` on a real DR1
  tile are the same commands with different data.
