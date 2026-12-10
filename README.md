# OpticsBox

**Design photonic chips in your browser.** The main tool, PIC designer, is a transfer-matrix simulator for photonic integrated circuits (PICs): place couplers, rings, gratings and heaters on waveguides and see the spectrum, the light inside the chip and the matrix of every part, then export the circuit as Python. Next to it are smaller tools for exploring microwave photonics and free-space optics.

With **Learn** switched on, the home page shows a live silicon microring next to PIC designer: drag the wavelength across its resonance and watch the through-port dip and the light build up in the ring, computed with the same formula and settings as the PIC designer preset *Silicon ring near critical coupling*.

There is nothing to install, it needs no account, and it works offline. Your projects are saved in your browser.

**▶ Open OpticsBox:** https://unixpenguin.github.io/opticsbox/

**The main tool**

| Tool | Page | What it does |
|---|---|---|
| **PIC designer** | `OpticsBox.html` | Drag couplers, rings, gratings and more onto waveguides; spectrum, light in the circuit, every transfer matrix, NumPy/SymPy code. |

**Explore and learn:** simpler models for getting a feel for the ideas; each page says what it assumes.

| Tool | Page | What it does |
|---|---|---|
| **RF → chip designer** | `rfchip.html` | Ask for an RF band-pass, notch, true time delay, phase shift, frequency meter, multi-tap filter or oscillator; get the chip that does it, from published designs, and open the rings in PIC designer. |
| **Laser-to-chip RF link** | `rflink.html` | Couple a laser into a waveguide, modulate it and read RF gain, noise figure and spur-free dynamic range, or mix an RF signal with an LO. |
| **Beams & cavities** | `beams.html` | Gaussian beams through lenses and mirrors with ABCD matrices; stability, the cavity's own mode, FSR and transverse modes; mode matching. |
| **Alignment** | `align.html` | Bring a drifted laser back to a saved reference: calibrate the mirror knobs, get knob turns to correct, keep a drift log; fiber and cavity coupling. |
| **Thin films** | `thinfilm.html` | Anti-reflection coats, dielectric mirrors and bandpass filters: R, T and A against wavelength and angle (s, p), the field inside the stack, every characteristic matrix. |

---

## Home page and projects

- The home page (`index.html`) puts **PIC designer** first, on its own, and the other tools below it under **Explore and learn** (microwave photonics on a chip; free-space optics). Each tool has **Open**, **Examples** and **Start blank**. Switch on **Learn** in the top bar and the guided examples open with a short walkthrough (change this, watch that, here is why); with it off they open straight away and the tool's **Guide** button starts the walkthrough.
- **Recent projects:** every project you open is saved in your browser as you work, with a small preview. Search, filter by tool, rename, duplicate and delete them.
- **Back it up:** browser storage can be cleared, so use **Export** (one project, inside a tool) or **Export all** (on the home page) to save `.json` files, and **Import** to bring them back. If your browser blocks storage, the tools still work and say that nothing is saved.
- A share link from the circuit tool opens as a new project; older links (`…/opticsbox/#c=…`) still work.

## PIC designer (`OpticsBox.html`)

- **Drag-and-drop circuit editor** with up to 6 waveguides. Drag components sideways to reorder them, or up and down to move them between waveguides. Drag the ⟷ handles to change waveguide lengths. Click a component to edit it; ← → step through the components, Ctrl+D duplicates, Delete removes, Ctrl+Z undoes. Scroll over the circuit to zoom, and drag its background to move around.
- **20 components:** waveguide sections, phase shifter, non-reciprocal (magneto-optic) phase shifter, loss element, chip edge / grating coupler, partial mirror, waveguide crossing, Y-splitter, Y-combiner, MMI 50/50, directional coupler, wavelength-dependent coupler, Mach–Zehnder interferometer (MZI), Sagnac loop mirror (single and pair), microring resonator (MRR), add-drop MRR, coupled-resonator waveguide (CROW, 1–8 rings), OSSB filter (ring-assisted MZI) and Bragg grating. You can also save a whole circuit as a reusable **custom component**.
- **Pulsed laser:** send a short pulse through the circuit and see it at each output in time and spectrum.
- **Heater switches:** every heater (phase shifter, MZI, OSSB filter) can be switched off, one at a time or all at once. Off adds no phase and keeps the set value. Heater power is estimated at 20 mW per π, a typical silicon value.
- **Light view:** the circuit drawn as a glowing chip. Brightness shows how much light is in each waveguide: blue travels forward, pink travels back, amber is lost at a Y-junction. Rings and cavities light up with the power built up inside them. **Sweep** runs the wavelength back and forth across the spectrum, and moving over the spectrum shows the light at that wavelength. It is drawn from the same matrices as the results, and the circuit stays fully editable.
- **3D view:** the same glowing chip in perspective, with the waveguides as ridges on the surface and the light leaving as beams at the chip's edges. Drag to turn it, right-drag to move it, scroll to zoom, and click a component to edit it.
- **Bidirectional or forward-only models.** Bidirectional uses 2N×2N matrices with forward and backward fields, including multiple reflections. Forward only uses N×N matrices and discards reflected light.
- **Results:** the power and phase at every output and reflected port, light lost at Y-junctions, and an energy-conservation check. The spectrum over a wavelength sweep can be shown as power (dB or %), **phase**, or **group delay**. **Download CSV** exports it.
- **Measure a resonance:** pick a dip or peak on the spectrum to read its wavelength, width (FWHM), loaded Q, free spectral range, finesse, extinction and insertion loss; with a single ring also its coupling regime. Values it cannot work out reliably are left blank, with the reason. The definitions are listed on the page.
- **Rings tuned to a wavelength:** any ring (MRR, add-drop MRR, CROW, OSSB filter) can be set by its length, or by the wavelength one of its resonances should sit at. It then takes the length nearest the one you give that fits a whole number of wavelengths, ℓ = 2πm/β(λ), so the resonance lands exactly there, even with dispersion or a changed index.
- **Dispersion:** enter a group index to get realistic resonance spacings (see below).
- **Chip materials:** silicon (SOI), silicon nitride, indium phosphide, thin-film lithium niobate and silica fill in a typical effective index, group index and loss (1550 nm, TE). `opticsbox.PLATFORMS` has the same values.
- **Probe:** shows how much light travels forward and backward in every waveguide at any point along the circuit.
- **Matrices tab:** the formula and numerical value of every component's matrix and of the whole circuit. Hover over any cell to see what it means.
- **Reference tab:** the general matrix of every component, in both models, with a search box.
- **Parameters:** type a name instead of a number to link fields together and sweep them with a slider.
- **Python export:** self-contained NumPy (numerical) or SymPy (symbolic, fully multiplied-out formulas) code.
- **Inputs:** light into one waveguide, all waveguides, a custom amplitude and phase for each (in the Bidirectional model also at the right-hand ends, so light can enter both ends at once), or one waveguide from the right.
- **Examples:** built-in presets, including a Mach–Zehnder, ring filters, a Fabry–Pérot, a Michelson interferometer, a phase-shifted Bragg grating and a 1×4 splitter tree; and, after published papers, a **double MZI** that switches perfectly with imperfect couplers (Miller, Optica 2015), a **programmable 3×3 MZI mesh** set one heater at a time from output powers (Pérez-López et al.), a **Fano resonator** (grating cavity coupled to a ring, as in Zhu et al.'s frequency meter) and **two cascaded MZIs** with delays ΔL and 2ΔL (Wang et al.).
- **Auto-set:** a heated part (MZI, phase shifter, ring heater) can set its own phase to maximise or minimise the power at one output, using only that power, as a chip with a photodiode would; Undo puts it back.
- **Non-reciprocal phase shifter (magneto-optic):** one phase going forward (φ→), another going backward (φ←): `diag(e^(−jφ→), e^(+jφ←))` in the [E+, E−] basis, so with φ→ = φ← it is the ordinary phase shifter. It has an **insertion loss** (dB, the same each way; 0 = ideal, the default for older circuits). The block is an ideal phase shifter plus that loss; real ones use a magneto-optic garnet (Ce:YIG) bonded or deposited on the waveguide, work on **TM light only**, need a magnet with opposite fields in the two arms of an MZI, and measured silicon MZI isolators lose about **8–13 dB** in total (Mizumoto, Baets & Bowers, MRS Bull. 43, 419, 2018). In Python: `nrphase(phi_fwd, phi_bwd, loss_db=0)`.
- **Light from the right and the full S-matrix:** in the Bidirectional model, "light goes into → waveguide k, from the right" sends light backwards into the output end. The Matrices tab shows the full scattering matrix |S_ij|² (ports 1…W = left ends, W+1…2W = right ends), and says whether it is symmetric (reciprocal) and unitary. The Forward only model keeps no backward light, so it can't show non-reciprocity. In Python: `Circuit.outputs(w, inputs, inputs_right)`, `Circuit.smatrix(w)`.
- **Guided examples:** Mach–Zehnder (free spectral range, extinction), Fabry–Pérot (finesse, loss), ring filter (phase, critical coupling), **Fano resonance** (a ring in one arm of an MZI; the arm phase φ takes the line from a symmetric peak through a Fano shape to a symmetric dip) and an **optical circulator** (push-pull MZI with ±π/4 non-reciprocal phases and a reciprocal π/2, routing 1→4→2→3→1 at 100%), and an **optical isolator** (Y-junction MZI with antiparallel magneto-optic phases ±π/4 and a π/2 + 2π·16 path-difference bias: 0 dB forward, backward light radiated at the input junction, over 20 dB isolation from 1547 to 1553 nm with the default n_eff = 2.4 and no group index, with ideal phase shifters (the last step adds a realistic loss); phase scheme after Auracher & Witte 1975, reviewed in Mizumoto, Baets & Bowers, MRS Bull. 43, 419, 2018). The guides use the group index n_g for resonance spacings, and include a step that sets it.
- **Magneto-optic parts** are drawn in their own colours (garnet strip and bar magnet, flipped when the phases flip), in the schematic, Light and 3D views. Hover over an S-matrix cell to see what it means and whether S_ij = S_ji.
- **Sharing:** the Share button creates a link that opens your exact circuit.
- **Light and dark themes,** and it works on a phone.
- **Offline use:** download `OpticsBox.html` and open it in any browser (see below).

## Explore and learn

These pages use simpler models than PIC designer. They are for building intuition and trying out ideas from papers; several of their defaults are assumptions, and each page labels them.

### RF → chip designer (`rfchip.html`)

Microwave photonics the other way round: say what the RF should go through and the page designs the chip.

- **Functions:** band-pass filter (phase modulator and one over-coupled ring: phase-to-intensity conversion), notch filter (two rings cancelling the sidebands of an intensity modulator, or single sideband and one ring), true time delay (single sideband and all-pass rings) and phase shifter (single sideband and rings on the carrier). Each architecture follows a published design, cited on the page.
- **True time delay with carrier tuning:** delay rings set the slope of the RF phase; extra rings near the carrier set its value, so the RF phase is −2πfτ and not just a delay with an offset (Burla et al. 2011). The page warns when it cannot do both.
- **Frequency measurement:** a carrier-suppressed single sideband goes through a filter with two complementary outputs; their power ratio (the amplitude comparison function) gives the RF frequency from two slow power meters. An unbalanced MZI (tan²(πf/FSR)) or a ring-assisted MZI with Fano-like edges, designed for the straightest ACF in dB over the range asked (Zhu et al., JLT 2019).
- **Multi-tap filter:** an incoherent transversal filter, taps on delay spirals fed by a broadband source, H(f) = Σaₖe^(−j2πfkT) with a chosen window; or Wang et al.'s two cascaded MZIs with taps cos²θ, sin²θ, sin²θ, cos²θ.
- **Oscillator (OEO):** an on-chip delay spiral closes an RF loop (Tang et al.'s integrated OEO): loop modes 1/τ apart, which one the RF filter picks, the gain margin and the Yao–Maleki phase noise.
- **Rings:** the same maths as PIC designer (effective index, group index, loss of the chosen platform); the page solves for each ring's coupling and resonance, and shows the RF response, phase or delay and the optical spectrum.
- **Link:** small-signal modulator sidebands, square-law detection, gain and noise figure (thermal, shot and laser RIN).
- **Open the rings in PIC designer** makes a new chip project with the rings, so the optical part can be checked and changed there.
- The page has a **Checks** tab: closed-form ring results, the sideband model against a time-domain simulation, and each design meeting what was asked.

### Laser-to-chip RF link (`rflink.html`)

An intensity-modulation, direct-detection RF photonic link with a continuous-wave laser, shown in 3D.

- **Integration:** edge or lensed-fibre coupling, grating coupler, hybrid laser die, heterogeneous III-V bonding, epitaxial growth on silicon, monolithic InP, photonic wire bond and micro-transfer printing, compared side by side.
- **Materials:** silicon, silicon nitride, indium phosphide, thin-film lithium niobate or your own values; typical figures with their sources listed on the page.
- **Link:** optical power budget, Mach–Zehnder with travelling-wave electrodes (bias, V<sub>π</sub>L and length), photodiode; RF gain, noise figure, third-order intercept, spur-free dynamic range, 1 dB compression, alignment tolerances.
- **Frequency response:** the travelling-wave electrode (walk-off between the microwave and the light, and skin-effect loss growing as √f) and a one-pole photodiode roll the gain off; the page plots gain against RF frequency and gives each 3 dB bandwidth.
- **Mixer:** two cascaded modulators (RF, then LO) give down- and up-converted IF outputs; the page shows the conversion efficiency against LO power (Tang et al., its Eq. 18), the spurious products, noise figure and the two-tone spur-free range.
- The models are simple and several defaults are assumptions, labelled on the page. Not included: optical amplifiers, balanced detection, laser phase noise.

### Beams & cavities (`beams.html`)

- **Optical bench:** free space, thin lens, curved mirror at an angle of incidence, flat interface, slab, thick lens. The input beam is set by its waist (size and position) or by w and R at the start.
- **Gaussian beam** with the complex beam parameter q: beam radius w(z) in the tangential and sagittal planes (they differ with tilted curved mirrors: astigmatism), every waist with its Rayleigh range, curvature and Gouy phase along the axis. Hover to read w, R, ψ and q at any z.
- **Matrices:** every element's ABCD matrix (formula and numbers) and the system matrix; augmented 3×3 matrices carry an element's offset and tilt, and the beam axis is drawn when it walks off.
- **Cavities:** two-mirror, folded and ring resonators. Stability from the round trip (|A+D|/2 < 1), the g₁g₂ diagram with your design on it, the cavity's own mode and spot sizes on every mirror, FSR, transverse-mode spacing from the round-trip Gouy phase, and a warning when higher-order modes land near the fundamental.
- **Stability scan:** sweep a mirror spacing, radius, focal length or fold angle (or all fold angles together) and see the stable bands of both planes with their edges, the spot size or waist, and the sensitivity to mirror tilt; click or drag on the plot to set the value. Two-mirror sweeps also draw their path on the g₁g₂ diagram.
- **Mirror tilt sensitivity:** where the cavity's own axis moves at every mirror when one mirror is tilted by 1 mrad (shift, slope, shift in spot radii), in and out of the table plane. Tilted lenses and plates, shifted mirrors and apertures are not modelled.
- **Linewidth, finesse and coupling:** enter the two mirror reflectivities and any extra loss to get finesse, linewidth, photon lifetime, Q, power build-up, transmission and reflection on resonance, the coupling regime and the threshold gain, with a guided example.
- **Mode matching** into a cavity or a fiber: an exact single lens, the best stock lens, and two-lens solutions, each with its coupling efficiency (Gaussian overlap).
- **Guided examples:** focusing a beam, a telescope, collimating a diverging beam, stable vs unstable resonators, the confocal cavity, stability zones and mirror tilt, mode matching; plus a folded cavity.
- **Bench view:** the layout drawn as a line drawing on a table, from the top or at an angle. Drag to move, scroll or pinch to zoom toward the pointer, double-click or **Fit** to reset (the same on the Alignment page). It is not to scale where long gaps are shortened.
- **Plug and play on the bench:** drag a lens, mirror, interface, slab, thick lens or Brewster plate from the palette onto the beam (or tap it, then tap the beam); the free space it lands in is split. Drag an optic along the axis to move it, off the picture (or press Delete) to remove it, and edit its values below the picture. In a cavity M1 and M2 stay at the ends; dragging them changes the end arm or the length, and dropping an optic on a two-mirror cavity turns it into a folded one. Undo and redo with the buttons or Ctrl+Z / Ctrl+Y. Keyboard: with a part picked, arrows and Enter place it; on the bench [ and ] select, Shift+arrows move.
- **Conventions:** real ray slopes θ = dx/dz (Saleh & Teich; Siegman's reduced slopes nθ give the same beam results). Field e^(−jkz), 1/q = 1/R − jλ/(πnw²) with the vacuum λ, q₂ = (Aq₁ + B)/(Cq₁ + D), Gouy phase ψ = −arg(A + B/q₁). Mirrors are unfolded with R·cosθ (tangential) and R/cosθ (sagittal); R > 0 is concave.

**Python: `opticsbox_beams.py`.** The maths of the Beams & cavities and Alignment pages as a small NumPy library, with the same conventions (real-slope ABCD matrices, field e^(−jkz), 1/q = 1/R − jλ/(πnw²), unfolded mirrors with R·cosθ / R/cosθ): element matrices (lenses, interfaces, slabs, thick lenses, tilted mirrors, Brewster plates), augmented 3×3 misalignment, cavity stability scans and mirror-tilt sensitivity, q-parameter propagation and Gouy phase, cavity modes (round-trip matrix, g-parameter formulas, FSR, transverse-mode spacing), mode matching (overlap, one-lens Kogelnik–Li solution), fiber coupling with offset, tilt and defocus, Hermite–Gaussian power fractions of a misaligned beam, and the alignment correction (response matrix, SVD pseudo-inverse, condition number, knob turns). `python opticsbox_beams.py` runs 86 checks: textbook values, plus a comparison with the pages' own code in Node.js on random inputs (agreement better than 1e-12). Every equation is in [docs/OpticsBox-beams.pdf](docs/OpticsBox-beams.pdf).

### Alignment (`align.html`)

A "return to reference" tool for a lab where one laser feeds several experiments and drifts between sessions.

- **Table layout:** a top view of the breadboard (25 mm holes) with any number of mirrors, lenses, irises, cameras and passive boxes, in beam order. Drag mirrors, lenses, irises, cameras and boxes from the strip above the table onto the beam (or click one, then a place; arrows and Enter work too): each goes into the stretch of beam you drop it on, or at the end. With **Edit layout** on, drag optics to move them, or back onto the strip to remove them, and rename or place them exactly; every action is one undo step. Distances and angles of incidence follow from the positions. Periscopes and out-of-plane folds are not modelled. One example is a pulsed-laser table with ten mirrors.
- **Sections:** a long beam path is aligned section by section, each with two steering mirrors and two targets. A project can hold several tables, layout edits can be undone and redone, and the page warns when an edit has made a measured calibration out of date.
- **References:** for each section, the beam centroid at two planes (irises, targets or cameras), typed in or measured.
- **Calibrate** by turning each of the four mirror knobs a known amount: the page builds the 4×4 response matrix from the measured spot movements, with no geometry needed. It can also predict the matrix from the layout (augmented ABCD beam walk through the folds and lenses) and compare. The prediction assumes each mount pivots at the beam spot.
- **Mount knob directions:** for each mirror, pick the corner its pivot is in (seen from behind, at the knobs), or use **Check this mount**: turn a knob a quarter turn, say which way the spot moved, and the page sets that knob's direction. It declines when the movement would be too small or unreliable to tell. A measured calibration does not need any of this.
- **Correct:** measure the offsets and the page solves (least squares, SVD) for knob turns a person can make, e.g. "M1, horizontal knob: 3/64 turn clockwise", with a warning when the problem is badly conditioned (planes or mirrors too close together). Iterate until the residual is small.
- **Drift log** with time, room temperature and notes, a drift chart, temperature correlation and warm-up detection; CSV export.
- **Webcam centroid** (needs https or localhost): region of interest, background subtraction, threshold, saturation warning.
- **Fiber coupling** tolerances (offset, tilt, defocus; Gaussian overlap, 1 dB windows) and **cavity misalignment** (power in each Hermite–Gaussian mode, with a picture of each mode on a camera).
- The correction step sits behind a small actuator interface, so motorized or piezo mounts (e.g. Web Serial) can be added later; that part is not built.

### Thin films (`thinfilm.html`)

Design optical coatings with the characteristic-matrix method (Macleod, *Thin-Film Optical Filters*, ch. 2).

- **Stack:** incident medium, any number of layers (material and thickness in nm or in quarter-waves at λ₀), and a semi-infinite substrate (its back surface is ignored). **Add (HL)ⁿ** builds quarter-wave mirrors in one click.
- **Materials,** all from refractiveindex.info and cited on the page: fused silica (Malitson 1965), N-BK7 (SCHOTT), MgF₂ (Dodge 1984), HfO₂ film (Al-Kuhaili 2004), Ta₂O₅ and TiO₂ films (two-term Cauchy fits through Gao 2012 and Sarkar 2019 data), and custom n, k.
- **Views:** the layers to scale with |E|² inside them; R, T and A against wavelength (% or dB) and against angle (s and p, Brewster's angle marked on a bare surface); every layer's characteristic matrix and the system; a Python script; the checks.
- **Conventions:** N = n − ik, fields e^(i(ωt − kz)) (the same sign as the chip tool's e^(−jβL)), admittances η_s = N cosθ and η_p = N / cosθ, r = (η₀B − C)/(η₀B + C) (so r_p = r_s at normal incidence).
- **Examples:** bare glass (Fresnel, Brewster), single-layer MgF₂ AR, V-coat, (HL)⁸H mirror, Fabry–Pérot bandpass filter, a mirror at 45°.

**Python: `opticsbox_thinfilm.py`.** The same maths and materials. `python opticsbox_thinfilm.py` runs 15 checks (Fresnel, Brewster, total internal reflection, quarter-wave AR and mirror formulas, R + T = 1, reciprocity of T, an opaque absorber, catalogue indices) and compares 300 random stacks with the page's own code in Node.js (agreement ~1e-14).

*Coming soon: a Lattice explorer (laser-driven lattice dynamics in 3D).*

## Using it offline

Download the `.html` pages (`index.html`, `OpticsBox.html`, `rfchip.html`, `rflink.html`, `beams.html`, `align.html`, `thinfilm.html`; click one above, then **Download raw file**) into one folder and double-click `index.html`, or open a tool page on its own. Each page runs entirely in your browser; no data leaves your computer. (Opened from disk, Chrome and Edge share projects between the pages; some browsers keep them separate per file.)

## How it works

**Every equation and matrix the program uses is collected in [docs/OpticsBox-equations.pdf](docs/OpticsBox-equations.pdf)** (LaTeX source alongside). The short version:

The fields at any cross-section are ordered `[E1+, E1-, E2+, E2-, …]`, where `+` means forward-travelling and `-` backward-travelling, and the number is the waveguide. Each component has a transfer matrix `M` with `right = M · left`, acting only on the waveguides it occupies; all other waveguides pass unchanged. The circuit matrix is `T = Bₙ ··· B₂ · B₁`, in the order light meets the components. The outputs are found by solving for the reflected fields, with the backward light at the output end set to what is sent in there (zero unless light enters from the right).

### Effective index and group index

The phase light picks up along a waveguide is set by the propagation constant β. Every component with a length uses it: waveguide sections, rings, SLM loops, Y-splitter branches and Bragg gratings.

- **Effective index only** (group index left empty): `β = 2π·n_eff/λ`. Simple, but for real waveguides it puts resonances too far apart, because it ignores dispersion.
- **With a group index n_g:** `β = 2π·n_eff/λ₀ + (2π·n_g/λ₀²)·(λ₀ − λ)`. The effective index sets the phase at the reference wavelength λ₀, and the group index sets the spacing between resonances:
  - ring of length L: `λ²/(n_g·L)`
  - Fabry–Pérot of length L: `λ²/(2·n_g·L)`

  For silicon wire waveguides n_g is about 4.2, and n_eff about 2.4. Use a λ₀ near the middle of your sweep; the formula is most accurate within a few tens of nm of it.

Propagation loss (the loss setting, in dB/cm) applies to the same components.

### Phase and group delay

The Phase chart follows the phase φ of the light at each port continuously across the sweep, starting from its value at the centre wavelength. The Delay chart is the group delay `τ = −dφ/dω = λ²/(2πc) · dφ/dλ`, in picoseconds: how long light of each wavelength takes to reach the port. A plain waveguide of length L gives `n_g·L/c` (exactly at λ₀); a resonator adds a peak at each resonance. Where the light at a port passes through zero its phase flips by π; the Delay chart leaves a gap there.

### Size limits

A sweep has at most 5001 points. A very large circuit (many waveguides and components) automatically uses fewer points so the page stays quick; a note above the spectrum says when, and the exported Python uses the same number.

### Python library

`opticsbox.py` is the same physics as a Python library: every component, a `Circuit` class for any number of waveguides (including Y-splitters with their radiation channels), both models, and wavelength sweeps. Pass `n_g=` and `lam0_nm=` to a component to use a group index, and `loss_db_per_cm=` for the waveguide loss. Run the file directly to self-test it (78 checks):

```python
from opticsbox import *
c = Circuit(waveguides=2)
c.add(coupler(0.7071), at=1)
c.add(lambda w: lanes(wg(1000, w), wg(1100, w)), at=1)
c.add(coupler(0.7071), at=1)
print(c.outputs(1550, inputs=[1, 0])["out_power"])
```

## Status

OpticsBox was built with AI assistance and is under active review. Please treat its results as a helpful first estimate, and verify them before relying on them in published work or lab decisions.

**What has been checked**
- Lossless components conserve energy to machine precision. (Every component's transfer matrix has |det M| = 1, lossy or not: that is a property of the transfer-matrix form for reciprocal parts, not a test of loss.)
- Every component matrix except the non-reciprocal phase shifter is reciprocal (its scattering matrix is symmetric). Lossless ones have a unitary scattering matrix; lossy ones never amplify.
- The web app, `opticsbox.py`, and the NumPy and SymPy code the app exports give the same results, in both models and for 1–6 waveguides, on hundreds of randomly generated circuits (the SymPy ones lossless and without dispersion, as that export is).
- The resonant components have been re-derived independently: the Sagnac loop mirror, the ring (with loss and backscatter), the add-drop ring and the CROW (1 to 5 rings) are each rebuilt from couplers, lengths of waveguide and point reflectors, the equations for their internal waves are solved numerically, and the result matches the formulas used.
- The Bragg grating matches a thin-film stack of 600 quarter-wave periods, a different physical model of the same device.
- Whole circuits: the transfer-matrix result matches a separate solver that joins the components' scattering matrices and solves for every internal wave at once.
- Textbook results are reproduced:
  - Bragg grating: peak reflection tanh²(κL), and the right bandwidth.
  - All-pass and add-drop rings: the standard formulas, and resonance spacing λ²/(n_g·L).
  - Fabry–Pérot from two mirrors: the Airy transmission formula, and resonance spacing λ²/(2·n_g·L).
  - Ring backscattering: each resonance splits by the expected amount.
  - The isolator follows cos²(d/2) forward and sin²(d/2) backward (d = β·ΔL − π/2) and is reciprocal with the magnet off; light into both ends at once is the superposition of the S-matrix columns.
  - Group delay: n_g·L/c for a waveguide, and the standard peak value for a ring on resonance.
- Moving a circuit to different waveguides leaves its results unchanged.

- Non-reciprocal parts: the circulator's S-matrix is unitary but not symmetric, it becomes symmetric again when φ→ = φ←, and it routes 1→4→2→3→1 at 100%. Light sent in from the right matches a separate scattering-network solver.
- Beams & cavities and Alignment each have a **Checks** tab: their maths compared with textbook or literature results (lens focusing, imaging, slab focus shift, confocal and hemispherical cavities, stability edges, transverse-mode spacing, mode-matching efficiency, Gaussian overlaps against numerical integrals, least-squares recovery of known knob turns, the centroid of synthetic spots). `node tools/test_pages.js` runs the same checks.
- The RF pages share one microwave-photonics core (modulator sidebands, detection, noise, electrode and photodiode response), checked against Cox's link formulas and the closed-form electrode bandwidth.
- Thin films has a **Checks** tab too (Fresnel s and p, Brewster, total internal reflection, quarter-wave AR and (HL)ⁿH formulas, half-wave absentee, R + T = 1, equal T from both sides, opaque absorber, catalogue indices), and `opticsbox_thinfilm.py` matches the page on 300 random stacks.

These checks compare the maths with analytic results and between independent implementations. They are not comparisons with measured devices.

**Conventions and modelling choices.** These are self-consistent, but may differ from the conventions in a particular textbook or lab:
- Field basis `[E1+, E1-, E2+, E2-, …]`, with `right = M · left`; the phase convention is e^(−jβL) for forward propagation.
- Directional coupler: `[[τ, −jκ], [−jκ, τ]]` for forward fields, with τ = √(1 − κ²).
- Sagnac loop mirror: transfer matrix `(1/(1 − 2κ²)) · [[e^(−jφ), −2jκτ], [2jκτ, e^(jφ)]]`, which is singular at κ² = ½ (a perfect mirror). When the loop is set by its length, φ = βL and the loop has the waveguide loss too.
- Forward only: each single-waveguide component is reduced to its transmission 1/M₂₂, and reflected light is discarded.
- Y-splitter: a 3-port junction with its own radiation channel. Light on a waveguide that ends at the junction, and out-of-phase light when combining, leaves through that channel and is reported as "Lost at B…". By default the waveguides below shift down one place to make room for the new branch (or up to close the gap when combining). Light already on the bottom waveguide has nowhere to move to and is lost; the app tells you when this happens.
- Partial mirror: lossless and the same at every wavelength. Set it in one of two ways; both reflect the same power, but the reflected light has a different phase, which matters when reflections interfere:
  - **Power reflectance R:** the share of power reflected. The reflected field is j√R from either side.
  - **Field reflection r:** a real amplitude, as at a refractive-index step: r from the left, −r from the right. The power reflected is r².
- Chip edge: a lossless mirror followed by the loss (light from the left meets the mirror first), so the input side sees the full reflection and the other side sees it reduced by the loss twice.
- Ring backscattering (off by default): sidewall roughness is modelled as one small reflector inside the ring. It couples light travelling clockwise and counter-clockwise, so each resonance splits in two and some light is reflected back along the waveguide.
- Bragg grating: uniform, from coupled-mode theory, with its peak at the Bragg wavelength you set. Its teeth are counted from its left end, so two gratings in a row are in step only when the first is a whole number of periods long (one period is π/β(λ_B), which is λ_B/(2·n_eff) without a group index). The "Phase-shifted Bragg grating" preset uses such a length, which puts its resonance exactly at the Bragg wavelength.
- Components have no length of their own: couplers, MMIs, crossings, mirrors, Y-junctions, and the sideways shift of waveguides at a "make room" Y-splitter add no path length or bend loss unless set. The Y-splitter has optional branch and shift lengths; elsewhere, add a Waveguides section to model real path lengths. This matters only where paths of different length meet again.
- Loss: waveguide sections, rings, add-drop rings, CROWs, MZI and OSSB arms, SLM loops set by a length, Y-splitter path lengths and Bragg gratings use the loss setting (dB/cm). Other components are lossless unless you give them a loss.
- Drawing: rings and couplers are drawn with a narrow gap, as on a real chip. The waveguides never touch there; light crosses the gap, and κ says how much. A Sagnac loop is drawn joined to its waveguide, because the loop is that same waveguide closed on itself by a coupler.
- Light view: the brightness in a waveguide follows the power between components; inside a component it is blended from the power going in to the power coming out. The light shown inside a ring or loop is its circulating power, worked out from the fields arriving at it. The 3D view shows the same light; its chip is an illustration, not to scale.
- SymPy export: β stays a symbol, and ring, add-drop, CROW, MZI, OSSB, SLM-loop and grating formulas are lossless. Lengths are in µm as in the app, so to get numbers give β (and a grating strength) per µm. Simplifying a large bidirectional circuit (for example one with a ring and a grating) can take several minutes.
- The wavelength-dependent coupler uses a simple linear model for how its coupling changes with wavelength.

**Found a mistake or a convention that should change?** Please [open an issue](https://github.com/UnixPenguin/opticsbox/issues) with the circuit (use the Share button to get a link) and the result you expected.

## Citing

If OpticsBox helps your work, a mention or a link back is appreciated.

## License

MIT. Free to use, modify and share. See [LICENSE](LICENSE).

The fonts in `fonts/` (Source Sans 3, STIX Two Text, IBM Plex Mono) are under the SIL Open Font License; their licences are in that folder.
