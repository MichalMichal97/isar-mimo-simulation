# ISAR & MIMO Radar Imaging — Python Simulation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![WAT](https://img.shields.io/badge/Research-Military%20University%20of%20Technology-red)](https://www.wat.edu.pl)

Full-pipeline radar imaging simulation in Python: from FMCW waveform generation to focused ISAR images. Supports monostatic and MIMO (2×2 TDM) configurations. Targets described as 3D STL models — scatterers extracted via ray casting.

Part of PhD research: *"Advanced ISAR Imaging Techniques in MIMO Radar Systems"*  
Military University of Technology (WAT), Warsaw.

---

## Results

| Monostatic FMCW ISAR | MIMO 2×2 TDM ISAR |
|---|---|
| ![Mono ISAR](results/su_30_mk_i_v10_fmcw_mono.png) | ![MIMO ISAR](results/su_30_mk_i_v10_mimo_2x2_tdm.png) |

*Target: Su-30 MKI (3D STL model). MIMO virtual aperture doubles cross-range resolution.*

**Geometry sweep — resolution vs array configuration:**

![Ranking overview](results/ranking_overview.png)

---

## Pipeline

```
STL model
    │
    ▼
Scatterer extraction (ray casting)
    │
    ▼
FMCW echo generation (per TX/RX pair)
    │
    ▼
Range Compression (matched filter)
    │
    ▼
Motion Compensation (MOCOMP)       ← translational + phase correction
    │
    ▼
[MIMO only] Virtual Array Formation  x_virt = x_TX + x_RX
    │
    ▼
Cross-range FFT / PGA Autofocus
    │
    ▼
Focused ISAR Image (Range × Cross-range)
```

---

## Features

- **Monostatic FMCW ISAR** — full pipeline from raw echo to focused image
- **MIMO 2×2 TDM** — virtual aperture (4 virtual elements), 2× cross-range resolution
- **STL target model** — arbitrary 3D geometry via scatterer extraction
- **MOCOMP** — translational motion compensation, phase correction
- **PGA Autofocus** — iterative phase gradient autofocus
- **Back-projection** — time-domain imaging alternative to FFT
- **Geometry sweep** — automated comparison across antenna configurations
- **Hardware comparison** — ZCU111 vs ZCU208 RFSoC benchmark support

---

## File Overview

| File | Description |
|------|-------------|
| `fmcw_mono_isar_from_stl.py` | Monostatic FMCW ISAR — main script |
| `fmcw_mimo_tdm_from_stl.py` | MIMO 2×2 TDM ISAR — main script |
| `fmcw_mimo_tdm_common.py` | Shared MIMO utilities |
| `radar_common.py` | Core DSP: range compression, MOCOMP, FFT |
| `stl_scatterers.py` | STL model → scatterer extraction |
| `autofocus.py` | PGA autofocus algorithm |
| `backprojection.py` | Time-domain back-projection imaging |
| `mimo_metrics.py` | Image quality metrics: CCR, IRW, PSLR |
| `sweep_mimo_planar_geometry.py` | Geometry sweep across configurations |
| `analyze_sweep_summary.py` | Sweep results analysis & ranking |
| `hardware_comparison.py` | RFSoC platform benchmark utilities |
| `reference_targets.py` | Reference point targets for validation |
| `validate_reference_targets.py` | Validation against known targets |

---

## Quick Start

```bash
git clone https://github.com/MichalMichal97/isar-mimo-simulation
cd isar-mimo-simulation
pip install numpy scipy matplotlib numpy-stl
```

**Run monostatic ISAR:**
```bash
python fmcw_mono_isar_from_stl.py
```

**Run MIMO 2×2 TDM:**
```bash
python fmcw_mimo_tdm_from_stl.py
```

**Geometry sweep (compares multiple array configs):**
```bash
python sweep_mimo_planar_geometry.py
python analyze_sweep_summary.py
```

---

## Parameters (defaults)

| Parameter | Value |
|-----------|-------|
| Carrier frequency | 10 GHz |
| Bandwidth | 500 MHz |
| Range resolution | ~0.3 m |
| CPI duration | 0.5 s |
| TX antennas (MIMO) | 2 |
| RX antennas (MIMO) | 2 |
| Virtual elements | 4 |

---

## Related Hardware

This simulation supports real measurement data acquired with:
- **Ettus USRP E320** (RFNoC processing) — radar echo simulator (DRFM/RES)
- **Ettus B200mini** — TX/RX acquisition
- **Xilinx ZCU111** (ZU28DR RFSoC) — target FPGA implementation platform

---

## Publication

> M. Górny et al., *"DRFM and RES Signal Generation for Radar Testing Using Software-Defined Radio"*,  
> MDPI Sensors, 2026 (submitted).

---

## Author

**Michał Górny**  
PhD Candidate — Radar Systems & Signal Processing  
Military University of Technology (WAT), Warsaw  
📧 michal.gorny@wat.edu.pl  
🔗 [github.com/MichalMichal97](https://github.com/MichalMichal97)

---

## License

MIT License — see [LICENSE](LICENSE) for details.
