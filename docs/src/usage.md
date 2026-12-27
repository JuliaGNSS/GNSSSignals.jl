# Usage

## Generating Sampled Code Signals (Recommended)

For most applications, use [`gen_code`](@ref) or [`gen_code!`](@ref) to generate sampled codes. These functions are highly optimized for real-time GNSS signal processing and are significantly faster than calling [`get_code`](@ref) in a loop.

Each signal bakes its fully-modulated ±1 replica into an embedded `Int8` lookup table at construction; `gen_code!` resamples that table with a drift-free fixed-point DDA and a single SIMD sliding-window permute (AVX-512 / AVX2 / NEON, with a scalar fallback). The output buffer is `Int8`, and the sampling frequency must satisfy `sampling_freq ≥ code_freq · subchip_factor`.

```julia
using GNSSSignals
using Unitful: Hz, kHz, MHz

gpsl1ca = GPSL1CA()
prn = 1
sampling_freq = 4MHz
num_samples = 4000  # 1 ms at 4 MHz

# Allocating version
sampled_code = gen_code(num_samples, gpsl1ca, prn, sampling_freq)

# In-place version (more efficient for repeated calls). The buffer is Int8.
buffer = zeros(Int8, num_samples)
gen_code!(buffer, gpsl1ca, prn, sampling_freq)
```

### With Doppler Shift

To generate code with a Doppler-shifted code frequency:

```julia
using GNSSSignals
using Unitful: Hz, MHz

gpsl1ca = GPSL1CA()
prn = 1
sampling_freq = 4MHz
carrier_doppler = 1000Hz

# Calculate code Doppler from carrier Doppler
code_doppler = carrier_doppler * get_chip_rate_to_center_frequency_ratio(gpsl1ca)
code_freq = get_chip_rate(gpsl1ca) + code_doppler

# Generate Doppler-shifted code
sampled_code = gen_code(4000, gpsl1ca, prn, sampling_freq, code_freq)
```

### With Phase Offset

You can specify a starting code phase:

```julia
start_phase = 100.5  # Start at chip 100.5
prn = 1
sampling_freq = 4MHz
sampled_code = gen_code(4000, gpsl1ca, prn, sampling_freq, get_chip_rate(gpsl1ca), start_phase)
```

### Samples on Sub-Chip Boundaries

Even a tiny phase error can change the sign of a sample exactly at a transition.
For `GPSL1C_P(TMBOC)` the lookup table has 12 sub-chips per chip. At 36 samples per
chip, the step of 1/3 sub-chip rounds down on the `2^-30` grid. Starting at phase
zero, the fourth sample falls just short of the first boundary. A sign change there
appears one sample late. At 24 samples per chip, the step of 1/2 is exact.

For a bit-exact reference over one primary period at zero phase and an integer
number `q` of samples per chip, sample the 12 sub-chips once and index them with
integer arithmetic. A sample on a boundary then takes the new sub-chip's sign.

```julia
using GNSSSignals

pilot = GPSL1C_P(TMBOC)
q = 36
n = get_code_length(pilot)
subchips = gen_code(12 * n, pilot, 1, 12 * get_chip_rate(pilot))
reference = [subchips[1 + fld(12 * k, q)] for k in 0:(q * n - 1)]
```

### Long Constant-Rate Fills (Rate Quantization)

The resampler's fixed-point DDA quantizes the chips-per-sample rate to a `2^-30` sub-chip
grid, so within a single constant-rate fill the code phase drifts from the exact requested
rate by at most `N · 2^-31` sub-chips over `N` samples.

**Closed-loop tracking** uses short integrations (the bound is ≈ 1e-4 sub-chips
for a 200k-sample epoch). The phase is re-anchored to the exact float `start_phase` on
every `gen_code!` call and every `GNSSSignals.code_engine` rebuild (e.g. each Doppler update).

For **open-loop, second-scale constant-rate fills** (simulation, snapshot processing) the
drift reaches ~0.01–0.02 chips per second at 50 MHz, because the continuing engine never
re-anchors to the requested float rate. Split such fills into segments of at most ~1e7
samples (bound ≈ 0.005 sub-chips per segment) and re-anchor each segment with an
exactly-computed `start_phase`:

```julia
using GNSSSignals
using Unitful: Hz, MHz, upreferred

gpsl1ca = GPSL1CA()
prn = 1
sampling_freq = 50MHz
code_freq = get_chip_rate(gpsl1ca)
chips_per_sample = upreferred(code_freq / sampling_freq)  # plain Float64

segment_length = 10^7
buffer = zeros(Int8, segment_length)
for k in 0:9  # 10 segments = 2 s at 50 MHz
    # Re-anchor each segment at the exact float phase instead of letting the
    # quantized DDA rate run across segment boundaries.
    start_phase = mod(k * segment_length * chips_per_sample, get_code_length(gpsl1ca))
    gen_code!(buffer, gpsl1ca, prn, sampling_freq, code_freq, start_phase)
    # process buffer...
end
```

## Working with Different GNSS Signals

### GPS L1 C/A

GPS L1 C/A uses BPSK modulation with a 1023-chip C/A code:

```julia
gpsl1ca = GPSL1CA()
get_code_length(gpsl1ca)           # 1023
get_band(gpsl1ca)                  # L1()
get_center_frequency(gpsl1ca)      # 1575420000 Hz
get_chip_rate(gpsl1ca)             # 1023000 Hz
get_secondary_code_length(gpsl1ca) # 1 (no secondary code)
get_modulation(gpsl1ca)            # BPSK()
get_signal_name(gpsl1ca)           # "GPS L1 C/A"
```

### GPS L5-I

GPS L5-I (the data-carrying component of GPS L5) uses BPSK modulation with a 10230-chip code and a 10-bit Neuman-Hofman secondary code:

```julia
gpsl5i = GPSL5I()
get_code_length(gpsl5i)           # 10230
get_band(gpsl5i)                  # L5()
get_center_frequency(gpsl5i)      # 1176450000 Hz
get_chip_rate(gpsl5i)             # 10230000 Hz
get_secondary_code_length(gpsl5i) # 10
get_secondary_code(gpsl5i)        # (1, 1, 1, 1, -1, -1, 1, -1, 1, -1)
```

### GPS L1C-D

GPS L1C-D is the data-carrying component of GPS L1C (IS-GPS-800J). It uses BOC(1,1) modulation with a 10230-chip Weil-based primary code and broadcasts the CNAV-2 message, tracked at 100 bit/s (the symbol rate of its rate-½ LDPC code; the message carries 50 bit/s). It is broadcast by Block III/IIIF satellites and supports PRNs 1-63:

```julia
gpsl1c_d = GPSL1C_D()
get_code_length(gpsl1c_d)           # 10230
get_band(gpsl1c_d)                  # L1()
get_center_frequency(gpsl1c_d)      # 1575420000 Hz
get_chip_rate(gpsl1c_d)             # 1023000 Hz
get_bit_rate(gpsl1c_d)              # 100 Hz
get_secondary_code_length(gpsl1c_d) # 1 (no secondary code)
get_modulation(gpsl1c_d)            # BOCsin(1, 1)
```

### GPS L1C-P

GPS L1C-P is the pilot (dataless) component of GPS L1C. It carries 75% of the L1C power per IS-GPS-800J and uses TMBOC(6,1,4/33) modulation: every 33 primary chips, four positions (`{0, 4, 6, 29}`) use BOC(6,1) and the rest use BOC(1,1). It shares the same 10230-chip Weil construction as L1C-D (different per-PRN parameters) and adds an 18-second 1800-bit per-PRN overlay (exposed as a [`PerPRNSecondaryCode`](@ref GNSSSignals.PerPRNSecondaryCode)):

```julia
gpsl1c_p = GPSL1C_P()
get_code_length(gpsl1c_p)           # 10230
get_band(gpsl1c_p)                  # L1()
get_center_frequency(gpsl1c_p)      # 1575420000 Hz
get_chip_rate(gpsl1c_p)             # 1023000 Hz
get_bit_rate(gpsl1c_p)              # 0 Hz (dataless)
get_secondary_code_length(gpsl1c_p) # 1800
get_modulation(gpsl1c_p)            # BOCsin(1, 1)
get_modulation(GPSL1C_P(TMBOC))     # TMBOC(BOCsin(1,1), BOCsin(6,1), …)
```

`GPSL1C_P()` replicates a continuous BOC(1,1); `GPSL1C_P(TMBOC)` replicates the full TMBOC, with identical primary and overlay codes and the same signal id. For an ideal wideband received signal, the default has a correlation loss of approximately 1.12 dB relative to the matched TMBOC replica; the loss depends on receiver filtering. The default LUT uses two samples per primary chip instead of twelve.

The overlay code is per-PRN, so [`get_secondary_code`](@ref) returns a [`PerPRNSecondaryCode`](@ref GNSSSignals.PerPRNSecondaryCode) wrapping the 1800 × 63 overlay matrix rather than a plain tuple.

### GPS L2 CM

GPS L2 CM is the moderate-length, data-carrying component of the GPS L2 civil signal (L2C), on the L2 band (1227.6 MHz). It is a BPSK 10230-chip code at 511.5 kcps (a 20 ms period) carrying the CNAV message, tracked at 50 bit/s (the symbol rate of its rate-½ convolutional code; the message carries 25 bit/s), with no secondary code (IS-GPS-200N §3.2.1.4). In the broadcast signal it is time-multiplexed chip-by-chip with the [`GPSL2CL`](@ref GNSSSignals.GPSL2CL) pilot; like GNSS-SDR and PocketSDR this implementation models the CM component on its own at its native chip rate. PRNs 1-63 are supported:

```julia
gpsl2cm = GPSL2CM()
get_code_length(gpsl2cm)            # 10230
get_band(gpsl2cm)                   # L2()
get_center_frequency(gpsl2cm)       # 1227600000 Hz
get_chip_rate(gpsl2cm)              # 511500 Hz
get_bit_rate(gpsl2cm)               # 50 Hz (CNAV, as tracked)
get_secondary_code_length(gpsl2cm)  # 1 (no secondary code)
get_modulation(gpsl2cm)             # BPSK()
```

### GPS L2 CL

GPS L2 CL is the long, dataless pilot component of the GPS L2 civil signal. It shares the L2 CM code generator (different per-PRN initial state) but is short-cycled at a much longer 767250-chip period — a 1.5 s code at 511.5 kcps — and carries no data (IS-GPS-200N §3.2.1.5):

```julia
gpsl2cl = GPSL2CL()
get_code_length(gpsl2cl)            # 767250
get_band(gpsl2cl)                   # L2()
get_center_frequency(gpsl2cl)       # 1227600000 Hz
get_chip_rate(gpsl2cl)              # 511500 Hz
get_bit_rate(gpsl2cl)               # 0 Hz (dataless)
get_secondary_code_length(gpsl2cl)  # 1 (no secondary code)
get_modulation(gpsl2cl)             # BPSK()
```

The full L2 CL code matrix is 767250 × 63; stored as `Int8` it occupies ~48 MB, so build `GPSL2CL()` once and reuse the instance.

### Galileo E1B and E1C

Galileo E1 OS broadcasts the E1B data and E1C pilot components as CBOC(6,1,1/11). Both are transmitted on the same RF carrier as GPS L1 C/A — [`get_band`](@ref) returns [`L1`](@ref GNSSSignals.L1) for all three. E1C uses its own 4092-chip memory codes (Galileo OS SIS ICD Annex C), different from E1B's, and carries a 25-chip secondary code (CS25) overlaid one chip per 4 ms primary period, giving a 100 ms tiered code; E1B has no secondary code. E1C's CBOC uses the BOC(6,1) component in anti-phase — CBOC(−) — where E1B uses CBOC(+) (Galileo OS SIS ICD §2.3.3).

The replica's modulation is chosen at construction. [`GalileoE1B`](@ref)`()` and [`GalileoE1C`](@ref)`()` replicate the BOC(1,1) component only; `GalileoE1B(CBOC)` and `GalileoE1C(CBOC)` replicate the full CBOC. PocketSDR's [Python E1 generators](https://github.com/tomojitakasu/PocketSDR/blob/eda83016229dbc1374f8db4be81dc52f0f07bc13/python/sdr_code.py#L1436-L1453) use the BOC(1,1) approximation, while its [C E1 generators](https://github.com/tomojitakasu/PocketSDR/blob/eda83016229dbc1374f8db4be81dc52f0f07bc13/src/sdr_code.c#L1389-L1437) use full CBOC. Both replicas of a component share its codes, rates, relative power and [`get_signal_id`](@ref); only [`get_modulation`](@ref) differs:

```julia
e1b = GalileoE1B()
e1c = GalileoE1C()
get_code_length(e1b)           # 4092
get_code_length(e1c)           # 4092
get_band(e1b)                  # L1()
get_chip_rate(e1b)             # 1023000 Hz
get_bit_rate(e1b)              # 250 Hz (as tracked)
get_bit_rate(e1c)              # 0 Hz (pilot)
get_secondary_code_length(e1b) # 1 (no secondary code)
get_secondary_code_length(e1c) # 25 (CS25)
get_modulation(e1b)            # BOCsin(1, 1)
get_modulation(e1c)            # BOCsin(1, 1)

full_e1b = GalileoE1B(CBOC)
full_e1c = GalileoE1C(CBOC)
get_signal_id(full_e1b)        # :GalileoE1B, as for e1b
get_modulation(full_e1b)       # CBOC(BOCsin(1,1), BOCsin(6,1), 10/11)
get_modulation(full_e1c)       # CBOC(BOCsin(1,1), BOCsin(6,1), 10/11, -1)
```

The reason to choose the BOC(1,1) replica is the **much lower minimum sampling rate** (`fs ≥ 2 · 1.023` MHz instead of `12 · 1.023` MHz), and a code table of two samples per primary chip instead of twelve. BOC(6,1) carries 1/11 of the power, so against an ideal wideband signal the BOC(1,1) replica loses about 0.41 dB of correlation (`10 log10(10/11)`); the loss depends on receiver filtering.

The CS25 secondary code is shared across all PRNs, so [`get_secondary_code`](@ref) returns a [`SharedSecondaryCode`](@ref GNSSSignals.SharedSecondaryCode) of length 25. [`get_code`](@ref) returns `Int` for the BOC(1,1) replicas and `Float32` for the CBOC ones, whose subcarrier amplitudes are irrational. [`gen_code!`](@ref) outputs `Int8` for all of them; for CBOC it bakes an integer approximation of the two subcarrier amplitudes (default `(19, 6) → ±25, ±13`), which is sign-identical to the specification with ~0 dB correlation loss.

### Galileo E5a-I

Galileo E5a-I (the data-carrying component of Galileo E5a) uses a 10230-chip primary code at 10.23 Mcps with a 20-bit CS20 secondary code (shared by all SVIDs, giving a 20 ms tiered code). It is transmitted on the same RF carrier as GPS L5 — [`get_band`](@ref) returns [`L5`](@ref GNSSSignals.L5) for both. The wideband E5 signal is AltBOC(15,10), but like GNSS-SDR and PocketSDR this implementation models the E5a sideband on its own as BPSK(10):

```julia
e5a_i = GalileoE5aI()
get_code_length(e5a_i)           # 10230
get_band(e5a_i)                  # L5()
get_center_frequency(e5a_i)      # 1176450000 Hz
get_chip_rate(e5a_i)             # 10230000 Hz
get_bit_rate(e5a_i)              # 50 Hz (F/NAV, as tracked)
get_secondary_code_length(e5a_i) # 20
get_modulation(e5a_i)            # BPSK()
```

### Galileo E5a-Q

Galileo E5a-Q is the pilot (dataless) component of Galileo E5a. It shares the E5a-I primary-code generator (different per-SVID register seeds) and overlays a 100-bit per-SVID CS100 secondary code (a 100 ms tiered code, exposed as a [`PerPRNSecondaryCode`](@ref GNSSSignals.PerPRNSecondaryCode)). PRNs 1-50 are supported:

```julia
e5a_q = GalileoE5aQ()
get_code_length(e5a_q)           # 10230
get_band(e5a_q)                  # L5()
get_center_frequency(e5a_q)      # 1176450000 Hz
get_chip_rate(e5a_q)             # 10230000 Hz
get_bit_rate(e5a_q)              # 0 Hz (dataless)
get_secondary_code_length(e5a_q) # 100
get_modulation(e5a_q)            # BPSK()
```

### Galileo E5a-QP

Galileo E5a-QP (E5a Quasi-Pilot) is new in OS SIS ICD Issue 2.2: a dataless BPSK(5) component on the E5a carrier whose primary code is only **330 chips** long (2/31 ms at 5.115 Mcps), meant to make first acquisition cheap. There is no secondary code — the short code just repeats, 31 times per 2 ms. Its 40 codes are built by XOR-ing three generative short codes of 15, 11 and 10 chips (ICD §3.4.2, Table 21), so PRNs 1-40 are supported:

```julia
e5a_qp = GalileoE5aQP()
get_code_length(e5a_qp)          # 330
get_chip_rate(e5a_qp)            # 5115000 Hz
get_band(e5a_qp)                 # L5()
get_bit_rate(e5a_qp)             # 0 Hz (no user data)
get_secondary_code_length(e5a_qp)# 1 (no secondary code)
get_relative_power(e5a_qp)       # 0.282 — 5.5 dB below the E5a composite
```

Two caveats from the ICD: E5a-QP is transmitted by a [subset of the constellation](https://www.gsc-europa.eu/galileo/services/galileo-open-service/quasipilot) only, and it will eventually be discontinued in favour of further quasi-pilot signals.

### Galileo E5b-I

Galileo E5b-I is the data component of the E5b sideband, at 1207.14 MHz. It uses a 10230-chip primary code at 10.23 Mcps with the 4-bit CS4 secondary code (shared by all SVIDs, a 4 ms tiered code) and carries I/NAV, tracked at 250 bit/s — the same message E1-B carries. E5b is one half of the wideband E5 AltBOC(15,10) signal; the ICD notes that E5a and E5b "can be processed independently by the user receiver as though they were two separate QPSK signals", which is what this implementation models (BPSK(10) per sideband).

Note that 1207.14 MHz is also the BeiDou B2b carrier — exactly the same frequency — so [`get_band`](@ref GNSSSignals.get_band) returns [`E5b`](@ref GNSSSignals.E5b) for both constellations' signals there. Band identity is by RF frequency, not by ICD label, the same reason Galileo E1 reports `L1()`:

```julia
e5b_i = GalileoE5bI()
get_code_length(e5b_i)           # 10230
get_band(e5b_i)                  # E5b()
get_center_frequency(e5b_i)      # 1207140000 Hz
get_bit_rate(e5b_i)              # 250 Hz (I/NAV, as tracked)
get_secondary_code_length(e5b_i) # 4 (CS4)
get_modulation(e5b_i)            # BPSK()
```

### Galileo E5b-Q

Galileo E5b-Q is the dataless pilot of the E5b sideband. It shares the E5b-I base register 1 (different register-2 polynomial and per-SVID seeds) and overlays the CS100 codes 51-100 — CS100₍ₙ₊₅₀₎ to SVID `n`, the half of the table E5a-Q does not use — for a 100 ms tiered code. PRNs 1-50 are supported:

```julia
e5b_q = GalileoE5bQ()
get_code_length(e5b_q)           # 10230
get_band(e5b_q)                  # E5b()
get_bit_rate(e5b_q)              # 0 Hz (dataless)
get_secondary_code_length(e5b_q) # 100
get_carrier_phase_offset(e5b_q)  # 0.25 cycles (leads the E5b-I reference, as E5a-Q does)
```

### Galileo E6-B

Galileo E6-B is the data component of Galileo E6, on its own carrier at 1278.75 MHz ([`E6`](@ref GNSSSignals.E6)). It is BPSK(5): a 5115-chip primary code at 5.115 Mcps, repeating every 1 ms with no secondary code. The component carries the C/NAV message, tracked at 1000 bit/s — the channel the Galileo High Accuracy Service (HAS) corrections ride on. Unlike the E1 and E5a codes, the E6 primary codes are optimised *memory* codes (no LFSR definition), taken from the Galileo E6-B/C Codes Technical Note; codes 1-50 are defined:

```julia
e6b = GalileoE6B()
get_code_length(e6b)             # 5115
get_band(e6b)                    # E6()
get_center_frequency(e6b)        # 1278750000 Hz
get_chip_rate(e6b)               # 5115000 Hz
get_bit_rate(e6b)                # 1000 Hz (C/NAV, as tracked)
get_secondary_code_length(e6b)   # 1 (no secondary code)
get_modulation(e6b)              # BPSK()
```

### Galileo E6-C

Galileo E6-C is the dataless pilot of Galileo E6. It uses its own set of 5115-chip memory codes and overlays the same 100-chip per-SVID CS100 secondary codes as E5a-Q, giving a 100 ms tiered code. Both E6 components sit on one carrier component with a 50/50 power split, and the ICD subtracts the pilot there, so E6-C reports a carrier phase offset of half a cycle against the E6-B reference:

```julia
e6c = GalileoE6C()
get_code_length(e6c)             # 5115
get_band(e6c)                    # E6()
get_bit_rate(e6c)                # 0 Hz (dataless)
get_secondary_code_length(e6c)   # 100
get_carrier_phase_offset(e6c)    # 0.5 cycles (OS SIS ICD Eq. 10 subtracts the pilot)
get_modulation(e6c)              # BPSK()
```

Note that the E6-C ranging codes are currently transmitted unencrypted, but the Technical Note states that encryption is planned for future use — E6-C availability is not guaranteed the way an Open Service component's is.

## Bands

A [`Band`](@ref GNSSSignals.Band) represents a shared RF carrier frequency. Two signals with the same band can be driven by a single carrier NCO in a receiver — that is the architectural reason this abstraction exists.

```julia
get_band(GPSL1CA())            # L1()
get_band(GalileoE1B())         # L1()
get_band(GalileoE1C())         # L1()
get_band(GPSL2CM())            # L2()
get_band(GPSL5I())             # L5()
get_band(GalileoE6B())         # E6()
get_band(GalileoE5bI())        # E5b()

get_center_frequency(L1())     # 1575420000 Hz
get_center_frequency(L2())     # 1227600000 Hz
get_center_frequency(L5())     # 1176450000 Hz
get_center_frequency(E5b())    # 1207140000 Hz
get_center_frequency(E6())     # 1278750000 Hz
```

Two constellations can meet on one band: Galileo E5b and BeiDou B2b are the same 1207.14 MHz carrier, so both report `E5b()`. Where a band has two ICD labels, the package picks one — the GPS label for `L1`/`L2`/`L5`, the Galileo label for `E5b`/`E6`, the BeiDou label for the carriers only BeiDou uses: `B3` after its carrier, and `B1I` after its open signal, because in BDS-3 "B1" also spans B1C at 1575.42 MHz (`L1` here).

Band identity here is by RF frequency, not by ICD label: Galileo E1 returns `L1()` because it shares 1575.42 MHz with GPS L1.

## Basic Code Access

For accessing individual code values at specific phases (e.g., for analysis or custom resampling), use [`get_code`](@ref):

```julia
using GNSSSignals

gpsl1ca = GPSL1CA()
prn = 1

# Get a single code value at phase 0.0 for PRN = prn
code_value = get_code(gpsl1ca, 0.0, prn)  # Returns 1 or -1

# Get a full code period using broadcasting
code_phases = 0:1022
full_code = get_code.(gpsl1ca, code_phases, prn)
```

The phase is specified in chips and automatically wraps around the code length.

!!! note
    Prefer [`gen_code`](@ref) or [`gen_code!`](@ref) for generating sampled codes at a specific sampling frequency, as they are significantly faster.

## Accessing Raw Codes

To get the full code matrix directly:

```julia
gpsl1ca = GPSL1CA()
codes = get_codes(gpsl1ca)  # Matrix of size (code_length, num_prns)
size(codes)                 # (1023, 37)
```

Each column represents a different PRN.

## Signal Spectrum

To compute the power spectral density at a given frequency:

```julia
using GNSSSignals
using Unitful: kHz

gpsl1ca = GPSL1CA()
psd = get_code_spectrum(gpsl1ca, 0kHz)  # PSD at DC
```

For custom spectrum calculations:

```julia
using GNSSSignals
using Unitful: MHz, kHz

# BPSK spectrum
psd_bpsk = GNSSSignals.get_code_spectrum_BPSK(1.023MHz, 500kHz)

# BOC spectrum
psd_boc = GNSSSignals.get_code_spectrum_BOCsin(1.023MHz, 1.023MHz, 500kHz)
```

## Tracked Bits and Navigation Data

[`get_bit_rate`](@ref) counts bits as tracked, after removal of the spreading and
secondary codes and before error-correction decoding. Each tracked bit is one transmitted
channel symbol, so the rate includes the redundancy of the message's error-correcting
code, whichever it is: GPS L5-I is tracked at 100 bit/s, while its convolutionally coded
CNAV message carries 50 information bit/s; GPS L1 C/A's 50 bit/s include LNAV's Hamming
parity, and BeiDou D1's and D2's rates their BCH(15,11) parity. Dataless pilots return
`0 Hz`.

[`get_code_periods_per_bit`](@ref) uses the same tracked-bit convention: GPS L5-I
has 10 primary code periods per tracked bit, and GPS L1 C/A has 20. Pass the PRN
when it is known so that BeiDou D1 and D2 use the satellite's own rate.

## Performance Tips

1. **Use `gen_code!`** instead of `gen_code` when generating codes repeatedly to avoid allocations.

2. **Pre-allocate buffers** for signal generation:
   ```julia
   num_iterations = 1000
   buffer = zeros(Int8, num_samples)
   for i in 1:num_iterations
       gen_code!(buffer, gpsl1ca, prn, sampling_freq)
       # process buffer...
   end
   ```

   For repeated integrations that continue seamlessly across blocks (tracking), build a
   [`GNSSSignals.code_engine`](@ref)`(signal, prn, sampling_freq, code_freq)` once, seed
   `st = GNSSSignals.code_state(eng)`, and call
   `st = gen_code!(buffer, eng, st)` per block — the DDA setup is paid once, the per-call fill
   is allocation-free, and threading the returned state continues the stream seamlessly.

## PRN support and secondary-code periods

[`get_supported_prns`](@ref) reports the implemented code definitions independently of storage size and the active satellite roster. Both signal instances and types are accepted; type queries do not construct code tables.

```julia
get_supported_prns(BeiDouB2bI)              # 6:58 (storage has 63 columns)
get_secondary_code_length(BeiDouB1I)       # 20 (stored NH20 sequence)
get_secondary_code_length(BeiDouB1I, 1)    # 1 (GEO, no overlay)
get_secondary_code_length(BeiDouB1I, 6)    # 20 (D1)
```

The PRN-aware secondary-code length gives the effective overlay period. BeiDou B1I and B3I GEO PRNs 1–5 and 59–63 have no overlay; other supported PRNs use NH20. The query without a PRN describes the stored secondary code.
