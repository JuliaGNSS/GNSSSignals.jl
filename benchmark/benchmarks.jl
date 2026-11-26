using BenchmarkTools
using GNSSSignals
using Unitful: Hz, ustrip, @u_str

# Strip a Unitful frequency to a plain Float64 Hz value (for computing N).
ustrip_hz(x) = Float64(ustrip(u"Hz", x))
# Sampling frequency as an MHz string for a benchmark label ("5 MHz", "2.5 MHz").
_mhz(sampling_freq) = (m = ustrip_hz(sampling_freq) / 1e6; (m == round(m) ? string(Int(m)) : string(m)) * " MHz")

const SUITE = BenchmarkGroup()

# `gen_code!` at the signal's nominal chip rate, phase and index, its defaults, so the same
# calls run on the compared revision, whatever its chip-rate accessor is named.

# `gen_code!` fills `Int8`.
_buf(n) = zeros(Int8, n)

# The base of a 5.0 PR is 4.x, which spells the Galileo E1 and GPS L1C-P replicas differently:
# one type per replica, `GalileoE1B()` the CBOC one, `GalileoE1B_BOC11()` the BOC(1,1) one and
# `GPSL1C_P()` TMBOC, with no BOC(1,1) L1C-P. 5.0 chooses the modulation per instance. The rows
# below are built the way the running revision spells them, under the same labels; a row the
# revision has no replica for (`nothing`) is left out.
const _REPLICAS = if isdefined(GNSSSignals, :GalileoE1B_BOC11)
    Dict{String,Any}(
        "GalileoE1B(CBOC)" => () -> GalileoE1B(),
        "GalileoE1B" => () -> GNSSSignals.GalileoE1B_BOC11(),
        "GalileoE1C(CBOC)" => () -> GalileoE1C(),
        "GalileoE1C" => () -> GNSSSignals.GalileoE1C_BOC11(),
        "GPSL1C_P(TMBOC)" => () -> GPSL1C_P(),
        "GPSL1C_P" => nothing,
    )
else
    Dict{String,Any}(
        "GalileoE1B(CBOC)" => () -> GalileoE1B(GNSSSignals.CBOC),
        "GalileoE1B" => GalileoE1B,
        "GalileoE1C(CBOC)" => () -> GalileoE1C(GNSSSignals.CBOC),
        "GalileoE1C" => GalileoE1C,
        "GPSL1C_P(TMBOC)" => () -> GPSL1C_P(GNSSSignals.TMBOC),
        "GPSL1C_P" => GPSL1C_P,
    )
end
_replica_case(name, sampling_freq) = (name, _REPLICAS[name], sampling_freq)

# ─────────────────────────────────────────────────────────────────────────────
# 2000 sample code generation — fixed 2000-sample spot-check at a couple of representative rates. A
# small, stable sanity row for the plain (GPSL1/GPSL5) and CBOC (GalileoE1B(CBOC)) generators; full
# per-signal coverage lives in "1 ms code generation" below.
# ─────────────────────────────────────────────────────────────────────────────
for (name, signal, sampling_freq) in (("GPSL1", GPSL1CA(), 2e6Hz), ("GPSL5", GPSL5I(), 20e6Hz),
                           ("GalileoE1B(CBOC)", _REPLICAS["GalileoE1B(CBOC)"](), 15e6Hz))
    out = _buf(2000)
    SUITE["2000 sample code generation"]["$name @ $(_mhz(sampling_freq))"] = @benchmarkable gen_code!(
        $out, $signal, $1, $sampling_freq,
    ) evals = 10 samples = 10000
end

# ─────────────────────────────────────────────────────────────────────────────
# 1 ms code generation — one gen_code! fill of an N = round(Int, sampling_freq·1e-3)-sample epoch per signal, for
# EVERY signal the package defines. `sampling_freq` is chosen per (code_freq, subchip_factor P) family,
# so signals sharing a chip rate + modulation order share a rate and timing differences reflect the
# signal/modulation rather than a different sampling_freq; each row carries its sampling_freq in
# the label. sampling_freq clears the LUT's sampling_freq ≥ code_freq·P requirement with headroom:
#   1.023 MHz  P=1  BPSK         →  5 MHz   GPSL1CA
#   1.023 MHz  P=2  BOC(1,1)    →  5 MHz   GPSL1C_D, GPSL1C_P, GalileoE1B, GalileoE1C,
#                                          BeiDouB1C_D, BeiDouB1C_P
#   1.023 MHz  P=12 CBOC/TMBOC  → 15 MHz   GPSL1C_P(TMBOC), GalileoE1B(CBOC), GalileoE1C(CBOC)
#   0.5115 MHz P=1  BPSK (L2C)   →  2.5 MHz GPSL2CM, GPSL2CL
#   2.046 MHz  P=1  BPSK         → 10 MHz   BeiDouB1I
#   5.115 MHz  P=1  BPSK         → 20 MHz   GalileoE5aQP, GalileoE6B, GalileoE6C
#   10.23 MHz  P=1  BPSK         → 40 MHz   GPSL5I, GPSL5Q, GalileoE5aI, GalileoE5aQ,
#                                          GalileoE5bI, GalileoE5bQ, BeiDouB3I, BeiDouB2bI,
#                                          BeiDouB2aI, BeiDouB2aQ
# ─────────────────────────────────────────────────────────────────────────────
# Each case is (name, constructor, sampling_freq); `_case` names a default replica after its type.
_case(S, sampling_freq) = (String(nameof(S)), S, sampling_freq)
const _MS_CASES = (
    _case(GPSL1CA, 5e6Hz), _case(GPSL1C_D, 5e6Hz), _replica_case("GPSL1C_P", 5e6Hz),
    _replica_case("GPSL1C_P(TMBOC)", 15e6Hz),
    _case(GPSL2CM, 2.5e6Hz), _case(GPSL2CL, 2.5e6Hz), _case(GPSL5I, 40e6Hz), _case(GPSL5Q, 40e6Hz),
    _replica_case("GalileoE1B(CBOC)", 15e6Hz), _replica_case("GalileoE1B", 5e6Hz),
    _replica_case("GalileoE1C(CBOC)", 15e6Hz), _replica_case("GalileoE1C", 5e6Hz),
    _case(GalileoE5aI, 40e6Hz), _case(GalileoE5aQ, 40e6Hz), _case(GalileoE5aQP, 20e6Hz),
    _case(GalileoE5bI, 40e6Hz), _case(GalileoE5bQ, 40e6Hz), _case(GalileoE6B, 20e6Hz),
    _case(GalileoE6C, 20e6Hz), _case(BeiDouB1I, 10e6Hz), _case(BeiDouB3I, 40e6Hz),
    _case(BeiDouB2bI, 40e6Hz), _case(BeiDouB2aI, 40e6Hz), _case(BeiDouB2aQ, 40e6Hz),
    _case(BeiDouB1C_D, 5e6Hz), _case(BeiDouB1C_P, 5e6Hz),
)
for (name, make, sampling_freq) in _MS_CASES
    make === nothing && continue
    signal = make()
    N = round(Int, ustrip_hz(sampling_freq) * 1e-3)
    out = _buf(N)
    SUITE["1 ms code generation"]["$name @ $(_mhz(sampling_freq))"] = @benchmarkable gen_code!(
        $out, $signal, $1, $sampling_freq,
    ) evals = 10 samples = 1000
end

# ─────────────────────────────────────────────────────────────────────────────
# oversampling sweep — gen_code! across oversampling ratios (sampling_freq/code_freq = samples per chip) at a small
# (4k) and steady-state (64k) buffer. Guards the LUT's ratio-dependent path selection: the windowed
# permute (flat in the ratio) at low oversampling, switching to the exact boundary fill once the
# baked table is oversampled ≳10× (AVX-512) / ≳4× (AVX2). One representative signal (GPS L1 C/A,
# plain BPSK): its oversampling ratio equals the table-oversampling, so 2× exercises the permute
# path and 8×–32× the boundary fill around the switch. 17×/24× are non-power-of-two ratios (mixed
# m/m+1 runs, the magic-reciprocal path); 8×/32× are power-of-two (the shift path) on the SW = 16
# and SW = 64 store widths. 64×/128× cover runs longer than the widest store (the EXTRAS strided
# interior stores) — the region where the old run-fill fell off its `Val` ladder into the slow
# generic kernel.
# ─────────────────────────────────────────────────────────────────────────────
let signal = GPSL1CA(), code_freq = 1023e3Hz
    for oversampling in (2, 8, 17, 24, 32, 64, 128), (slabel, n) in (("4k", 4096), ("64k", 65536))
        sampling_freq = oversampling * code_freq
        out = _buf(n)
        # evals = 10 (average out per-call scheduling jitter — the 4k fills run in a few
        # hundred ns, where evals = 1 made the reported minimum swing ±25% on shared runners)
        # and samples = 10000, matching the "2000 sample" group, for a stable minimum.
        SUITE["oversampling sweep"]["$(lpad(oversampling, 2, '0'))x"][slabel] =
            @benchmarkable gen_code!($out, $signal, $1, $sampling_freq, $code_freq, $0.0, $0) evals = 10 samples = 10000
    end
end
