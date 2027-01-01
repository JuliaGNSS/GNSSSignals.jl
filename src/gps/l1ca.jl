"""
    GPSL1CA{C} <: AbstractGPSSignal{C}

GPS L1 C/A signal.

The legacy civil GPS signal on the L1 band (1575.42 MHz). BPSK-modulated
1023-chip C/A code at 1.023 Mcps, fully modulated by the 50 bit/s navigation
message (no pilot component).

# Example
```julia
gpsl1ca = GPSL1CA()
get_code_length(gpsl1ca)   # 1023
get_band(gpsl1ca)          # L1()
```
"""
struct GPSL1CA{C<:AbstractMatrix} <: AbstractGPSSignal{C}
    codes::C
    lut::SignalLUT    # embedded per-signal LUT, always populated; see `build_signal_lut` / `gen_code!`
end

get_modulation(::Type{<:GPSL1CA}) = BPSK()

# IS-GPS-200N Table 3-III: the L1 P(Y) carrier is the in-phase (I) reference; §3.3.1.5.1
# puts C/A in quadrature, "lagging the P signal by 90 degrees" → −1/4 cycle. L1C rides the
# P(Y) in-phase carrier (offset 0), so C/A and L1C are 90° apart (IS-GPS-800J §3.2.1.6.1).
@inline get_carrier_phase_offset(::Type{<:GPSL1CA}) = -0.25

@inline get_band(::Type{<:GPSL1CA}) = L1()

# C/A is a single component, so it has no composite to be a share of; it is scaled against
# the L1C composite on the same carrier: −158.5 dBW (IS-GPS-200N, Table 3-Va) against L1C's
# −157.0, i.e. 1.5 dB below, 10^(-0.15). One of two values in the package that are not bare
# ICD power splits, with `GalileoE5aQP`. See [`get_relative_power`](@ref).
@inline get_relative_power(::Type{<:GPSL1CA}) = 0.7079457843841379

@inline get_signal_name(::Type{<:GPSL1CA}) = "GPS L1 C/A"

# G1 = X¹⁰ + X³ + 1 ; G2 = X¹⁰ + X⁹ + X⁸ + X⁶ + X³ + X² + 1 (IS-GPS-200N §3.3.2.3)
const L1CA_G1_FEEDBACK = (3, 10)
const L1CA_G2_FEEDBACK = (2, 3, 6, 8, 9, 10)
const L1CA_REGISTER_LENGTH = 10
const L1CA_CODE_LENGTH = 1023

# The two G2 stages whose modulo-2 sum delays G2 by the code phase of PRN 1-37
# (IS-GPS-200N Table 3-Ia, "Code Phase Selection C/A(G2i)"). PRNs 34 and 37 share a code.
const L1CA_G2_PHASE_SELECT = (
    (2, 6), (3, 7), (4, 8), (5, 9), (1, 9), (2, 10), (1, 8), (2, 9), (3, 10), (2, 3),
    (3, 4), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (1, 4), (2, 5), (3, 6), (4, 7),
    (5, 8), (6, 9), (1, 3), (4, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 6), (2, 7),
    (3, 8), (4, 9), (5, 10), (4, 10), (1, 7), (2, 8), (4, 10),
)

function read_gpsl1ca_codes()
    n = L1CA_REGISTER_LENGTH
    g1_taps = _lfsr_mask(L1CA_G1_FEEDBACK, n)
    g2_taps = _lfsr_mask(L1CA_G2_FEEDBACK, n)
    all_ones = (1 << n) - 1     # G1 and G2 start
    codes = Matrix{Int8}(undef, L1CA_CODE_LENGTH, length(L1CA_G2_PHASE_SELECT))
    for (prn, stages) in enumerate(L1CA_G2_PHASE_SELECT)
        gen_gold_code!(view(codes, :, prn), n, g1_taps, g2_taps, all_ones, all_ones;
            out2 = _lfsr_mask(stages, n))
    end
    codes
end

function GPSL1CA()
    codes = read_gpsl1ca_codes()
    lut = build_signal_lut(get_modulation(GPSL1CA), codes, NoSecondaryCode())
    GPSL1CA(codes, lut)
end

"""
$(SIGNATURES)

Get the code length for GPS L1 C/A (1023 chips).

# Examples
```julia-repl
julia> get_code_length(GPSL1CA())
1023
```
"""
@inline function get_code_length(::Type{<:GPSL1CA})
    1023
end

"""
$(SIGNATURES)

Get the secondary code for GPS L1 C/A, which has none ([`NoSecondaryCode`](@ref)).

# Examples
```julia-repl
julia> get_secondary_code(GPSL1CA())
NoSecondaryCode()
```
"""
@inline function get_secondary_code(::GPSL1CA)
    NoSecondaryCode()
end

"""
$(SIGNATURES)

Get the nominal chip rate of GPS L1 C/A (1.023 MHz).

# Examples
```julia-repl
julia> get_chip_rate(GPSL1CA())
1023000 Hz
```
"""
@inline function get_chip_rate(::Type{<:GPSL1CA})
    1_023_000Hz
end

"""
$(SIGNATURES)

Get the bit rate, as tracked, of GPS L1 C/A.

The LNAV message is broadcast at 50 bit/s with no convolutional code, its Hamming parity
bits included in that rate.

# Examples
```julia-repl
julia> get_bit_rate(GPSL1CA())
50 Hz
```
"""
@inline function get_bit_rate(::Type{<:GPSL1CA})
    50Hz
end

@inline get_supported_prns(::Type{<:GPSL1CA}) = 1:37
@inline get_secondary_code_length(::Type{<:GPSL1CA}) = 1
