include("b1c_constants.jl")

"""
    BeiDouB1C_D{C} <: AbstractBeiDouSignal{C}

BeiDou B1C data signal (the data-carrying component of B1C).

Sine-phased BOC(1,1)-modulated 10230-chip primary code at 1.023 Mcps on the L1
band (1575.42 MHz), carrying the B-CNAV1 navigation message, tracked at 100 bit/s.
The data component has no secondary code (BDS-SIS-ICD-B1C-1.0 Table 5-1).

The primary code is a truncated Weil code (BDS-SIS-ICD-B1C-1.0 §5.2.1): a
length-10243 Weil code (modulo-2 sum of a Legendre sequence and a shifted copy)
cyclically truncated to 10230 chips, with a per-SVID phase difference `w` and
truncation point `p` (`B1C_DATA_WEIL_PARAMS`, ICD Table 5-2). PRNs 1-63.

# Example
```julia
b1c_d = BeiDouB1C_D()
get_code_length(b1c_d)   # 10230
get_modulation(b1c_d)    # BOCsin(1, 1)
get_band(b1c_d)          # L1()
```
"""
struct BeiDouB1C_D{C<:AbstractMatrix} <: AbstractBeiDouSignal{C}
    codes::C
    lut::SignalLUT    # embedded per-signal LUT, always populated; see `build_signal_lut` / `gen_code!`
end

"""
    BeiDouB1C_P{C, M} <: AbstractBeiDouSignal{C}

BeiDou B1C pilot signal (the dataless component of B1C, carrying 3/4 of the B1C
power).

The B1C pilot is specified as QMBOC(6,1,4/33) (BDS-SIS-ICD-B1C-1.0 §4.2, Eq. 4-10): in
the pilot's complex envelope, a BOC(1,1) subcarrier on the real arm and a BOC(6,1)
subcarrier in phase quadrature to it, with 4/33 of the pilot power on BOC(6,1). This
implementation generates a pure sine-phased **BOC(1,1)** replica (`get_modulation` returns
`BOCsin(1, 1)`; needs only `fs ≥ 2·1.023 MHz`). It is real-valued and captures the
principal BOC(1,1) arm, with 29/33 of the pilot power; a full QMBOC replica would be
complex-valued, unlike the real-valued CBOC replicas of [`GalileoE1B`](@ref) and
[`GalileoE1C`](@ref).

In the B1C composite, Eq. 4-3 is `s_data + j·s_pilot`: the ICD's phase table (Table 4-2)
puts the data at 0°, the pilot's BOC(1,1) arm at 90° and its minor BOC(6,1) arm back at
0°. The 90° between this replica and [`BeiDouB1C_D`](@ref) is what
[`get_carrier_phase_offset`](@ref) reports (`+0.25` cycles).

The 10230-chip primary code is a truncated Weil code (as for [`BeiDouB1C_D`](@ref), with
the pilot parameters `B1C_PILOT_WEIL_PARAMS`, ICD Table 5-3), overlaid with an 1800-chip
per-SVID secondary code, a truncated length-3607 Weil code (ICD Table 5-4), for an 18 s
tiered code, exposed via [`get_secondary_code`](@ref) as a [`PerPRNSecondaryCode`](@ref).
PRNs 1-63.

# Example
```julia
b1c_p = BeiDouB1C_P()
get_code_length(b1c_p)            # 10230
get_secondary_code_length(b1c_p)  # 1800
get_bit_rate(b1c_p)               # 0 Hz
```
"""
struct BeiDouB1C_P{C<:AbstractMatrix, M<:AbstractMatrix} <: AbstractBeiDouSignal{C}
    codes::C
    overlay_codes::M    # 1800 × 63 Int8 ±1 matrix, exposed via PerPRNSecondaryCode
    lut::SignalLUT      # embedded per-signal LUT, always populated; see `build_signal_lut` / `gen_code!`
end

const B1C_PRIMARY_WEIL_LENGTH = 10243     # Legendre length for the primary codes
const B1C_PRIMARY_LENGTH = 10230
const B1C_SECONDARY_WEIL_LENGTH = 3607    # Legendre length for the pilot secondary
const B1C_SECONDARY_LENGTH = 1800
const B1C_NUM_PRNS = 63

# Build the 10230 × 63 truncated-Weil primary-code matrix for the given per-SVID (w, p) table.
function _read_beidou_b1c_codes(wp_table)
    L = _legendre_sequence(B1C_PRIMARY_WEIL_LENGTH)
    codes = Matrix{Int8}(undef, B1C_PRIMARY_LENGTH, B1C_NUM_PRNS)
    for prn = 1:B1C_NUM_PRNS
        w, p = wp_table[prn]
        codes[:, prn] = _beidou_weil_code(B1C_PRIMARY_WEIL_LENGTH, B1C_PRIMARY_LENGTH, w, p, L)
    end
    codes
end

read_beidou_b1c_d_codes() = _read_beidou_b1c_codes(B1C_DATA_WEIL_PARAMS)
read_beidou_b1c_p_codes() = _read_beidou_b1c_codes(B1C_PILOT_WEIL_PARAMS)

# Build the 1800 × 63 B1C pilot secondary matrix (truncated length-3607 Weil codes).
function _build_beidou_b1c_secondary()
    L = _legendre_sequence(B1C_SECONDARY_WEIL_LENGTH)
    codes = Matrix{Int8}(undef, B1C_SECONDARY_LENGTH, B1C_NUM_PRNS)
    for prn = 1:B1C_NUM_PRNS
        w, p = B1C_PILOT_SECONDARY_WP[prn]
        codes[:, prn] = _beidou_weil_code(B1C_SECONDARY_WEIL_LENGTH, B1C_SECONDARY_LENGTH, w, p, L)
    end
    codes
end

function BeiDouB1C_D()
    codes = read_beidou_b1c_d_codes()
    lut = build_signal_lut(get_modulation(BeiDouB1C_D), codes, NoSecondaryCode())
    BeiDouB1C_D(codes, lut)
end

function BeiDouB1C_P()
    codes = read_beidou_b1c_p_codes()
    overlay = _build_beidou_b1c_secondary()
    # Too long to bake: stays residual in the SignalLUT, applied per primary period.
    lut = build_signal_lut(get_modulation(BeiDouB1C_P), codes, PerPRNSecondaryCode(overlay))
    BeiDouB1C_P(codes, overlay, lut)
end

# Shared interface.

get_modulation(::Type{<:BeiDouB1C_D}) = BOCsin(1, 1)
get_modulation(::Type{<:BeiDouB1C_P}) = BOCsin(1, 1)   # BOC(1,1) replica of QMBOC(6,1,4/33); see docstring

# Data is the in-phase reference (default 0); the pilot's BOC(1,1) arm, the one this
# replica tracks, is in quadrature: Eq. 4-3 `s_data + j·s_pilot` with the Galileo
# `I·cos − Q·sin` convention, Table 4-2 puts it at 90° → +1/4 cycle.
@inline get_carrier_phase_offset(::Type{<:BeiDouB1C_P}) = 0.25

# 75/25 pilot/data split: BDS-SIS-ICD-B1C-1.0 §4.2.2 gives data:pilot 1:3. This is the full
# ICD component split, not the 29/44 the BOC(1,1) pilot replica captures.
@inline get_relative_power(::Type{<:BeiDouB1C_D}) = 0.25
@inline get_relative_power(::Type{<:BeiDouB1C_P}) = 0.75

"""
$(SIGNATURES)

Get the band the signal is transmitted on.

BeiDou B1C shares the L1 carrier (1575.42 MHz), so this returns [`L1`](@ref).
"""
@inline get_band(::Type{<:BeiDouB1C_D}) = L1()
@inline get_band(::Type{<:BeiDouB1C_P}) = L1()

@inline get_signal_name(::Type{<:BeiDouB1C_D}) = "BeiDou B1C data"
@inline get_signal_name(::Type{<:BeiDouB1C_P}) = "BeiDou B1C pilot"

"""
$(SIGNATURES)

Get the code length for BeiDou B1C (10230 chips, both components).
"""
@inline get_code_length(::Type{<:BeiDouB1C_D}) = B1C_PRIMARY_LENGTH
@inline get_code_length(::Type{<:BeiDouB1C_P}) = B1C_PRIMARY_LENGTH

"""
$(SIGNATURES)

Get the nominal chip rate of BeiDou B1C (1.023 MHz, both components).
"""
@inline get_chip_rate(::Type{<:BeiDouB1C_D}) = 1_023_000Hz
@inline get_chip_rate(::Type{<:BeiDouB1C_P}) = 1_023_000Hz

"""
$(SIGNATURES)

Get the bit rate, as tracked, of BeiDou B1C data: 100 bit/s, the symbol rate of the
LDPC-coded B-CNAV1 message.
"""
@inline get_bit_rate(::Type{<:BeiDouB1C_D}) = 100Hz

"""
$(SIGNATURES)

Get the bit rate, as tracked, of BeiDou B1C pilot: 0 Hz, as it is dataless.
"""
@inline get_bit_rate(::Type{<:BeiDouB1C_P}) = 0Hz

"""
$(SIGNATURES)

Get the secondary code for BeiDou B1C data.

The B1C data component has no secondary code (BDS-SIS-ICD-B1C-1.0 Table 5-1); returns
[`NoSecondaryCode`](@ref).
"""
@inline get_secondary_code(::BeiDouB1C_D) = NoSecondaryCode()

"""
$(SIGNATURES)

Get the secondary code for BeiDou B1C pilot.

Every primary period (10 ms) is overlaid with one chip of an 1800-bit per-SVID
truncated Weil code (BDS-SIS-ICD-B1C-1.0 §5.2.2). Returns a [`PerPRNSecondaryCode`](@ref)
wrapping the 1800 × 63 overlay matrix.
"""
@inline get_secondary_code(s::BeiDouB1C_P) = PerPRNSecondaryCode(s.overlay_codes)

@inline get_supported_prns(::Type{<:BeiDouB1C_D}) = 1:63
@inline get_secondary_code_length(::Type{<:BeiDouB1C_D}) = 1

@inline get_supported_prns(::Type{<:BeiDouB1C_P}) = 1:63
@inline get_secondary_code_length(::Type{<:BeiDouB1C_P}) = 1800
