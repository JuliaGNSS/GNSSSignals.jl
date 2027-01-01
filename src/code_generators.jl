# Code generators shared by several signals: Gold codes from two shift registers, and the
# Legendre sequence of the Weil codes.
#
# The ICDs number the stages of a register 1..n from left to right. On each clock the
# register shifts toward the higher-numbered stages, and the feedback, the modulo-2 sum of
# the tapped stages, enters stage 1. Here a register is an integer with stage i in bit
# n - i: it reads like the ICD's bit string, shifts right, and has stage n as its low bit.

"""
$(SIGNATURES)

The mask of the given `stages` in a register of `n` stages.
"""
function _lfsr_mask(stages, n)
    mask = 0
    for stage in stages
        mask |= 1 << (n - stage)
    end
    mask
end

@inline function _lfsr_step(register, taps, n)
    feedback = count_ones(register & taps) & 1
    (register >> 1) | (feedback << (n - 1))
end

# Not inlined: with the constant arguments of the Galileo E5 codes, the compiler would step
# both registers in one SIMD vector, which is slower than stepping them apart.
"""
$(SIGNATURES)

Fill `code` with the ±1 chips of a Gold code, and return it.

The code is the modulo-2 sum of two registers of `n` stages, with the feedback masks
`taps1` and `taps2` and the start values `init1` and `init2`. Each register outputs its
last stage, or register 2 the modulo-2 sum of the stages in the mask `out2`. Chips are
mapped `0 -> -1`, `1 -> +1`.

If `reset1_at > 0`, register 1 starts over after chip `reset1_at`. Register 2 always runs
through the full code.
"""
@noinline function gen_gold_code!(code, n, taps1, taps2, init1, init2; reset1_at = 0, out2 = 1)
    register1 = init1
    register2 = init2
    for i in eachindex(code)
        code[i] = 2 * ((register1 ⊻ count_ones(register2 & out2)) & 1) - 1
        register1 = i == reset1_at ? init1 : _lfsr_step(register1, taps1, n)
        register2 = _lfsr_step(register2, taps2, n)
    end
    code
end

"""
$(SIGNATURES)

The Legendre sequence of prime length `p`, as a `BitVector` `L` whose element `L[t+1]` is
chip `t`: 1 if `t` is a quadratic residue, `t ≡ x² (mod p)` for some integer `x`, else 0.
Chip 0 is 0.

The Weil codes of GPS L1C (IS-GPS-800J §3.2.2.1.1) and of BeiDou B1C and B2a
(BDS-SIS-ICD-B1C-1.0 Eq. 5-2) are built from it.
"""
function _legendre_sequence(p)
    sequence = falses(p)
    # x and p - x have the same square, so half of them give every residue.
    for x = 1:(p - 1) ÷ 2
        sequence[mod(x * x, p) + 1] = true
    end
    sequence
end
