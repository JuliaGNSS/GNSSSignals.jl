@testset "GPS L1 C/A" begin
    gpsl1ca = GPSL1CA()
    # PRN 1 reference code (1023 chips, packed ±1 hex). Provenance: carried over
    # from the former `test_codes.jl` literal `L1_SAT1_CODE`, whose original
    # source is not recorded in the repository history (it was added in #28).
    l1_sat1_code = _load_packed_hex_fixture(
        joinpath(@__DIR__, "fixtures", "gps_l1ca_prn1_primary.hex.gz"),
        1023,
    )
    @test @inferred(get_band(gpsl1ca)) == L1()
    @test @inferred(get_center_frequency(gpsl1ca)) == 1.57542e9Hz
    @test @inferred(get_code_length(gpsl1ca)) == 1023
    @test @inferred(get_secondary_code_length(gpsl1ca)) == 1
    @test @inferred(get_secondary_code(gpsl1ca)) isa NoSecondaryCode
    @test @inferred(get_code(gpsl1ca, 0, 1)) == 1
    @test @inferred(get_code(gpsl1ca, 0.0, 1)) == 1
    @test @inferred(GNSSSignals.get_code_unsafe(gpsl1ca, 0.0, 1)) == 1
    @test @inferred(get_bit_rate(gpsl1ca)) == 50Hz
    @test @inferred(get_chip_rate(gpsl1ca)) == 1023e3Hz
    @test get_code.(gpsl1ca, 0:1022, 1) == l1_sat1_code
    @test @inferred(get_modulation(gpsl1ca)) == GNSSSignals.BPSK()
    @test get_signal_name(gpsl1ca) == "GPS L1 C/A"

    @test get_code_spectrum(gpsl1ca, 0) ≈ 1.0Hz / get_chip_rate(gpsl1ca)
    @testset "Test $(m). zero" for m = 1:10
        @test get_code_spectrum(gpsl1ca, m * get_chip_rate(gpsl1ca)) == 0
        @test get_code_spectrum(gpsl1ca, -m * get_chip_rate(gpsl1ca)) == 0
    end
    @test sum(get_code_spectrum.(gpsl1ca, -1e12:1e4:1e12)) * 1e4 ≈ 1 rtol = 1e-5

    @test get_chip_rate_to_center_frequency_ratio(gpsl1ca) ≈ 1 / 1540
end

# Code delay of G2 in chips and first 10 chips in octal per PRN, IS-GPS-200N Table 3-Ia.
const ICD_L1CA = (
    (5, 0o1440), (6, 0o1620), (7, 0o1710), (8, 0o1744), (17, 0o1133), (18, 0o1455),
    (139, 0o1131), (140, 0o1454), (141, 0o1626), (251, 0o1504), (252, 0o1642),
    (254, 0o1750), (255, 0o1764), (256, 0o1772), (257, 0o1775), (258, 0o1776),
    (469, 0o1156), (470, 0o1467), (471, 0o1633), (472, 0o1715), (473, 0o1746),
    (474, 0o1763), (509, 0o1063), (512, 0o1706), (513, 0o1743), (514, 0o1761),
    (515, 0o1770), (516, 0o1774), (859, 0o1127), (860, 0o1453), (861, 0o1625),
    (862, 0o1712), (863, 0o1745), (950, 0o1713), (947, 0o1134), (948, 0o1456),
    (950, 0o1713),
)

# One period of a 10-stage register that starts all-ones and outputs stage 10
# (IS-GPS-200N §3.3.2.3).
function _reference_l1ca_register(taps)
    stages = ones(Int, 10)
    map(1:1023) do _
        output = stages[10]
        feedback = isodd(sum(stages[collect(taps)]))
        stages = [feedback; stages[1:9]]
        output
    end
end

@testset "GPS L1 C/A codes match IS-GPS-200 for every PRN" begin
    codes = get_codes(GPSL1CA())
    @test size(codes) == (1023, length(ICD_L1CA))
    g1 = _reference_l1ca_register((3, 10))
    g2 = _reference_l1ca_register((2, 3, 6, 8, 9, 10))
    for (prn, (g2_delay, first_chips)) in enumerate(ICD_L1CA)
        bits = g1 .⊻ circshift(g2, g2_delay)
        @test evalpoly(2, reverse(bits[1:10])) == first_chips
        @test codes[:, prn] == 2 .* bits .- 1
    end
end
