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

    # Every sample on a chip boundary must take the new chip (#74), also without a subcarrier.
    # At 3 samples per chip the step 1/3 rounds down to nearest, which would miss that.
    @testset "3 samples per chip, starting $p samples in" for p = 0:2
        sampled = gen_code(3 * 1023 - p, gpsl1ca, 1, 3 * 1023e3Hz, 1023e3Hz, p / 3)
        @test sampled == [l1_sat1_code[fld(k + p, 3)+1] for k = 0:length(sampled)-1]
    end
end
