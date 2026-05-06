
using Pkg

# Pkg.add("DataStructures")
# Pkg.add("DSP")
# Pkg.add("LinearAlgebra")
using DataStructures
using DSP
using LinearAlgebra
using Base: atan

mutable struct HearingAid
    weights::Vector{Float64}
    nfft::Int64
    sample_buffer::CircularBuffer{Float64}
    taps::Matrix{Float64}
    temp::Vector{Float64}
    window::Vector{Float64}
    calibration_db::Matrix{Float64}
    sampling_rate::Float64
    spl_reference_db::Float64
    spl_power_estimate_lower_bound_db::Float64
    nbands::Int64
    apcoefficient::Float64
    synthesis_matrix::Matrix{Float64}
end

function HearingAid(
    nbands,
    buffer_s,
    sampling_rate,
    spl_reference_db,
    spl_power_estimate_lower_bound_db,
)
    nfft = (nbands - 1) * 2
    buffer_size = convert(Int, round(buffer_s * sampling_rate))
    window = calculate_window(nfft)
    ha = HearingAid(
        vcat(zeros(nbands - 1), 1, zeros(nbands - 2)),
        nfft,
        fill!(CircularBuffer{Float64}(buffer_size), 0),
        zeros(buffer_size, nfft),
        zeros(buffer_size),
        window,
        calculate_input_calibration_db(window, nbands, 100.0),
        sampling_rate,
        spl_reference_db,
        spl_power_estimate_lower_bound_db,
        nbands,
        0.5,
        calculate_synthesis_matrix(nbands, nfft),
    )
    return ha
end

function calculate_window(nfft)
    window_temp = hanning(nfft)
    window = window_temp ./ sum(window_temp)
    return window
end

function calculate_input_calibration_db(
    window::Vector{Float64},
    nbands::Int64,
    spl_reference_db::Float64,
)
    # Author: Joris Kraak
    # This function calculates ideal values for the input calibration of the
    # filterbank based on the SPL dB reference
    #
    # The analysis window in the power estimation smears power into adjacent
    # bands. For calibration pure tones on the center frequencies of the bands
    # are used, so this power is lost in input calibration. Additionally the
    # negative frequencies are ignored, which halves the power for all central
    # bands

    # The central band power contains factors of 0.5, one since negative
    # frequencies are ignored, the other because the mean-square value of a unit
    # amplitude sine is 0.5 (see above)
    central_band_power = 0.25 * sum(window)^2

    # To match the central band power with the SPL dB reference after analysis
    # the following offset has to be added
    input_calibration_db_offset = spl_reference_db - 10 * log10.(central_band_power)
    input_calibration_db = fill(input_calibration_db_offset, 1, nbands)

    # Since only half of the spectrum is used (the input signal is real), the
    # power at DC & Nyquist is overestimated by a factor 2, which is compensated
    # efficiently by subtracting 3dB
    input_calibration_db[[1, nbands]] .-= 3.0103
    return input_calibration_db
end

function calculate_center_frequencies(
    apcoefficient::AbstractFloat,
    nfft::Int64,
    sampling_rate::Float64,
)
    # References:
    # # Author: Joris Kraak
    # A.V. Oppenheim & D.H. Johnson "Discrete representation of signals"
    # Proceedings of the IEEE 60(6), 681-691, 1972.
    #
    # A. Harma, M. Karjalainen, L. Savioja, V. Valmaki, U.K. Laine &
    # J. Huopaniemi "Frequency-warped signal processing for audio applications"
    # Journal of the Audio Engineering Society 48(11), 1011-1031, 2000.
    #
    # J.M. Kates "Dynamic range compression using digital frequency warping"
    # Patent US 2003/0081804 A1, page 4, equation 3, 2001
    # https://www.google.com/patents/US20030081804
    f = (0:nfft/2)' * (2 * π / nfft)
    atan.(
        (1 - apcoefficient^2) * sin.(f),
        (1 + apcoefficient^2) * cos.(f) .+ 2 * apcoefficient,
    ) * (sampling_rate / 2) / π
end
calculate_center_frequencies(filterbank::HearingAid) = calculate_center_frequencies(
    filterbank.apcoefficient,
    filterbank.nfft,
    filterbank.sampling_rate,
)


function calculate_synthesis_matrix(nbands::Int64, nfft::Int64)
    nhalf = Int64(nfft / 2)
    synthesis_matrix = real(DSP.fft(Matrix{Float64}(I, nfft, nfft), 1)) / nfft
    dmatrix = Matrix{Float64}(I, nbands, nbands)
    extender_matrix = [
        dmatrix
        zeros(nbands - 2, 1) reverse(dmatrix[1:nbands-2, 1:nbands-2], dims = 2) zeros(nbands - 2, 1)
    ]
    synthesis_matrix = synthesis_matrix * extender_matrix
    synthesis_matrix = synthesis_matrix[1:nhalf, :]
    synthesis_matrix =
        reverse(Matrix{Float64}(I, nhalf, nhalf), dims = 2) * synthesis_matrix
    synthesis_window = hanning(nfft - 1)
    synthesis_matrix = Diagonal(synthesis_window[1:nhalf]) * synthesis_matrix
    return synthesis_matrix
end

function allpass_filter!(hearingaid)
    buffer_size, nfft = size(hearingaid.taps)
    M = 1
    for n = 1:buffer_size
        hearingaid.taps[n, 1] = hearingaid.sample_buffer[n]
        for tap = 2:nfft
            hearingaid.taps[n, tap] =
                hearingaid.temp[tap] - hearingaid.apcoefficient * hearingaid.taps[n, tap-M]
            hearingaid.temp[tap] =
                hearingaid.apcoefficient * hearingaid.taps[n, tap] +
                hearingaid.taps[n, tap-M]
        end
    end
end

function compute_power(hearingaid::HearingAid)
    nbands = hearingaid.nbands
    windowed_taps = hearingaid.window .* hearingaid.taps[end, :]
    fft_taps = DSP.fft(windowed_taps')[1:nbands]
    power = real(fft_taps .* conj(fft_taps))
    power[2:nbands-1] = 2 * power[2:nbands-1]
    return power
end

function convert_to_db(hearingaid::HearingAid, power::Vector{Float64})
    power_db = 10 * log10.(power) + reshape(hearingaid.calibration_db, :)
    #power_db = max.(power_db, hearingaid.spl_power_estimate_lower_bound_db)
    return power_db
end

"""
updates filter weights WarpedFilterBank .
"""
function update_weights!(hearingaid::HearingAid, gains::Vector{Float64})
    gains = 10 .^ (gains / 20)
    weights_temp = hearingaid.synthesis_matrix * gains
    weights = vcat(weights_temp, weights_temp[end-1:-1:1])
    push!(weights, 0)
    hearingaid.weights .= weights
end
