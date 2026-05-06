"""
Metrics - A comprehensive speech enhancement evaluation module
Integrates PESQ, STOI, and DNSMOS for quality assessment
"""

module Metrics
import Pkg; Pkg.add("CSV")
Pkg.add("DataFrames")
Pkg.add("JSON3")
Pkg.add("Logging")
Pkg.add("Statistics")
Pkg.add("Random")
Pkg.add("WAV")
Pkg.add("Dates")
import Pkg; Pkg.add("PyCall")
using CSV
using DataFrames
using JSON3
using Logging
using Statistics
using Random

# ENV["PYTHON"] = "/Users/raphaeltresor/miniconda3/envs/pesq_env/bin/python"
# using Pkg
# Pkg.build("PyCall")
# @show PyCall.python

using PyCall
using WAV
using Dates


export get_metrics, pesq_score, stoi_score, dnsmos_score, evaluate_all

# Global variables for Python modules
const pesq_module = Ref{Any}(nothing)
const pystoi_module = Ref{Any}(nothing)
const dnsmos_module = Ref{Any}(nothing)

"""
Initialize Python modules for metrics calculation
"""
function __init__()
    try
        # Import Python modules for real metric calculations
        global pesq_module
        global pystoi_module
        # global dnsmos_module
        
        # Load Python modules
        pesq_module[] = pyimport("pesq")
        pystoi_module[] = pyimport("pystoi")
        
    #     # Load DNSMOS wrapper (now installed as a Python package)
    #     try
    #         dnsmos_module[] = pyimport("dnsmos_wrapper")
    #     catch e
    #         error("Failed to import dnsmos_wrapper: $e")
    #     end
        
        @info "Python modules loaded successfully: pesq, pystoi"
    catch e
        error("Failed to load Python modules. To enable all metrics, install: pip install pesq pystoi dnsmos. Error: $e")
    end
end

"""
Calculate PESQ (Perceptual Evaluation of Speech Quality) score

Parameters:
- reference: Reference audio signal as Vector{Float64}
- denoised: Denoised audio signal as Vector{Float64}
- fs: Sample rate in Hz (must be 16000 Hz)
- mode: PESQ mode ("wb" for wideband, "nb" for narrowband)

Returns:
- Float64: PESQ score
"""
function pesq_score(reference::Vector{Float64}, denoised::Vector{Float64}, fs::Int; 
                   mode::String="wb")::Float64
    if fs != 16000
        error("PESQ only supports 16000 Hz sample rate, got $fs Hz")
    end
        
    if pesq_module[] === nothing
        error("PESQ module not available. Please install pesq: pip install pesq")
    end
    
    try
        score = pesq_module[].pesq(fs, reference, denoised, mode)
        return Float64(score)
    catch e
        @error "PESQ calculation failed" exception=(e, catch_backtrace())
        rethrow(e)
    end
end

"""
Calculate STOI (Short-Time Objective Intelligibility) score

Parameters:
- reference: Reference audio signal as Vector{Float64}
- denoised: Denoised audio signal as Vector{Float64}
- fs: Sample rate in Hz (must be 16000 Hz)
- extended: Whether to use extended STOI (default: false)

Returns:
- Float64: STOI score
"""
function stoi_score(reference::Vector{Float64}, denoised::Vector{Float64}, fs::Int; 
                   extended::Bool=false)::Float64
    
    if fs != 16000
        error("STOI only supports 16000 Hz sample rate, got $fs Hz")
    end
    
    if pystoi_module[] === nothing
        error("STOI module not available. Please install pystoi: pip install pystoi")
    end
    
    try
        if extended
            score = pystoi_module[].stoi_extended(reference, denoised, fs, extended)
        else
            score = pystoi_module[].stoi(reference, denoised, fs, extended)
        end
        return Float64(score)
    catch e
        @error "STOI calculation failed" exception=(e, catch_backtrace())
        rethrow(e)
    end
end

# """
# Calculate DNSMOS (Deep Noise Suppression Mean Opinion Score) using Microsoft's DNSMOS P.835

# Reference:
# Reddy, C. K. A., Gopal, V., & Cutler, R. (2022). DNSMOS P.835: A non-intrusive perceptual 
# objective speech quality metric to evaluate noise suppressors. ICASSP 2022 IEEE International 
# Conference on Acoustics, Speech and Signal Processing (ICASSP), IEEE.

# Citation:
# @inproceedings{reddy2022dnsmos,
#   title={DNSMOS P.835: A non-intrusive perceptual objective speech quality metric to evaluate noise suppressors},
#   author={Reddy, Chandan KA and Gopal, Vishak and Cutler, Ross},
#   booktitle={ICASSP 2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
#   year={2022},
#   organization={IEEE}
# }

# Parameters:
# - processed: Processed audio signal as Vector{Float64}
# - fs: Sample rate in Hz (must be 16000 Hz)

# Returns:
# - Dict{String, Float64}: Dictionary containing SIG, BAK, and OVRL scores
# """
# function dnsmos_score(processed::Vector{Float64}, fs::Int)::Dict{String, Float64}
    
#     if fs != 16000
#         error("DNSMOS only supports 16000 Hz sample rate, got $fs Hz")
#     end
    
#     if dnsmos_module[] === nothing
#         error("DNSMOS module not available. Please install dnsmos: pip install dnsmos")
#     end
    
#     try
#         # DNSMOS API: dnsmos(processed_audio, sample_rate) - returns dict with SIG, BAK, OVRL
#         scores = dnsmos_module[].dnsmos(processed, fs)
#         return Dict{String, Float64}(
#             "SIG" => Float64(scores["SIG"]),
#             "BAK" => Float64(scores["BAK"]),
#             "OVRL" => Float64(scores["OVRL"])
#         )
#     catch e
#         @error "DNSMOS calculation failed" exception=(e, catch_backtrace())
#         rethrow(e)
#     end
# end



# """
# Evaluate all metrics for a reference-processed pair

# Parameters:
# - reference: Reference audio signal as Vector{Float64}
# - denoised: Denoised audio signal as Vector{Float64}
# - fs: Sample rate in Hz (must be 16000 Hz)

# Returns:
# - Dict{String, Float64}: Dictionary containing all metric scores (PESQ, STOI, SIG, BAK, OVRL)
# """
# function evaluate_all(reference::Vector{Float64}, denoised::Vector{Float64}, fs::Int)::Dict{String, Float64}
    
#     # Validate inputs first
#     if isempty(reference) || isempty(denoised)
#         error("Signals cannot be empty")
#     end
    
#     if length(reference) != length(denoised)
#         error("Signal length mismatch: reference=$(length(reference)) samples, denoised=$(length(denoised)) samples")
#     end
    
#     results = Dict{String, Float64}()
    
#     # Calculate PESQ and STOI
#     results["PESQ"] = pesq_score(reference, denoised, fs)
#     results["STOI"] = stoi_score(reference, denoised, fs)
    
#     # Calculate DNSMOS (returns dict with SIG, BAK, OVRL)
#     dnsmos_scores = dnsmos_score(denoised, fs)
#     results["SIG"] = dnsmos_scores["SIG"]
#     results["BAK"] = dnsmos_scores["BAK"]
#     results["OVRL"] = dnsmos_scores["OVRL"]
    
#     return results
# end

"""
Get available metrics
"""
function get_metrics()
    metrics = Dict{String, Function}(
        "pesq" => pesq_score,
        "stoi" => stoi_score,
        # "dnsmos" => dnsmos_score
    )
    return metrics
end


end # module
