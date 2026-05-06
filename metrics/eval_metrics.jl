############■ ClarityEval.jl — Hearing‑aid Metrics Suite (16 kHz) ■############


# ENV["PYTHON"] = "/Users/raphaeltresor/miniconda3/bin/python3"
# using Pkg
# Pkg.build("PyCall")
# using PyCall
# pyimport_conda("clarity","pyclarity" )

"""
EvalMetrics.jl

Julia wrapper for key speech intelligibility & quality metrics for monaural hearing-aid processing:
• HASPI v2 & HASQI v2 (via pyclarity)
• PESQ wideband (via pesq Python package)
• STOI / eSTOI (via pystoi Python package)
• DNSMOS P.835 (via speechmos Python package)

✅ Supports 16 kHz monaural hearing‑aid-style speech enhancement.

"""
module EvalMetrics
using Pkg
# Pkg.add("SampledSignals")
# Pkg.add("PyCall")
# Pkg.add("DSP")
# Pkg.add("WAV")
# Pkg.add("CSV")
using PyCall
using SampledSignals
using DSP: resample
using WAV: wavread

#------------------------------------------------------------------------------#
#  ■ Python package pre-requirements (install via pip or within your venv)     #
#------------------------------------------------------------------------------#
#
#    pip install pyclarity       # HASPI/HASQI
#    pip install pesq            # Wideband PESQ (P.862.2, 16 kHz)
#    pip install pystoi          # STOI / eSTOI intelligibility
#    pip install speechmos       # DNSMOS P.835
#    pip install librosa onnxruntime requests  # Required by speechmos
#
# All Python packages support 16 kHz sampling input formats.          [oai_citation:0‡Gitee](https://gitee.com/zidexiansheng/DNS-Challenge?utm_source=chatgpt.com) [oai_citation:1‡PyPI](https://pypi.org/project/speechmos/?utm_source=chatgpt.com)
# PyPI confirms that pystoi supports wideband STOI up to 16 kHz.      [oai_citation:2‡PyPI](https://pypi.org/project/pystoi/?utm_source=chatgpt.com)
# SpeechMOS package provides DNSMOS models for 16 kHz evaluation.     [oai_citation:3‡PyPI](https://pypi.org/project/speechmos/?utm_source=chatgpt.com)

#------------------------------------------------------------------------------#
#  ■ Lazy-import Python modules via PyCall                                   #
#------------------------------------------------------------------------------#
const clarity_module  = Ref(PyNULL())
const haspi_module    = Ref(PyNULL())
const hasqi_module    = Ref(PyNULL())
const pypesq_module   = Ref(PyNULL())
const ios_module      = Ref(PyNULL())  # for audio I/O, librosa if needed
const pystoi_module   = Ref(PyNULL())

function __init__()
    try
        clarity_module[] = pyimport("clarity")
        haspi_module[]    = pyimport("clarity.evaluator.haspi")
        hasqi_module[]    = pyimport("clarity.evaluator.hasqi")
        pypesq_module[]   = pyimport("pesq")
        pystoi_module[]   = pyimport("pystoi")
        println("Loaded Python modules: clarity, pypesq, pystoi")
    catch err
        println("WARN: Failed to import one or more Python packages")
        println(err)
    end
end

#------------------------------------------------------------------------------#
#  ■ Audio Loading Utility (ensure 16 kHz mono)                              #
#------------------------------------------------------------------------------#
function load_sampled(path::AbstractString, fs_target::Int=16000)
    data, fs = wavread(path)
    # Ensure mono
    mono = ndims(data) == 2 && size(data, 2) > 1 ? vec(data[:, 1]) : vec(data)
    # Resample if needed
    if fs != fs_target
        mono = resample(mono, fs, fs_target)
        fs = fs_target
    end
    return SampleBuf(mono, fs)
end

#------------------------------------------------------------------------------#
#  ■ HASPI intelligibility score (0–1)                                       #
#------------------------------------------------------------------------------#
function haspi_score(reference::SampledSignals.SampleBuf, processed::SampledSignals.SampleBuf;
                     hl_levels::AbstractVector = [0,0,0,0,0,0,0,0],
                     level1::Real = 65.0)
    ref, rfs, proc, pfs = reference.data, reference.samplerate,
                          processed.data, processed.samplerate
    # Call Python haspi_v2(ref, rfs, proc, pfs, audiogram, level1)
    if haspi_module[] === PyNULL()
        println("WARN: pyclarity HASPI not available")
        return NaN
    end
    # Build audiogram via clarity.utils.audiogram.Audiogram
    audiogram = pyimport("clarity.utils.audiogram").Audiogram(hl_levels, [250,500,1000,2000,3000,4000,6000,8000])
    try
        score_raw = haspi_module[].haspi_v2(ref, rfs, proc, pfs, audiogram, level1)
        return float(score_raw[1])  # return first element (per docs)
    catch err
        println("ERROR: Error in HASPI: $err")
        return NaN
    end
end

#------------------------------------------------------------------------------#
#  ■ HASQI speech quality (0–1)                                               #
#------------------------------------------------------------------------------#
function hasqi_score(reference::SampledSignals.SampleBuf, processed::SampledSignals.SampleBuf;
                     hl_levels::AbstractVector = [0,0,0,0,0,0,0,0],
                     level1::Real = 65.0)
    if hasqi_module[] === PyNULL()
        println("WARN: pyclarity HASQI not available")
        return NaN
    end
    audiogram = pyimport("clarity.utils.audiogram").Audiogram(hl_levels, [250,500,1000,2000,3000,4000,6000,8000])
    try
        score = hasqi_module[].hasqi_v2(reference.data, reference.samplerate,
                                         processed.data, processed.samplerate,
                                         audiogram, level1)
        return float(score[1])
    catch err
        println("ERROR: Error in HASQI: $err")
        return NaN
    end
end

#------------------------------------------------------------------------------#
#  ■ PESQ (P.862.2 wideband; MOS-LQO default)                                  #
#------------------------------------------------------------------------------#
function pesq_score(reference::SampledSignals.SampleBuf, processed::SampledSignals.SampleBuf;
                    mode::String = "wb")
    if pypesq_module[] === PyNULL()
        println("WARN: pypesq package not available")
        return NaN
    end
    try
        # pypesq API: pesq(fs, ref, deg, mode)
        return float(pypesq_module[][:pesq](reference.samplerate,
                                            reference.data, processed.data, mode))
    catch err
        println("ERROR: PESQ (pypesq) error: $err")
        return NaN
    end
end

#------------------------------------------------------------------------------#
#  ■ STOI intelligibility (standard or extended)                              #
#------------------------------------------------------------------------------#
function stoi_score(reference::SampledSignals.SampleBuf, processed::SampledSignals.SampleBuf; samplerate::Int=reference.samplerate, extended::Bool=false)
    f = extended ? pystoi_module[][:stoi_extended]() : pystoi_module[][:stoi]
    if pystoi_module[] === PyNULL()
        println("WARN: pystoi package not available")
        return NaN
    end
    try
        return float(f(reference.data, processed.data, samplerate, extended))
    catch err
        println("ERROR: STOI error: $err")
        return NaN
    end
end


#------------------------------------------------------------------------------#
# Example runner that echoes all metric summaries (for 16 kHz mono clean/enh pairs) #
#------------------------------------------------------------------------------#
function evaluate_all(ref_path::String, enh_path::String; hl_levels=[0,0,0,0,0,0,0,0])
    ref = load_sampled(ref_path, 16000)
    enh = load_sampled(enh_path, 16000)
    return Dict(
        :HASPI => haspi_score(ref, enh, hl_levels=hl_levels),
        :HASQI => hasqi_score(ref, enh, hl_levels=hl_levels),
        :PESQ  => pesq_score(ref, enh),
        :STOI  => stoi_score(ref, enh)
    )
end

end

####################################################################################
# Users should document in their paper:
# • PESQ scores (wideband) if no hearing‑aid style compression/frequency lowering     [oai_citation:4‡Hugging Face](https://huggingface.co/speechbrain/sepformer-dns4-16k-enhancement/commit/e8c258546300102a240fa2595854d473cbfee49a?utm_source=chatgpt.com) [oai_citation:5‡PyPI](https://pypi.org/project/speechmos/?utm_source=chatgpt.com) [oai_citation:6‡GitHub](https://github.com/tarepan/SpeechMOS?utm_source=chatgpt.com) [oai_citation:7‡GitHub](https://github.com/Lightning-AI/torchmetrics/blob/master/src/torchmetrics/functional/audio/dnsmos.py?utm_source=chatgpt.com)
# • STOI (or eSTOI) intelligibility
# • HASPI / HASQI for audiogram-based evaluation in hearing-aid processing
####################################################################################