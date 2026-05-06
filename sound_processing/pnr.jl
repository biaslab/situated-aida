using LinearAlgebra

struct ForgettingFactor
    ff_s::Float64
    ff_n::Float64
    th::Any
    function ForgettingFactor(sampling_rate::Float64, τ90_s::Int64, τ90_n::Int64, th::Any)
        ff_s = tau2ff(τ90_s, sampling_rate)
        ff_n = tau2ff(τ90_n, sampling_rate)
        th = th
        new(ff_s, ff_n, th)
    end
end

struct PNR
    env::ForgettingFactor
    amb::ForgettingFactor
    ambmad::ForgettingFactor
    vad::ForgettingFactor
    function PNR(
        sampling_rate::Float64,
        τ90env_s::Int64 = 5,
        τ90env_n::Int64 = 500,
        τ90amb_s::Int64 = 10000,
        τ90amb_n::Int64 = 1000,
        τ90ambmad_s::Int64 = 10000,
        τ90ambmad_n::Int64 = 1000,
        τ90vad_s::Int64 = 10,
        τ90vad_n::Int64 = 50,
        th::Int64 = 4,
    )
        env = ForgettingFactor(sampling_rate, τ90env_s, τ90env_n, nothing)
        amb = ForgettingFactor(sampling_rate, τ90amb_s, τ90amb_n, nothing)
        ambmad = ForgettingFactor(sampling_rate, τ90ambmad_s, τ90ambmad_n, nothing)
        vad = ForgettingFactor(sampling_rate, τ90vad_s, τ90vad_n, th)
        new(env, amb, ambmad, vad)
    end
end

mutable struct SignalStates
    env::Vector{Float64}
    amb::Vector{Float64}
    ambmad::Vector{Float64}
    vad::Vector{Float64}
    FFMIN::Float64
    function SignalStates(nbands::Int64 = 17)
        env = zeros(nbands)
        amb = zeros(nbands)
        ambmad = zeros(nbands)
        vad = zeros(nbands)
        FFMIN = 1
        new(env, amb, ambmad, vad, FFMIN)
    end
end

function tau2ff(τ90, sampling_rate)
    """
    TAU2forgeting_factor converts "90% final value settling time" (2.3*tau) for 
    LPF to forgetting factor
    forgeting_factor = TAU2forgeting_factor(TAU90,sampling_rate)
    TAU90 - time lapse [in msec] to 90% of final value
    sampling_rate    - sampling frequency [in KHz]

    forgeting_factor    - forgetting factor

    τ = τ90/2.3;
    forgeting_factor = 1 - exp(-1./(sampling_rate * τ + eps));
    """
    τ = τ90 / 2.3
    forgetting_factor = 1 - exp(-1 / (sampling_rate * τ + eps()))
    return forgetting_factor
end


function Lpf2(power, pnr::PNR, signalstate::SignalStates, method::String = "ambient")
    """
    %LPF2 low pass filter with 2 forgetting factors
    %
    % Y = LPF2(X,SY,FFS,FFN,PS,SMAD)
    % Y = SY + FF*(X - SY), where FF = PS*FFS + (1-PS)*FFN
    %
    % X     - new input sample
    % SY    - state, last output
    % FFS,FFN - forgetting factors 
    % PS    - 0<=PS<=1, external signal for FF control (e.g. PS=Prob(Speech)) 
    %         if nargin<5, PS = (X-SY)>0
    % SMAD  - state for Mean Absolute Deviation
    %
    % Y     - new output
    % YMAD  - Mean Absolute Deviation (MAD) of output signal
    """
    if method == "ambient"
        sy = signalstate.amb
        smad = signalstate.ambmad
        ffn = pnr.amb.ff_n
        ffs = pnr.amb.ff_s
    elseif method == "env"
        sy = signalstate.env
        smad = nothing
        ffn = pnr.env.ff_n
        ffs = pnr.env.ff_s
    elseif method == "vad"
        sy = signalstate.vad
        smad = nothing
        ffn = pnr.vad.ff_n
        ffs = pnr.vad.ff_s
    else
        error("method not found")
    end

    ps = signalstate.vad

    e = power - sy
    if ps === nothing
        ps = e > 0
    end
    forgeting_factor = ffn .+ ps * (ffs - ffn)
    forgeting_factor = max.(forgeting_factor, signalstate.FFMIN)
    y = sy .+ forgeting_factor .* e
    if smad !== nothing
        ymad = smad .+ forgeting_factor .* (abs.(power - y) - smad)
        return y, ymad
    else
        return y
    end
end

function mmsGain(XNR::Vector{Float64}, nbands::Int64 = 17, gmindb::Int64 = 12)
    gmin = 10^(-gmindb / 20)
    XNR0 = vec(round(-20 * log10(1 - gmin)) * ones(1, nbands))
    XNR = XNR + XNR0 # add ofsampling_rateet (equiv to minimal gain)
    Gdb = 20 * log10.(1 .- 10 .^ (-XNR / 20) .+ eps())
    return Gdb
end

function gain_pnr(
    power::Vector{Float64},
    pnr::PNR,
    signalstates::SignalStates,
    gmindb::Int64 = 12,
    nbands::Int64 = 17,
)

    # ambient noise + mean absolute deviation
    signalstates.amb, signalstates.ambmad = Lpf2(power, pnr, signalstates, "ambient")

    # noisy signal envelope tracking
    signalstates.env = Lpf2(power, pnr, signalstates, "env")

    # gain
    XNR = max.(signalstates.env .- signalstates.amb, 0) # signal-to-noise ratio
    Gdb = mmsGain(XNR, nbands, gmindb)

    # signal activity detection
    Vai = float(power .- signalstates.amb .- signalstates.ambmad .- pnr.vad.th .> 0) # v voice (signal) activity indicator
    signalstates.vad = Lpf2(Vai, pnr, signalstates, "vad")

    return Gdb
end
