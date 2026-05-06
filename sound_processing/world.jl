import Pkg
# Pkg.add("SampledSignals")
# Pkg.add("DataStructures")
# Pkg.add("Distributions")
# Pkg.add("RxEnvironments")
# Pkg.add("FileIO")
# Pkg.add("FunctionWrappers")
# Pkg.add("WAV")
# Pkg.add("Plots")
# Pkg.add("Rocket")

using WAV
using SampledSignals
using DataStructures
using Distributions
using RxEnvironments
using FileIO
using FunctionWrappers
using Rocket
using Plots
include("hearingaid.jl")
include("pnr.jl")
include("../metrics/metrics.jl")
include("../model/happiness_tracking.jl")
# include("hearingaid.jl")
# include("../agents/user.jl")
# include("../generative_model/happiness_tracking.jl")

export create_world, listen

#------------------------------------------------------------------------
# Data Structures --------------------------------------------------------
#------------------------------------------------------------------------

# struct Gains
#     gains::Vector{Float64}
# end



struct Feedback 
    data::Union{Bool,Nothing}
end
convert_bool(x::Union{Bool, Nothing}) = x === nothing ? 0.0 : x ? 1.0 : -1.0 # Convert Feedback to Float64, in order to use it in an RxInfer model


struct Setting{T}
    parameters::T
end

#------------------------------------------------------------------------
# Environment Entities --------------------------------------------------------
#------------------------------------------------------------------------


mutable struct World
    sound::SampleBuf{Float64,2}
    sound_index_start::Int
    sound_index_end::Int
    samplerate::Int
end
World(sound) = World(sound, 1, 1, sound.samplerate)

struct User end

# Agent------------------------------------------------------------------------

const SettingFunc{T} = FunctionWrappers.FunctionWrapper{Vector{Setting{T}}, Tuple{Vector{Setting{T}}, Vector{Feedback}}}

mutable struct RxAgent{T} 
    user_preference::Dict{Symbol,Any}
    settings_history::Vector{Setting{T}}
    feedback_history::Vector{Feedback} 
    policy::SettingFunc{T} # for generating a planning 
    planning::Vector{Setting{T}}  # for planning future settings
end


RxAgent{T}() where T = RxAgent{T}(Dict{Symbol,Any}(), Setting{T}[], Feedback[], wrapped_random_policy , Setting{T}[])
RxAgent{T}(user_preference::Dict{Symbol, Any}, policy::SettingFunc{T}) where T = RxAgent{T}(user_preference, Setting{T}[], Feedback[], policy, Setting{T}[])

function random_policy(settings_history::Vector{Setting{Float64}}, feedback_history::Vector{Feedback})
    set = rand()
    return Setting(set)
end

wrapped_random_policy = SettingFunc{Float64}(random_policy)


# function RxAgent{Float64}(θ_mean::Float64, θ_var::Float64, Λ::Float64, u_0::Float64,policy::SettingFunc{Float64};indifferance=0.03::Float64)
#     dict = Dict(:θ_mean => θ_mean, :θ_var => θ_var, :Λ => Λ, :u_0 => u_0,:indif => indifferance)
#     return RxAgent{Float64}(dict, Setting{Float64}[], Feedback[], policy, Setting{Float64}[])
# end

function RxAgent{Float64}(θ_mean::Float64, θ_var::Float64, Λ::Float64, m_h_0::Float64, V_h_0::Float64, policy::SettingFunc{Float64};τ=0.03::Float64)
    dict = Dict(:θ_mean => θ_mean, :θ_var => θ_var, :Λ => Λ, :h0_mean => m_h_0, :h0_var => V_h_0, :τ => τ)
    return RxAgent{Float64}(dict, Setting{Float64}[], Feedback[], policy, Setting{Float64}[])
end

# RxAgent{Float64}(θ_prior_mean_init, θ_prior_var_init, Λ, h_ref, θ_prior_var_init, wrapped_random_policy; τ=τ)




# #Update agent when received Feedback from the user
# update!(agent::RxAgent{T}, feedback::Feedback) where T = begin 
#     if !isempty(agent.user_preference)
#         push!(agent.feedback_history,feedback)
#         if isempty(agent.planning)
#             # u = last(agent.settings_history).parameters
#             u = [ transform(i.parameters) for i in agent.settings_history]
#             d = agent.user_preference
#             feedbacks = [ convert_bool(i.data) for i in agent.feedback_history]
#             # RxInfer.disable_inference_error_hint!()
#             result = infer(
#                 model =  EUM_linearization(u=u, β=0.0001, Λ=d[:Λ], τ=d[:τ], K=length(feedbacks), m_h_0=d[:h0_mean], V_h_0=d[:h0_var], m_theta=d[:θ_mean], V_theta=d[:θ_var]),
#                 data = (r=feedbacks,),
#                 # meta = delta_meta,
#                 # constraints = no_variational_constraints(),
#                 initialization = init(0.2,1.0),
#                 free_energy = false,  
#                 showprogress = true,)
#             θ_posterior = result.posteriors[:θ]
#             m, v = mean_var(θ_posterior)
#             agent.user_preference[:θ_mean] = m
#             agent.user_preference[:θ_var] = v
#             print("Agent recieves a feedback $(feedback.data) from the HAUser and upadte user_preference.\n")
#         else
#             print("Agent recieves a feedback $(feedback.data) from the HAUser but do not update user_preference because the scanning section not ended.\n")
#         end
#     end
# end

# User{T} ------------------------------------------------------------------------
# const FeedbackFunc{T} = FunctionWrappers.FunctionWrapper{Feedback, Tuple{Setting{T}}} 

# mutable struct User{T}  
#     compute_feedback::FeedbackFunc{T}
#     data::Dict{Symbol,Any}
# end

# User{T}(compute_feedback::FeedbackFunc{T}) where T = User{T}(compute_feedback::FeedbackFunc{T},Dict{Symbol, Any}())
# User{Float64}(compute_feedback::FeedbackFunc{T},β::Float64) where T = User{T}(compute_feedback::FeedbackFunc{T},Dict(:β => β))
# easyUserModel = (setting::Setting{Float64}) -> Feedback(true)
# wrapped_simpleUserModel = FeedbackFunc{Float64}(easyUserModel)



#------------------------------------------------------------------------
# RxEnvironment Interactions --------------------------------------------------------
#------------------------------------------------------------------------

function next!(world::RxEnvironments.RxEntity{T,S,E,A} where {T<:World,S,E,A})
    RxEnvironments.next!(RxEnvironments.observations(world), RxEnvironments.TimerMessage())
end

# Update --------------------------------------------------------
RxEnvironments.update!(world::World, Δt) = nothing
RxEnvironments.update!(agent::RxAgent, Δt::Float64) = nothing
RxEnvironments.update!(user::User , Δt::Float64) = nothing
RxEnvironments.update!(hearing_aid::HearingAid, Δt::Float64) = nothing
RxEnvironments.update!(::HearingAid, t) = nothing
# RxEnvironments.update!(user::User{Float64}) = nothing
RxEnvironments.update!(agent::RxAgent{T}) where T = nothing




# Emits --------------------------------------------------------
RxEnvironments.emits(hearingaid::HearingAid, world::World, any) = false
# RxEnvironments.emits(hearingaid::HearingAid, other, parameters::Gains) = false
# RxEnvironments.emits(hearingaid::HearingAid, world::World, parameters::Gains) = false
RxEnvironments.emits(
    agent::RxAgent{T},
    hearingaid::HearingAid,
    sample::SubArray{Float64},
) where T = false
# RxEnvironments.emits(agent::RxAgent, hearingaid::HearingAid, feedback::Feedback) =
#     false
RxEnvironments.emits(user::User , hearingaid::HearingAid, sample::SubArray{Float64}) = false
# RxEnvironments.emits(::User{T} , ::RxAgent{T}) where T = false
# RxEnvironments.emits(::RxAgent{T},::User{T} ) where T= false




# What ot send --------------------------------------------------------
# Send the current sound to the hearing aid
function RxEnvironments.what_to_send(hearingaid::HearingAid, world::World)
    if world.sound_index_end == length(world.sound)
        world.sound_index_start = 1
    else
        world.sound_index_start = world.sound_index_end + 1
    end
    seconds_of_data = 0.001
    samples_of_data = round(Int, seconds_of_data * world.samplerate)
    if world.sound_index_start + samples_of_data > length(world.sound)
        world.sound_index_end = length(world.sound)
    else
        world.sound_index_end = world.sound_index_start + samples_of_data
    end
    return view(world.sound, world.sound_index_start:world.sound_index_end)
end


function RxEnvironments.what_to_send(
    agent::RxAgent,
    hearingaid::HearingAid,
    sample::SubArray{Float64},
)
    powers = compute_power(hearingaid)
    return convert_to_db(hearingaid, powers)
end # the data used to do sound processing

function RxEnvironments.what_to_send(
    user::User ,
    hearingaid::HearingAid,
    sample::SubArray{Float64},
) where T
    inferred = last(hearingaid.taps * hearingaid.weights, length(sample))
    return inferred
end # user listening to the sound produces by the hearing aid  



# Receive --------------------------------------------------------
function RxEnvironments.receive!(
    hearingaid::HearingAid,
    world::World,
    sample::SubArray{Float64},
)
    append!(hearingaid.sample_buffer, sample)
    allpass_filter!(hearingaid)
end

# function RxEnvironments.receive!(hearingaid::HearingAid, agent::RxAgent, gains::Gains)
#     update_weights!(hearingaid, gains.gains)
# end

# receive feedback from the user and update belief about user preference
function RxEnvironments.receive!(agent::RxAgent{T}, user::User,feedback::Feedback) where T
    if !isempty(agent.user_preference)
        push!(agent.feedback_history,feedback)
        if isempty(agent.planning) || feedback.data == true
            # u = last(agent.settings_history).parameters
            u = [ transform(i.parameters) for i in agent.settings_history]
            d = agent.user_preference
            feedbacks = [ convert_bool(i.data) for i in agent.feedback_history]
            # RxInfer.disable_inference_error_hint!()
            result = infer(
                model = EUM_linearization(u=u, β=0.0001, Λ=d[:Λ], τ=d[:τ], K=length(feedbacks), m_h_0=d[:h0_mean], V_h_0=d[:h0_var], m_theta=d[:θ_mean], V_theta=d[:θ_var]),
                data  = (r=feedbacks,),
                # meta = delta_meta,
                # constraints = no_variational_constraints(),
                initialization = init(0.2,1.0),
                free_energy = false,  
                showprogress = true,)
            θ_posterior = result.posteriors[:θ]
            m, v = mean_var(θ_posterior)
            agent.user_preference[:θ_mean] = m
            agent.user_preference[:θ_var] = v
            agent.planning = []
            print("Agent recieves a feedback $(feedback.data) from the HAUser and upadte user_preference.\n")
        else
            print("Agent recieves a feedback $(feedback.data) from the HAUser but do not update user_preference because the scanning section not ended.\n")
        end
    end
end

# function RxEnvironments.receive!(agent::RxAgent{T}, user::User,feedback::Feedback) where T
#     if !isempty(agent.user_preference)
#         push!(agent.feedback_history,feedback)
#         if isempty(agent.planning)
#             # u = last(agent.settings_history).parameters
#             u = [ transform(i.parameters) for i in agent.settings_history]
#             d = agent.user_preference
#             feedbacks = [ convert_bool(i.data) for i in agent.feedback_history]
#             # RxInfer.disable_inference_error_hint!()
#             result = infer(
#                 model = EUM_linearization(u=u, β=0.0001, Λ=d[:Λ], τ=d[:τ], K=length(feedbacks), m_h_0=d[:h0_mean], V_h_0=d[:h0_var], m_theta=d[:θ_mean], V_theta=d[:θ_var]),
#                 data  = (r=feedbacks,),
#                 # meta = delta_meta,
#                 # constraints = no_variational_constraints(),
#                 initialization = init(0.2,1.0),
#                 free_energy = false,  
#                 showprogress = true,)
#             θ_posterior = result.posteriors[:θ]
#             m, v = mean_var(θ_posterior)
#             agent.user_preference[:θ_mean] = m
#             agent.user_preference[:θ_var] = v
#             print("Agent recieves a feedback $(feedback.data) from the HAUser and upadte user_preference.\n")
#         else
#             print("Agent recieves a feedback $(feedback.data) from the HAUser but do not update user_preference because the scanning section not ended.\n")
#         end
#     end
# end

#------------------------------------------------------------------------
# Create the Markov Blanket World --------------------------------------------------------
#------------------------------------------------------------------------


function create_world_basic(;
    audio_file = "rec1.ogg",
    nbands = 17,
    buffer_duration_s = 0.002,
    spl_ref_db = 0,
    spl_power_est = 100,
    )
    if endswith(audio_file, ".wav")
        file = FileIO.load(audio_file)
        sound = SampleBuf(file[1], file[2])
    else
        sound = FileIO.load(audio_file)
        data = convert(Array{Float64,2}, sound.data)
        # Create a new SampleBuf with the converted data
        sound = SampleBuf(data, sound.samplerate)
    end

    world = create_entity(World(sound); is_active = true)

    hearing_aid = create_entity(
        HearingAid(nbands, buffer_duration_s, sound.samplerate, spl_ref_db, spl_power_est),
        is_active = true,
    )
    agent = create_entity(RxAgent{Float64}(); is_active = false)
    user = create_entity(User(); is_active = false) 

    add!(world, hearing_aid)
    add!(hearing_aid, agent)
    add!(hearing_aid, user)

    return world, hearing_aid, user, agent, Int64(sound.samplerate)
end

function run_demo_pnr(;
    nbands::Int64 = 17,
    buffer_duration_s::Float64 = 0.015,
    spl_ref_db::Int64 = 0,
    spl_power_est::Int64 = 100,
    gmindb::Int64 = 12,
    audio_file::String = "./data/bbcnews_traffic_0db.wav",
)
    world, hearing_aid, user, agent, samplerate = create_world_basic(
        audio_file = audio_file,
        nbands = nbands,
        buffer_duration_s = buffer_duration_s,
        spl_ref_db = spl_ref_db,
        spl_power_est = spl_power_est,
    )

    fs = 1 / (buffer_duration_s * 1000)
    pnr = PNR(fs)
    signalstates = SignalStates()

    filt_actor = keep(Any)
    filt_obs = subscribe_to_observations!(user, filt_actor)

    gain_actor = keep(Any)
    gain_obs = subscribe_to_observations!(hearing_aid, gain_actor)

    freqpower_actor = keep(Any)
    power_db_obs = subscribe_to_observations!(agent, freqpower_actor)

    nblocks = div(
        length(world.decorated.sound.data),
        round(Int, 0.001 * world.decorated.samplerate),
    ) # 0.001 (1ms of data that world sends)
    for i = 1:nblocks
        next!(world)
        #Gain calculation
        power_obs_val = last(RxEnvironments.data.(values(freqpower_actor)))
        gains = gain_pnr(power_obs_val, pnr, signalstates, gmindb, nbands)
        signalstates.FFMIN = signalstates.FFMIN / (1 + signalstates.FFMIN)
        update_weights!(hearing_aid.decorated, gains)
    end

    filtered_data = collect(Iterators.flatten(RxEnvironments.data.(values(filt_actor))))
    input_data = world.decorated.sound.data
    if length(filtered_data) > length(input_data)
        filtered_data = filtered_data[1:length(input_data)]
    elseif length(filtered_data) < length(world.decorated.sound.data)
        input_data = input_data[1:length(filtered_data)]
    end
    return filtered_data, input_data, world.decorated.sound.samplerate
end

function pesq_evaluation(gmin::Float64, clean_sound, noisy_audio_file)
    GMINDB = round(Int64, gmin)
    filtered_data, input_data, fs = run_demo_pnr(
        nbands = NBANDS,
        buffer_duration_s = BUFFER_DURATION_S,
        spl_ref_db = SPL_REF_DB,
        spl_power_est = SPL_POWER_EST,
        gmindb = GMINDB,
        audio_file = noisy_audio_file
    )
    # Get the minimum length
    min_len = min(length(clean_sound.data), length(filtered_data)) # Get the minimum length
    # Truncate both signals to the same length
    clean = SampleBuf(clean_sound.data[1:min_len], fs)
    noisy = SampleBuf(filtered_data[1:min_len], fs)
    return Metrics.pesq_score(clean.data,noisy.data,Int(fs))
end

function logit(x::Float64)
    return  log(x/(1-x))
end

function inverse_logit(x::Float64)
    return exp(x)/(1+exp(x))
end

transform = logit
back_transform = inverse_logit

normalise_pesq(x) = x  / 5.0

sample_happiness(pesq_value::Float64, Λ::Float64, std::Float64) = rand(Normal(- sqrt(Λ*(transform(normalise_pesq(pesq_value)) - transform(normalise_pesq(4.4)))^2),std)) 

function sample_feedback(pesq_t::Float64,pesq_0::Float64;Λ=4.0,β=1.0::Float64,τ=0.03::Float64) 
    # @show "psq judgement"
    mean_h_t =  - sqrt(Λ*(transform(normalise_pesq(pesq_t)) - transform(normalise_pesq(4.4)))^2)
    mean_h_0 = - sqrt(Λ*(transform(normalise_pesq(pesq_0)) - transform(normalise_pesq(4.4)))^2.0)
    # Happiness update
    h_t =   rand(Normal(mean_h_t,1.0/10.0)) 
    h_ref =   rand(Normal(mean_h_0,β/10.0)) 

    #Feedback generation
    shrehold1 = normcdf(0.0,1.0, h_t - h_ref -  τ)
    @show shrehold1
    shrehold2 = normcdf(0.0,1.0, h_t - h_ref + τ)
    temp = rand()
    @show temp
    # println("setting computed\n")
    if temp < shrehold1
        return Feedback(true) # Positive feedback
    elseif  temp > shrehold2
        return Feedback(false) # Negative feedback
    else
        return Feedback(nothing) # Neutral feedback
    end 
end

function audio_to_model(gmin::Float64)
    return gmin/20.0
end

function model_to_audio(u::Float64)
    return u*20.0
end
