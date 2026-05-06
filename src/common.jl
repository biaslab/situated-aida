# Common type definitions and utilities shared across experiment entry points.
# This file is included by both environment/environment.jl and sound_processing/world.jl.

using Distributions
using Random
using StatsFuns: normcdf, normpdf
using FunctionWrappers

#------------------------------------------------------------------------
# Core data types
#------------------------------------------------------------------------

struct Feedback
    data::Union{Bool,Nothing}
end

struct Setting{T}
    parameters::T
end

convert_bool(x::Union{Bool, Nothing}) = x === nothing ? 0.0 : x ? 1.0 : -1.0

#------------------------------------------------------------------------
# Transforms (logit / inverse-logit)
#------------------------------------------------------------------------

function logit(x::Float64)
    return log(x / (1 - x))
end

function inverse_logit(x::Float64)
    return exp(x) / (1 + exp(x))
end

transform = logit
back_transform = inverse_logit

#------------------------------------------------------------------------
# Agent type and policy
#------------------------------------------------------------------------

# Function type for computing feedback from a setting
const FeedbackFunc{T} = FunctionWrappers.FunctionWrapper{Feedback, Tuple{Setting{T}, Float64}}

# Function type for computing a setting from history
const SettingFunc{T} = FunctionWrappers.FunctionWrapper{Vector{Setting{T}}, Tuple{Vector{Setting{T}}, Vector{Feedback}}}

mutable struct RxAgent{T}
    user_preference::Dict{Symbol,Any}
    settings_history::Vector{Setting{T}}
    feedback_history::Vector{Feedback}
    policy::SettingFunc{T}
    planning::Vector{Setting{T}}
end

RxAgent{T}(user_preference::Dict{Symbol, Any}, policy::SettingFunc{T}) where T = RxAgent{T}(user_preference, Setting{T}[], Feedback[], policy, Setting{T}[])

function random_policy(settings_history::Vector{Setting{Float64}}, feedback_history::Vector{Feedback})
    set = rand()
    return Setting(set)
end

wrapped_random_policy = SettingFunc{Float64}(random_policy)

function RxAgent{Float64}(θ_mean::Float64, θ_var::Float64, Λ::Float64, u_0::Float64, policy::SettingFunc{Float64}; indifferance=0.03::Float64)
    dict = Dict(:θ_mean => θ_mean, :θ_var => θ_var, :Λ => Λ, :u_0 => u_0, :indif => indifferance)
    return RxAgent{Float64}(dict, Setting{Float64}[], Feedback[], policy, Setting{Float64}[])
end

function RxAgent{Float64}(θ_mean::Float64, θ_var::Float64, Λ::Float64, m_h_0::Float64, V_h_0::Float64, policy::SettingFunc{Float64}; τ=0.03::Float64)
    dict = Dict(:θ_mean => θ_mean, :θ_var => θ_var, :Λ => Λ, :h0_mean => m_h_0, :h0_var => V_h_0, :τ => τ)
    return RxAgent{Float64}(dict, Setting{Float64}[], Feedback[], policy, Setting{Float64}[])
end
