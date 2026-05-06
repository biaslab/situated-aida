using Random
import Pkg; Pkg.add("FunctionWrappers")
using FunctionWrappers
include("user.jl")

# 
# Function to compute a setting to send to hearing aid from a setting history, a feedback history.
const SettingFunc{T} = FunctionWrappers.FunctionWrapper{Vector{Setting{T}}, Tuple{Vector{Setting{T}}, Vector{Feedback}}}

mutable struct RxAgent{T} 
    user_preference::Dict{Symbol,Any}
    settings_history::Vector{Setting{T}}
    feedback_history::Vector{Feedback} 
    policy::SettingFunc{T} # for generating a planning 
    planning::Vector{Setting{T}}  # for planning future settings
end


RxAgent{T}(user_preference::Dict{Symbol, Any}, policy::SettingFunc{T}) where T = RxAgent{T}(user_preference, Setting{T}[], Feedback[], policy, Setting{T}[])

function random_policy(settings_history::Vector{Setting{Float64}}, feedback_history::Vector{Feedback})
    set = rand()
    return Setting(set)
end

wrapped_random_policy = SettingFunc{Float64}(random_policy)


function RxAgent{Float64}(θ_mean::Float64, θ_var::Float64, Λ::Float64, u_0::Float64,policy::SettingFunc{Float64};indifferance=0.03::Float64)
    dict = Dict(:θ_mean => θ_mean, :θ_var => θ_var, :Λ => Λ, :u_0 => u_0,:indif => indifferance)
    return RxAgent{Float64}(dict, Setting{Float64}[], Feedback[], policy, Setting{Float64}[])
end

function RxAgent{Float64}(θ_mean::Float64, θ_var::Float64, Λ::Float64, m_h_0::Float64, V_h_0::Float64, policy::SettingFunc{Float64};τ=0.03::Float64)
    dict = Dict(:θ_mean => θ_mean, :θ_var => θ_var, :Λ => Λ, :h0_mean => m_h_0, :h0_var => V_h_0, :τ => τ)
    return RxAgent{Float64}(dict, Setting{Float64}[], Feedback[], policy, Setting{Float64}[])
end




