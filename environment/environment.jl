import Pkg; Pkg.add("RxEnvironments")
import Pkg; Pkg.add("FunctionWrappers")
import Pkg; Pkg.add("Distributions")
import Pkg; Pkg.add("DataStructures")
import Pkg; Pkg.add("FileIO")
import Pkg; Pkg.add("StatsFuns")
import Pkg; Pkg.add("Plots")
import Pkg; Pkg.add("RxInfer")
import Pkg; Pkg.add("Random")
import Pkg; Pkg.add("StatsBase")
Pkg.add("StableRNGs")
Pkg.add("LinearAlgebra")
Pkg.add("BenchmarkTools")
using DataStructures
using Distributions
using RxEnvironments
using FileIO
include("user.jl")
include("agent.jl")
include("../model/happiness_tracking.jl")


convert_bool(x::Union{Bool, Nothing}) = x === nothing ? 0.0 : x ? 1.0 : -1.0


# Update --------------------------------------------------------
RxEnvironments.update!(user::HAUser{T}) where T = nothing
RxEnvironments.update!(user::HAUser{Float64}) = nothing

RxEnvironments.update!(agent::RxAgent{T}, feedback::Feedback) where T = nothing
RxEnvironments.update!(agent::RxAgent{T}) where T = nothing

# Emits --------------------------------------------------------(non reactive inforcement)
# function RxEnvironments.emits(::HAUser, agent::Agent, any) 
#     if isempty(agent.policy(agent.settings_history, agent.feedback_history))
#         return false
#     else
#         return true
#     end
# end

RxEnvironments.emits(::HAUser{T}, ::RxAgent{T}) where T = true
RxEnvironments.emits(::RxAgent{T},::HAUser{T}) where T= true
# What ot send --------------------------------------------------------(observations)

# function RxEnvironments.what_to_send(user::HAUser{T}, agent::Agent{T}) where T
#     # print("agent set a new setting for hearing aid and HAUser listen.\n ")
#     # return agent.policy(agent.settings_history, agent.feedback_history)[1]
#     setting = Setting{Float64}(0.1)
#     push!(agent.settings_history, setting)
#     return setting
# end

function RxEnvironments.what_to_send(agent::RxAgent{T}, user::HAUser{T}, setting::Setting{T}) where T
    # print( "HAUser send a new feedback to agent\n")
    user.memory_state[:h_ref] = rand(Normal(user.memory_state[:h_ref],user.memory_state[:β]))
    return user.compute_feedback(setting,user.memory_state[:h_ref])
end




# Receive --------------------------------------------------------(actions)
# function RxEnvironments.receive!(agent::RxAgent{T}, user::HAUser{T},feedback::Feedback) where T
#     if !isempty(agent.user_preference)
#         push!(agent.feedback_history,feedback)
#         if isempty(agent.planning)
#             # u = last(agent.settings_history).parameters
#             u = [ transform(i.parameters) for i in agent.settings_history]
#             d = agent.user_preference
#             feedbacks = [ convert_bool(i.data) for i in agent.feedback_history]
#             # RxInfer.disable_inference_error_hint!()
#             result = infer(
#                 model =  EUM_pairwise_comparison_linearization_v2(u0=transform(d[:u_0]), u=u, drift_var=0.0001,Λ_prior=Normal(d[:Λ],0.1),θ_prior_mean = d[:θ_mean],θ_prior_var = d[:θ_var],indifferance=d[:indif]),
#                 data = (feedbacks=feedbacks,),
#                 meta = delta_meta,
#                 constraints = no_variational_constraints(),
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

function RxEnvironments.receive!(agent::RxAgent{T}, user::HAUser{T},feedback::Feedback) where T
    if !isempty(agent.user_preference)
        push!(agent.feedback_history,feedback)
        if isempty(agent.planning)
            # u = last(agent.settings_history).parameters
            u = [ transform(i.parameters) for i in agent.settings_history]
            d = agent.user_preference
            feedbacks = [ convert_bool(i.data) for i in agent.feedback_history]
            # RxInfer.disable_inference_error_hint!()
            result = infer(
                model =  EUM_linearization(u=u, β=user.memory_state[:β], Λ=d[:Λ], τ=d[:τ], K=length(feedbacks), m_h_0=d[:h0_mean], V_h_0=d[:h0_var], m_theta=d[:θ_mean], V_theta=d[:θ_var]),
                data = (r=feedbacks,),
                # meta = delta_meta,
                # constraints = no_variational_constraints(),
                initialization = init(0.2,1.0),
                free_energy = false,  
                showprogress = true,)
            θ_posterior = result.posteriors[:θ]
            m, v = mean_var(θ_posterior)
            agent.user_preference[:θ_mean] = m
            agent.user_preference[:θ_var] = v
            print("Agent recieves a feedback $(feedback.data) from the HAUser and upadte user_preference.\n")
        else
            print("Agent recieves a feedback $(feedback.data) from the HAUser but do not update user_preference because the scanning section not ended.\n")
        end
    end
end

function RxEnvironments.receive!(user::HAUser{T},agent::RxAgent{T},setting::Setting{T}) where T
    # compute_feedback!(HAUser, setting)
    print("HAUser recieves a setting from the agent and update its judgement.\n")
end








