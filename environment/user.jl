#Implementation of a user model for updating its happiness and comnputuing its feedback in a hearing aid context
using Distributions
using Random
using StatsFuns: normcdf, normpdf 
import Pkg; Pkg.add("FunctionWrappers")
using FunctionWrappers


struct Feedback 
    data::Union{Bool,Nothing}
end

struct Setting{T}
    parameters::T
end

# Function to compute feedback based on the user and a setting.
const FeedbackFunc{T} = FunctionWrappers.FunctionWrapper{Feedback, Tuple{Setting{T},Float64}} 

struct HAUser{T} 
    compute_feedback::FeedbackFunc{T}
    memory_state::Dict{Symbol,Any}
end



easyUserModel = (setting::Setting{Float64}) -> Feedback(true)

function perfectUserModel(θ, Λ;judgement_insertitude=0.05::Float64,indifferance=0.03::Float64)
    # This function simulates a perfect user model that gives the feedback based on the user's model with fix parameters and the current setting.
    compute_feedback(ut::Float64,u0::Float64) = begin
        u_0 = transform(u0)
        θ = transform(θ)
        mean_h_ref = - sqrt(Λ*(u_0 - θ)^2)
        h_ref =  rand(Normal(mean_h_ref,judgement_insertitude))
        ut = transform(ut)
        # Happiness update
        mean_h_t =  -  sqrt(Λ*(ut - θ)^2)
        h_t =   rand(Normal(mean_h_t,judgement_insertitude)) 

        #Feedback generation
        shrehold1 = normcdf(0.0,1.0, h_t - h_ref -  indifferance)
        shrehold2 = normcdf(0.0,1.0, h_t - h_ref + indifferance)
        temp = rand()
        println("setting computed\n")
        if temp < shrehold1
            return Feedback(true) # Positive feedback
        elseif  temp > shrehold2
            return Feedback(false) # Negative feedback
        else
            return Feedback(nothing) # Neutral feedback
        end 
    end
    return (setting::Setting,) -> compute_feedback(back_transform(setting.parameters))
end

function perfectUserModel(θ::Float64, Λ::Float64, u0::Float64;τ=0.03::Float64)
    # This function simulates a perfect user model that gives the feedback based on the user's model with fix parameters and the current setting.
    u_0 = transform(u0)
    θ = transform(θ)
    compute_feedback(ut::Float64,h_ref::Float64) = begin
        ut = transform(ut)
        # Happiness update
        mean_h_t =  -  sqrt(Λ*(ut - θ)^2)
        h_t =   rand(Normal(mean_h_t,1.0)) 

        #Feedback generation
        shrehold1 = normcdf(0.0,1.0, h_t - h_ref -  τ)
        shrehold2 = normcdf(0.0,1.0, h_t - h_ref + τ)
        temp = rand()
        println("setting computed\n")
        if temp < shrehold1
            return Feedback(true) # Positive feedback
        elseif  temp > shrehold2
            return Feedback(false) # Negative feedback
        else
            return Feedback(nothing) # Neutral feedback
        end 
    end
    return (setting::Setting,h_ref::Float64) -> compute_feedback(back_transform(setting.parameters),h_ref)
end
