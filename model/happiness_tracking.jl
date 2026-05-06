# import Pkg; Pkg.add("RxInfer")
# import Pkg; Pkg.add("Distributions")
# import Pkg; Pkg.add("Random")
# import Pkg; Pkg.add("Plots")
# import Pkg; Pkg.add("BenchmarkTools")
# import Pkg; Pkg.add("Parameters")
# import Pkg; Pkg.add("DomainSets")
# import Pkg; Pkg.add("StatsFuns")        
# import Pkg; Pkg.add("StableRNGs")

using StableRNGs, Random, Plots, Distributions
using RxInfer, Distributions, Random, Plots, BenchmarkTools, Parameters,DomainSets
using StatsFuns: normcdf, normpdf

include("../nodes/extended_probit.jl")
include("../nodes/projection_scheme.jl")


# device setting: u_k in R (constrained to [0,1] by the simulation)
# user parameter: θ in R (constrained to [0,1] by the simulation)
# comparison precision: Λ positive definite
# user and reference state: h and h_prime in R
# user responses: r_k in {-1,0,1}
# reference model transition variance: β > 0
# indifference threshold: τ > 0

# EUM with local linearization 

coneObjective(Λ, u_k) = θ -> -sqrt((θ - u_k)'* Λ *(θ - u_k)) # Objective function for pairwise comparison

# Message initialisation (needed because variational message passing) #
@initialization function init(θ_prior_mean::Float64,θ_prior_var::Float64)
    # Initialize the marginal for the variables
    # q(Δh) = NormalMeanVariance(0,10)
    q(θ) = NormalMeanVariance(θ_prior_mean,θ_prior_var)
    # Initialize the message for the variable θ
    μ(θ) = NormalMeanVariance(θ_prior_mean,θ_prior_var)
end

@model function EUM_linearization(r, u, β, Λ, τ, K, m_h_0, V_h_0, m_theta, V_theta)
    θ ~ Normal(mean=m_theta, var=V_theta)
    
    h_prime_prev ~ Normal(mean=m_h_0, var=V_h_0)
    for k in 1:K
        h_m[k]     ~ coneObjective(Λ, u[k])(θ) where {
                        meta = DeltaMeta(method = Linearization())}
        h[k]       ~ Normal(mean=h_m[k], var=1.0)
        h_prime[k] ~ Normal(mean=h_prime_prev, var= β)
        Δh[k]      ~ h[k] - h_prime[k]
        r[k]       ~ ExtendedProbit(Δh[k], τ) where { 
            dependencies = RequireMessageFunctionalDependencies(in = NormalMeanVariance(-1.0, 1.0))}
        h_prime_prev = h_prime[k]
    end
end

coneObjectivePlanning(Λ) = (θ,u_k) -> -sqrt((θ - u_k)'* Λ *(θ - u_k)) # Objective function for pairwise comparison

## Method with projection in the future by choosing the observation 

# Ref: Simulating active inference processes by message passing (https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2019.00020/full)

@model function EUM_planning_linearization(r, action_prior, β, Λ, τ, m_h_0, V_h_0, m_theta, V_theta, horizon)
    θ ~ Normal(mean=m_theta, var=V_theta)
    h_prime_prev ~ Normal(mean=m_h_0, var=V_h_0)
    for k in 1:horizon
        u[k] ~ Normal(mean=action_prior, var=1.0) # prior on the setting
        h_m[k]     ~ coneObjectivePlanning(Λ)(θ,u[k]) where {
            meta = DeltaMeta(method = Linearization())}
        h[k]       ~ Normal(mean=h_m[k], var=1.0)
        h_prime[k] ~ Normal(mean=h_prime_prev, var= β)
        Δh[k]      ~ h[k] - h_prime[k]
        r[k]       ~ ExtendedProbit(Δh[k], τ) where { 
            dependencies = RequireMessageFunctionalDependencies(in = NormalMeanVariance(-1.0, 1.0))}
        h_prime_prev = h_prime[k]
    end   
end