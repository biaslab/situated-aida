# Dependencies managed via Project.toml
using StatsFuns: normpdf
using LinearAlgebra, ExponentialFamilyManifolds, ExponentialFamily, Distributions, Plots,  Manopt, ClosedFormExpectations, Manifolds, Random
using QuadGK

function KL(M::ExponentialFamilyManifolds.NaturalParametersManifold, p::ExponentialFamilyManifolds.ArrayPartition, distrib::Normal)
    ef = convert(ExponentialFamilyDistribution, M, p)
    μ  = mean(ef)
    v  = var(ef)
    # @show v
    energy = mean(ClosedFormExpectation(), Logpdf(distrib), Normal(μ,v))
    out = - ExponentialFamily.entropy(Normal(μ,v)) - energy
    # @show out
    return out
end

function gradKL(M::ExponentialFamilyManifolds.NaturalParametersManifold, p::ExponentialFamilyManifolds.ArrayPartition, distrib::Normal)
    ef = convert(ExponentialFamilyDistribution, M, p)
    μ  = mean(ef)
    σ  = var(ef)
    m  = mean(distrib)
    v  = var(distrib)
    grad1 = (μ - m) / v
    grad2 =  - 0.5 *(1/v - 1/σ)
    return [grad1 , grad2]
end

function grad_to_natural_param(grad::Vector{Float64},λ::ExponentialFamilyManifolds.ArrayPartition) # "grad": gradient in the space of mean parametrisation, "λ": natural param of the distribution point
    if length(λ) != 2
        throw("λ:$λ , dimension mismatch: parameter must be of dimension 2")
    end
    λ1 = λ[1][1]
    λ2 = λ[2][1]
    diff = [-(2*λ2)^(-1) λ1*(2*λ2^2)^(-1) ; λ1*(2*λ2^2)  -(λ1^2)/(2*λ2^3) + 1/(2*λ2^2)]
    # @show diff
    ∇f = transpose(diff) * grad
    return ExponentialFamilyManifolds.ArrayPartition([∇f[1]],[∇f[2]])
end

function ∇g(M::ExponentialFamilyManifolds.NaturalParametersManifold, p::ExponentialFamilyManifolds.ArrayPartition, target::Normal)
    out = gradKL(M,p,target)
    return ExponentialFamilyManifolds.ArrayPartition([out[1]],[out[2]]) 
end

struct expectationParameters end

function KL(M::ExponentialFamilyManifolds.NaturalParametersManifold, p::ExponentialFamilyManifolds.ArrayPartition, f::Function; rng = MersenneTwister(1234))
    ef = convert(ExponentialFamilyDistribution, M, p)
    μ  = mean(ef)
    v  = var(ef)
    # @show μ,v
    integral, err = quadgk(f, -Inf, Inf)
    nb_sample = 1000
     #FIX A SEED, a gradient is too noise: check ExponentialFamilyPRojectionScheme.jl
    data = rand(rng,Normal(μ,sqrt(v)), nb_sample) # sample data from the distribution
    energy = sum(x -> log(f(x)), data)/nb_sample #monte carlo estimation of the expectation
    # @show energy
    return - ExponentialFamily.entropy(Normal(μ,v)) - energy # + log(integral) # KL divergence
end

function derivative(::expectationParameters, p::ExponentialFamilyDistribution)
    μ  = mean(p)
    v  = var(p)
    m1 = x -> (x - μ)/v 
    m2 = x -> ((x-μ)^2/(2*v^3) - 1/(2*v) ) 
    return m1, m2
end 

function gradKL(M::ExponentialFamilyManifolds.NaturalParametersManifold, p::ExponentialFamilyManifolds.ArrayPartition, f::Function,nb_sample=1000; rng = MersenneTwister(1234))
    ef = convert(ExponentialFamilyDistribution, M, p)
    m_h  = mean(ef)
    v_h  = var(ef)
    m1 ,m2 = derivative(expectationParameters(), ef)
    # @show m1(1.1), m2(1.1)

    # Compute the integral over the entire real line
    integral, err = quadgk(f, -Inf, Inf)
    # @show  integral, err

    # Generate a set of data for monte carlo.
    distΔh = Normal(m_h,sqrt(v_h))
    data = rand(rng,distΔh,nb_sample)

    #compute the gradient
#         grad = mapreduce(x -> [
#             (1 + logpdf(Normal(m_h, v_h), x) - log(f(x)) ) * m1(x),
#             -(1 + logpdf(Normal(m_h, v_h), x) - log(f(x))) * m2(x)
#             ], .+, data) ./ nb_sample
#     return grad
    grad = mapreduce(x -> [
            (1 + logpdf(Normal(m_h, sqrt(v_h)), x) - log(f(x)) + log(integral)) * m1(x),
            (1 + logpdf(Normal(m_h, sqrt(v_h)), x) - log(f(x))+ log(integral)) * m2(x)
            ], .+, data) ./ nb_sample
    return grad
end

#Check KL converge, decrease.
#Implement Pierce and Bonnet Theorem for Normal distribution and Dirichlet distribution.

function ∇g(M::ExponentialFamilyManifolds.NaturalParametersManifold, p::ExponentialFamilyManifolds.ArrayPartition, f::Function,nb_sample=1000)
    out = gradKL(M,p,f,nb_sample)
    return ExponentialFamilyManifolds.ArrayPartition([out[1]],[out[2]]) 
end


function backard_message(Λ, u_0,u_t,m_h,v_h, t,nb_sample=100; rng = MersenneTwister(1234))

    f = θ -> Λ*(θ-transform(u_0))^2- Λ*(θ-transform(u_t))^2
    # Generate a set of data from the message we want to estimate.
    distΔh = Normal(m_h,sqrt(v_h))
    data = rand(rng,distΔh,nb_sample)
    expectF = θ ->  sum(map(y-> normpdf(f(θ),t,y),data))/nb_sample 

    return expectF
end

# logit, inverse_logit, transform, back_transform are defined in src/common.jl

function forward_message(Λ::Float64, u_0::Float64,u_t::Float64, m_θ::Float64, v_θ::Float64, t::Float64,nb_sample=100; rng = MersenneTwister(1234))

    f = θ -> Λ*(θ-transform(u_0))^2 - Λ*(θ-transform(u_t))^2

    # Generate a set of data to estimate message by monte-carlo
    distθ = Normal(m_θ,sqrt(v_θ))
    data = rand(rng,distθ,nb_sample)
    # Monte Carlo estimnator of μ->(out)
    expectF = out ->  sum(map(θ-> normpdf(f(θ),sqrt(t),out),data))/nb_sample 

    return expectF
end

function projectionScheme(M::ExponentialFamilyManifolds.NaturalParametersManifold, p::ExponentialFamilyManifolds.ArrayPartition, forward_message::Function, backward_message::Function; step_size=0.1, max_iter=300)
    f = x -> backward_message(x) * forward_message(x)
    n = gradient_descent(M, (M,p) -> KL(M,p,f), (M,p) -> ∇g(M,p,f), p;
    # stepsize = ArmijoLinesearch(),
    stepsize = ConstantLength(step_size),
    # retraction_method = ProjectionRetraction(),
    debug=[:Iteration,(:Change, "|Δx|: %1.9f |"),
        (:Cost, " KL(x): %1.11f | "), "\n", :Stop, 20],
    stopping_criterion = StopWhenGradientNormLess(1e-9) | StopAfterIteration(max_iter),
    )
    return convert(ExponentialFamilyDistribution, M, n )
end