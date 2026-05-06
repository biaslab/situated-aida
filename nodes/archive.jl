using LinearAlgebra, RxInfer, Distributions, Random, Plots, BenchmarkTools, Parameters,DomainSets
using StatsFuns: normcdf, normpdf , normlogpdf
# import Pkg; Pkg.add("AdvancedMH"); Pkg.add("MCMCChains"); Pkg.add("AdaptiveMCMC") 
using MCMCChains
using LinearAlgebra, Distributions
using AdaptiveMCMC
using Statistics
using Plots
include("projection_scheme.jl")



#-----------------------------------------------------------------------------------------------------------------------------------------
## When meassges are passes on the reference happiness h^\prime_k and the current happiness h_k simunateously thourgh Δh = h^\prime_k - h_k


struct pairwiseComp  end

@node pairwiseComp Stochastic [out, ut, u0, θ, Λ, memoryDecay]

#variational message q(Δh)q(...): forward message
@rule pairwiseComp(:out, Marginalisation) (q_ut::PointMass,q_u0::PointMass,q_θ::UnivariateGaussianDistributionsFamily,q_Λ::PointMass,q_memoryDecay::PointMass) = begin
    u0 = mean(q_u0)
    ut = mean(q_ut)
    mean_θ, var_θ = mean_cov(q_θ)
    mean_memoryDecay = mean(q_memoryDecay)
    Λ = mean(q_Λ)
    mean_out = dot(u0-mean_θ,Λ*(u0-mean_θ))- dot(ut-mean_θ,Λ*(ut-mean_θ))
    var_out = mean_memoryDecay
    println( "forward message for happiness with θprior~Normal($mean_θ,$var_θ) is Normal($mean_out,$var_out)")
    return NormalMeanVariance(mean_out,var_out)
end

#variational message q(Δh)q(...): forward message
@rule pairwiseComp(:out, Marginalisation) (q_ut::PointMass,q_u0::PointMass,q_θ::MultivariateGaussianDistributionsFamily,q_Λ::PointMass,q_memoryDecay::PointMass) = begin
    u0 = mean(q_u0)
    ut = mean(q_ut)
    mean_θ = mean(q_θ)
    mean_memoryDecay = mean(q_memoryDecay)
    Λ = Diagonal(mean(q_Λ))
    mean_out = dot(u0-mean_θ,Λ*(u0-mean_θ))- dot(ut-mean_θ,Λ*(ut-mean_θ))
    var_out = mean_memoryDecay
    println( "forward message for happiness with θprior~Normal($mean_θ,) is Normal($mean_out,$var_out)")
    return NormalMeanVariance(mean_out,var_out)
end

#Variational Message Passing with mean field constraint: backward message 
@rule pairwiseComp(:θ, Marginalisation) (q_out::UnivariateGaussianDistributionsFamily,q_ut::PointMass,q_u0::PointMass, q_Λ::PointMass,q_memoryDecay::PointMass) = begin
    u0 = mean(q_u0)
    ut = mean(q_ut)
    mean_out,var_out = mean_var(q_out)
    mean_memoryDecay = mean(q_memoryDecay)
    # Λ = Diagonal(mean(q_Λ))
    Λ = mean(q_Λ)
    if length(Λ) == 1
        μ = mean_out * Λ * (u0 -ut)
        p = (2/mean_memoryDecay) * Λ^2 * (u0 -ut)^2
        println("For an happiness backward message N($mean_out,$var_out) and Λ Marginal PointMass($Λ) the backward θ message is NormalWeightedMeanPrecision($μ,$p)")
        return(NormalWeightedMeanPrecision(μ,p))
    else
        throw("dimension mismatch for vairable Λ:$q_Λ")
    end
end

#Expectation propagation: forward message 
@rule pairwiseComp(:out, Marginalisation) (m_out::UnivariateGaussianDistributionsFamily, m_θ::UnivariateGaussianDistributionsFamily, q_ut::PointMass,q_u0::PointMass,q_Λ::PointMass,q_memoryDecay::PointMass) = begin
    u0 = mean(q_u0)
    ut = mean(q_ut)
    mean_out, var_out = mean_var(m_out)
    mean_θ, var_θ    = mean_var(m_θ)
    mean_memoryDecay = mean(q_memoryDecay)
    Λ = mean(q_Λ)
    mean_marginal, var_marginal = metroHasting2(Λ, u0,ut,mean_out,var_out, mean_θ, 10.0*var_θ, mean_memoryDecay)
    println("Δh marginal mean: $mean_marginal, variance: $var_marginal")
    message_var = (var_marginal^(-1) - var_out^(-1))^(-1)
    message_mean = message_var * (mean_marginal * var_marginal^(-1) - mean_out * var_out^(-1))
    if message_var < 0
        throw("Error: negative variance")
        # message_var  = (var_marginal + var_θ)/2
        # message_mean = message_var^(-1) * (mean_marginal * (message_var + var_θ ) - mean_θ * var_θ)
    end
    println( "forward message for Δh with μ(θ) = Normal($mean_θ,$var_θ) and μ<-(Δh) = Normal($mean_out,$var_out) is Normal($message_mean,$message_var)")
    return NormalMeanVariance(message_mean,message_var)
end


#Expectation Propagation with moments compute using Metropolis Hasting: backward message
@rule pairwiseComp(:θ, Marginalisation) (m_out::UnivariateGaussianDistributionsFamily, m_θ::UnivariateGaussianDistributionsFamily ,q_ut::PointMass,q_u0::PointMass, q_Λ::PointMass,q_memoryDecay::PointMass) = begin
    u0 = mean(q_u0)
    ut = mean(q_ut)
    mean_θ, var_θ = mean_var(m_θ)
    mean_out,var_out = mean_var(m_out)
    mean_memoryDecay = mean(q_memoryDecay)
    # Λ = Diagonal(mean(q_Λ))
    Λ = mean(q_Λ)
    mean_marginal, var_marginal = metroHasting3(Λ, u0,ut,mean_out,10.0*var_out, mean_θ, var_θ, mean_memoryDecay)
    println("θ marginal mean: $mean_marginal, variance: $var_marginal")
    message_var = (var_marginal^(-1) - var_θ^(-1))^(-1)
    message_mean = message_var * (mean_marginal * var_marginal^(-1) - mean_θ * var_θ^(-1))
    if message_var < 0
        message_var  = (var_marginal + var_θ)/2
        message_mean = message_var^(-1) * (mean_marginal * (message_var + var_θ ) - mean_θ * var_θ)
    end
    
    println("For an happiness backward message N($mean_out,$var_out) and forward θ message N($mean_θ,$var_θ) the backward θ message is N($message_mean,$message_var )")
    return NormalMeanVariance(message_mean,message_var)
end



# @rule pairwiseComp(:θ, Marginalisation)  (m_out::UnivariateGaussianDistributionsFamily,q_ut::PointMass,q_u0::PointMass, q_θ::UnivariateGaussianDistributionsFamily, q_Λ::PointMass,q_memoryDecay::PointMass) = @call_rule pairwiseComp(:θ, Marginalisation) (
#     m_out=m_out, q_ut=q_ut, q_u0=q_u0, q_Λ=q_Λ, q_memoryDecay=q_memoryDecay)




@rule pairwiseComp(:θ, Marginalisation) (m_θ::MultivariateGaussianDistributionsFamily ,q_out::UnivariateGaussianDistributionsFamily,q_ut::PointMass,q_u0::PointMass, q_Λ::PointMass,q_memoryDecay::PointMass) = begin
    u0 = mean(q_u0)
    ut = mean(q_ut)
    mean_θ, var_θ = mean_var(m_θ)
    mean_out,var_out = mean_var(q_out)
    mean_memoryDecay = mean(q_memoryDecay)
    Λ = Diagonal(mean(q_Λ))
    mean_marginal, var_marginal = metroHasting4(Λ, u0,ut,mean_out,10.0*var_out, mean_θ, var_θ, mean_memoryDecay)
    println("θ marginal mean: $mean_marginal, variance: $var_marginal")
    message_var = (var_marginal^(-1) - var_θ^(-1))^(-1)
    message_mean = message_var^(-1) * (mean_marginal * (message_var + var_θ ) - mean_θ * var_θ)
    if message_var < 0
        message_var  = (var_marginal + var_θ)/2
        message_mean = message_var^(-1) * (mean_marginal * (message_var + var_θ ) - mean_θ * var_θ)
    end
    
    println("For an happiness backward message N($mean_out,$var_out) and forward θ message N($mean_θ,$var_θ) the backward θ message is N($message_mean,$message_var )")
    return NormalMeanVariance(message_mean,message_var)
end
    
    
    
@rule pairwiseComp(:θ, Marginalisation)  (m_out::UnivariateGaussianDistributionsFamily,q_ut::PointMass,q_u0::PointMass, q_θ::MultivariateGaussianDistributionsFamily, q_Λ::PointMass,q_memoryDecay::PointMass) = @call_rule pairwiseComp(:θ, Marginalisation) (
    m_out=m_out, q_ut=q_ut, q_u0=q_u0, q_Λ=q_Λ, q_memoryDecay=q_memoryDecay)

#Normal Family Projection approach
struct MetaProjection end

@rule pairwiseComp(:θ, Marginalisation) (m_out::UnivariateGaussianDistributionsFamily, m_θ::MultivariateGaussianDistributionsFamily, q_ut::PointMass,q_u0::PointMass, q_Λ::PointMass,q_memoryDecay::PointMass, meta::MetaProjection) = begin
    @show "MetaProjection backward message for θ"
    u0 = mean(q_u0)
    ut = mean(q_ut)
    mean_out, var_out = mean_var(m_out)
    mean_θ, var_θ    = mean_var(m_θ)
    mean_memoryDecay = mean(q_memoryDecay)
    Λ = mean(q_Λ)
    #backward belief propagation message for θ compute by Monte Carlo 
    @show Λ, u0, ut, mean_out, var_out, mean_memoryDecay
    back_m = backard_message(Λ,u0,ut,mean_out,var_out, mean_memoryDecay,10000)
    #forward message of θ 
    @show mean_θ, var_θ
    forward_m = x -> pdf(Normal(mean_θ,var_θ),x) 
    #Manifolds
    M = ExponentialFamilyManifolds.get_natural_manifold(NormalMeanVariance, ())
    # create an inital point in M (manifold) for gradient descent
    λ = getnaturalparameters(convert(ExponentialFamilyDistribution, Normal(mean_θ,var_θ)))
    x_0 = ExponentialFamilyManifolds.partition_point(M,λ)
    #gradient descent
    out = projectionScheme(M, x_0, forward_m, back_m; step_size=0.1)
    @show out 
    return out    
end

@rule pairwiseComp(:out, Marginalisation) (m_out::UnivariateGaussianDistributionsFamily, m_θ::UnivariateGaussianDistributionsFamily, q_ut::PointMass,q_u0::PointMass,q_Λ::PointMass,q_memoryDecay::PointMass, meta::MetaProjection) = begin
    @show "MetaProjection forward message for θ"
    u0 = mean(q_u0)
    ut = mean(q_ut)
    mean_out, var_out = mean_var(m_out)
    mean_θ, var_θ    = mean_var(m_θ)
    mean_memoryDecay = mean(q_memoryDecay)
    Λ = mean(q_Λ)
    #forward belief propagation message for θ compute by Monte Carlo 
    @show Λ, u0, ut, mean_θ, var_θ, mean_memoryDecay
    forward_m = forward_message(Λ, u0,ut,mean_θ,var_θ, mean_memoryDecay,10000)
    #backward message of out (happiness)
    @show mean_out, var_out
    back_m = x -> pdf(Normal(mean_out,var_out),x) 
    #Manifolds
    M = ExponentialFamilyManifolds.get_natural_manifold(NormalMeanVariance, ())
    # create an inital point in M (manifold) for gradient descent
    λ = getnaturalparameters(convert(ExponentialFamilyDistribution, Normal(mean_out,var_out)))
    x_0 = ExponentialFamilyManifolds.partition_point(M,λ)
    #gradient descent
    out = projectionScheme(M, x_0, forward_m, back_m; step_size=0.1) 
    @show out 
    return out   
end


 #-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
## When meassges are passes on the reference happiness h^\prime_k and the current happiness h_k separetely

struct absoluteComp  end

@node absoluteComp Stochastic [out, u, θ, Λ, memoryDecay]

@rule absoluteComp(:out, Marginalisation) (q_u::PointMass, q_θ::UnivariateGaussianDistributionsFamily,q_Λ::PointMass,q_memoryDecay::PointMass) = begin
    u = mean(q_u)
    mean_θ, var_θ = mean_cov(q_θ)
    mean_memoryDecay = mean(q_memoryDecay)
    Λ = mean(q_Λ)
    mean_out = - sqrt(dot(u-mean_θ,Λ*(u-mean_θ)))
    var_out = mean_memoryDecay
    println( "forward message for happiness with θprior~Normal($mean_θ,$var_θ) is Normal($mean_out,$var_out)")
    return NormalMeanVariance(mean_out,var_out)
end


#Expectation Propagation with moments compute using Metropolis Hasting
@rule absoluteComp(:θ, Marginalisation) (m_θ::UnivariateGaussianDistributionsFamily ,q_out::UnivariateGaussianDistributionsFamily,q_u::PointMass, q_Λ::PointMass,q_memoryDecay::PointMass) = begin
    u = mean(q_u)
    mean_θ, var_θ = mean_var(m_θ)
    mean_out,var_out = mean_var(q_out)
    mean_memoryDecay = mean(q_memoryDecay)
    Λ = mean(q_Λ)
    mean_marginal, var_marginal = metroHasting(Λ, u, mean_out, 100.0*var_out, mean_θ, var_θ, mean_memoryDecay,100000,10000)
    println("θ marginal mean: $mean_marginal, variance: $var_marginal")
    message_var = (var_marginal^(-1) - var_θ^(-1))^(-1)
    message_mean = message_var^(-1) * (mean_marginal * (message_var + var_θ ) - mean_θ * var_θ)
    if message_var < 0
        throw("Error: negative variance")
        # message_var  = (var_marginal + var_θ)/2
        # message_mean = message_var^(-1) * (mean_marginal * (message_var + var_θ ) - mean_θ * var_θ)
    end
    
    println("For an happiness backward message N($mean_out,$var_out) and forward θ message N($mean_θ,$var_θ) the backward θ message is N($message_mean,$message_var )")
    return NormalMeanVariance(message_mean,message_var)
end


#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#Metro Hasting 


function metroHasting(Λ::Float64, u::Float64, m_h::Float64, v_h::Float64, m_θ::Float64, v_θ::Float64, t::Float64, nb_sample=100000, iterations=10000)
    f = θ -> - sqrt(Λ*(θ-u)^2)
    # Generate a set of data from the posterior we want to estimate.
    distΔh = Normal(m_h,v_h)
    # nb_sample = 100000
    data = rand(distΔh,nb_sample)
    # expectF = θ ->  -200 < θ < 100 ? sum(map(y-> normpdf(f(θ),t,y),data))/nb_sample : 0
    expectF = θ -> sum(map(y-> normpdf(f(θ),t,y),data))/nb_sample

    # Define a function which returns log-density values:
    log_p(x) = logpdf(Normal(m_θ,v_θ),x[1]) + log(expectF(x[1]))

    # Run 10k iterations of the Adaptive Metropolis:
    out = adaptive_rwm([0.0], log_p, iterations; algorithm=:am,progress=true)
    meanEstimator = sum(out.X)/length(out.X)
    varEstimator = sum((out.X .- meanEstimator).^2)/length(out.X)
    return meanEstimator,varEstimator
end


function metroHasting1(u_0::Float64,u_t::Float64,m_h::Float64,v_h::Float64, m_θ::Float64, v_θ::Float64, t::Float64,nb_sample=100000,iterations=10000)
    f = θ -> sqrt((θ-u_0)^2)- sqrt((θ-u_t)^2)
    # Generate a set of data from the posterior we want to estimate.
    distθ = Normal(m_θ,v_θ)
    # nb_sample = 100000
    data = rand(distθ,nb_sample)
    expectF = Δh ->  -100 < Δh < 10 ? sum(map(y-> normpdf(f(y),t,Δh),data))/nb_sample : 0

    # Define a function which returns log-density values:
    log_p(x) = logpdf(Normal(m_h,v_h),x[1]) + log(expectF(x[1]))

    # Run 10k iterations of the Adaptive Metropolis:
    out = adaptive_rwm([0.0], log_p, iterations; algorithm=:am,progress=true)
    meanEstimator = sum(out.X)/length(out.X)
    varEstimator = sum((out.X .- meanEstimator).^2)/length(out.X)
    return meanEstimator,varEstimator
end

function metroHasting2(Λ::Float64, u_0::Float64,u_t::Float64,m_h::Float64,v_h::Float64, m_θ::Float64, v_θ::Float64, t::Float64,nb_sample=100000,iterations=10000)

    f = θ -> sqrt(Λ*(θ-u_0)^2)- sqrt(Λ*(θ-u_t)^2)

    # Generate a set of data to estimate message by monte-carlo
    distθ = Normal(m_θ,v_θ)
    data = rand(distθ,nb_sample)
    # Monte Carlo estimnator of μ->(out)
    expectF = out ->  sum(map(θ-> normpdf(f(θ),t,out),data))/nb_sample 

    # Define a function which returns log-density values of q(out) = μ->(out) * μ<-(out) :
    log_p(x) = logpdf(Normal(m_h,v_h),x[1]) + log(expectF(x[1]))

    # Run 10k iterations of the Adaptive Metropolis:
    out = adaptive_rwm([0.0], log_p, iterations; algorithm=:am,progress=true)
    # MCMC estimator of (mean,var) of the normalised q(out)
    meanEstimator = sum(out.X)/length(out.X)
    varEstimator = sum((out.X .- meanEstimator).^2)/length(out.X)
    return meanEstimator,varEstimator
end

function metroHasting3(Λ::Float64, u_0::Float64,u_t::Float64,m_h::Float64,v_h::Float64, m_θ::Float64, v_θ::Float64, t::Float64,nb_sample=100000,iterations=10000)
    f = θ -> sqrt(Λ*(θ-u_0)^2)- sqrt(Λ*(θ-u_t)^2)
    # Generate a set of data from the posterior we want to estimate.
    distΔh = Normal(m_h,v_h)
    # nb_sample = 100000
    data = rand(distΔh,nb_sample)
    expectF = θ ->  sum(map(y-> normpdf(f(θ),t,y),data))/nb_sample 


    # Define a function which returns log-density values:
    log_p(x) = logpdf(Normal(m_θ,v_θ),x[1]) + log(expectF(x[1]))

    # Plot log_p from -10 to 10
    xs = -10.0:0.1:10.0
    ys = [log_p([x]) for x in xs]
    y2 = [logpdf(Normal(m_θ,v_θ),x) for x in xs]
    plot(xs, ys, xlabel="x", ylabel="logdensity", label="log_p", title="Log Message Density", legend=false)
    plot!(xs,y2, label="logpdf of θ")
    numberSave = Int(trunc(u_t*1000000000))
    savefig("log_p_plot_$numberSave.png")
    

    # Run 10k iterations of the Adaptive Metropolis:
    out = adaptive_rwm([0.0], log_p, iterations; algorithm=:am,progress=true)
    meanEstimator = sum(out.X)/length(out.X)
    varEstimator = sum((out.X .- meanEstimator).^2)/length(out.X)
    return meanEstimator,varEstimator
end
# x,y,a,b = metroHasting3(0.5,0.1,-1.023,10.0, 0.2, 10.0, 0.01,1000000,10000)
# plot(x, y)
# c,d = metroHasting3(u_0::Float64,u_t::Float64,m_h::Float64,v_h::Float64, m_θ::Float64, v_θ::Float64, t::Float64,nb_sample=100000,iterations=10000)


# using Plots

# function metroHasting4(Λ::Float64, u_0::Vector{Float64},u_t::Vector{Float64},m_h::Float64,v_h::Float64, m_θ::Vector{Float64}, v_θ::Matrix{Float64}, t::Float64,nb_sample::Int64=1000,iterations::Int64=100)
function metroHasting4(Λ, u_0,u_t,m_h,v_h, m_θ, v_θ, t,nb_sample,iterations)

    f = θ -> sqrt(Λ*(θ-u_0).^2)- sqrt(Λ*(θ-u_t).^2)
    # Generate a set of data from the posterior we want to estimate.
    distΔh = Normal(m_h,v_h)
    data = rand(distΔh,nb_sample)
    expectF = θ ->  -10 < θ[1] < 10 &  -10 < θ[2] < 10  ? sum(map(y-> normpdf(f(θ),t,y),data))/nb_sample : 0

    # Define a function which returns log-density values:
    function log_p(x::Vector{Float64})
        if length(x) > 2.1
            prinln("dimension more than 2")
        end
        return logpdf(MvNormal(m_θ,v_θ),x) + log(expectF(x))
    end

    # Run 10k iterations of the Adaptive Metropolis:
    out = adaptive_rwm([0.0,0.0], log_p, iterations; algorithm=:am,progress=true)
    meanEstimator = sum(out.X)/length(out.X)
    varEstimator = sum((out.X .- meanEstimator).^2)/length(out.X)
    return meanEstimator,varEstimator
end

# u_0=[0.5,0.1]
# u_t=[0.1,0.8]
# f = θ -> sqrt(sum((θ-u_0).^2))- sqrt(sum((θ-u_t).^2))
# # Generate a set of data from the posterior we want to estimate.
# distΔh = Normal(1.0,1.0)
# nb_sample = 1000
# data = rand(distΔh,nb_sample)
# expectF = x -> sum(map(y-> normpdf(f(x),1.0,y),data))/nb_sample
# x = range(-0.1, 1.1, length=100)
# y = range(-0.1, 1.1, length=100)
# xy = [[x[i],y[j]] for i in 1:length(x), j in 1:length(y)]
# z = expectF.(xy)
# plot(x, y,z)

# log_p(x) = logpdf(MvNormal(m_θ,v_θ),x[1]) + log(expectF(x[1]))

# out = adaptive_rwm([0.0], log_p, 10_000; algorithm=:am,progress=true)
# mapslices(x->"$(mean(x)) ± $(1.96std(x))", out.X, dims=2)
# Mean = sum(out.X)/length(out.X)
# # Var = sum((out.X .- Mean).^2)/length(out.X)
# v_θ=[[1.0,0.0] [0.0,1.0]]
# # 
# metroHasting4([[1.0,0.0] [0.0,1.0]], u_0, u_t, 1.0, 10.0,  [0.5,0.5], v_θ, 0.01,1000,100)






