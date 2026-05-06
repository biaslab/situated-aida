# Now we suppose a new user model, $h_0$ is known and fixed and $h_t$ for $t>0$ follows the equations above.

# $$ h_t = \mathcal{N}(\sqrt{(u_t - \theta^\star)^T \Lambda^\star ((u_t - \theta^\star))})$$

# for $t >0$ , $h_0$ fixed.

using Distributions
using Random
using StatsFuns: normcdf, normpdf 
include("model/happiness_tracking.jl")
# Set the seed
Random.seed!(1235)

#Model for data generation 
θ = 0.6 
Λ = 4.0
u_0 = 0.3
mean_h_ref = - sqrt(Λ*(transform(u_0) - transform(θ))^2)
h_ref =  rand(Normal(mean_h_ref,0.5)) 

nb_feedback = 200
h = [h_ref]
u = []
feedbacks = []
shresholds = []

τ = 0.03
for i in 1:nb_feedback
    u_t = rand()  
    #Happiness update
    mean_h_t =  -  sqrt(Λ*(transform(u_t) - transform(θ))^2)
    h_t =   rand(Normal(mean_h_t,0.5)) 

    #Feedback generation
    shrehold1 = normcdf(0.0,1.0, h_t - h_ref - τ)
    shrehold2 = normcdf(0.0,1.0, h_t - h_ref + τ)
    temp = rand()
    # r = 0.0
    if temp < shrehold1
        r = 1.0
    elseif  temp > shrehold2
        r = -1.0
    else
        r = 0.0
    end 
    push!(u,u_t)
    push!(h,h_t)
    push!(feedbacks,r)
    push!(shresholds,[shrehold1,shrehold2])
end
@show "reference happiness: $h_ref"
@show "settings tests: $u"
@show "user feedbacks:$feedbacks"
@show "happiness for each feedback: $h"
@show shresholds