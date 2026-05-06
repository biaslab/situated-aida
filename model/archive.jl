#---------------------------------------------------------------------------------------------------
# Projection scheme for message passing in pairwiseComp node

@model function EUM_pairwise_comparison_projection(feedbacks, u0, u, drift_var,Λ_prior,θ_prior_mean,θ_prior_var,indifferance)
    Λ = mean(Λ_prior)
    θ ~ Normal(mean=θ_prior_mean,var=θ_prior_var)
    for i in 1:length(feedbacks)
        Δh[i] ~ pairwiseComp(u[i],u0,θ,Λ,0.05+i*drift_var) where {
            # Probit node by default uses RequireMessage pipeline with vague(NormalMeanPrecision) message as initial value for `in` edge
            # To change initial value user may specify it manually, like. Changes to the initial message may improve stability in some situations
            dependencies = RequireMessageFunctionalDependencies(out = NormalMeanVariance(-1.0, θ_prior_var), θ = NormalMeanVariance(θ_prior_mean, θ_prior_var)),
            meta = MetaProjection()
        }
        feedbacks[i] ~ feedbackNode(Δh[i],indifferance) where {
            # Probit node by default uses RequireMessage pipeline with vague(NormalMeanPrecision) message as initial value for `in` edge
            # To change initial value user may specify it manually, like. Changes to the initial message may improve stability in some situations
            dependencies = RequireMessageFunctionalDependencies(Δh = NormalMeanVariance(-1.0, θ_prior_var))
        }
    end
end

function happy(Λ,u_0,u_t)
    f = θ -> Λ*(θ-transform(u_0))^2- Λ*(θ-transform(u_t))^2
    return f
end

delta_meta = @meta begin
    happy() -> DeltaMeta(method = Linearization())
end

@model function EUM_pairwise_comparison_linearization(feedbacks, u0, u, drift_var,Λ_prior,θ_prior_mean,θ_prior_var,indifferance)
    Λ = mean(Λ_prior)
    θ ~ Normal(mean=θ_prior_mean,var=θ_prior_var)
    for i in 1:length(feedbacks)
        Δh[i] ~ happy(Λ,u0,u[i])(θ) where { meta = DeltaMeta(method = Linearization()) }
        feedbacks[i] ~ feedbackNode(Δh[i],indifferance) where {
        dependencies = RequireMessageFunctionalDependencies(Δh = NormalMeanVariance(-1.0, θ_prior_var))
        }
    end
end

#----

@model function EUM_pairwise_comparison_linearization(feedbacks, u0, u, drift_var,Λ_prior,θ_prior_mean,θ_prior_var,indifferance)
    Λ = mean(Λ_prior)
    θ ~ Normal(mean=θ_prior_mean,var=θ_prior_var)
    for i in 1:length(feedbacks)
        Δh[i] ~ happy(Λ,u0,u[i])(θ) where { meta = DeltaMeta(method = Linearization()) }
        feedbacks[i] ~ feedbackNode(Δh[i],indifferance) where {
        dependencies = RequireMessageFunctionalDependencies(Δh = NormalMeanVariance(-1.0, θ_prior_var))
        }
    end
end


#---------------------------------------------------------------------------------------------------
# ACTIVE INFERENCE
#---------------------------------------------------------------------------------------------------

# Planning through "Simulating Active Inference Processes by Message Passing" from Thijs W. van de Laar and Bert de Vries

# Waring u_0 and u_t \in R , in order to get simple prior. 
# Use methode "back_transform" to get back to [0,1]
function happy2(Λ,u_0)
    f = (θ,u_t) -> Λ*(θ-u_0)^2- Λ*(θ-u_t)^2
    return f
end

delta_meta = @meta begin
    happy2() -> DeltaMeta(method = Linearization())
end

@model function EUM_active_inference_linearization(feedbacks,u0, drift_var,Λ,θ_prior_mean,θ_prior_var,indifferance,horizon)
    θ ~ Normal(mean=θ_prior_mean,var=θ_prior_var)
    for i in 1:horizon
        u[i] ~ Normal(mean=0.0, var=1.0) # prior on the setting
        Δh[i] ~ happy2(Λ,u0)(θ,u[i]) where { meta = DeltaMeta(method = Linearization()) }
        feedbacks[i] ~ feedbackNode(Δh[i],indifferance)where {
            # Probit node by default uses RequireMessage pipeline with vague(NormalMeanPrecision) message as initial value for `in` edge
            # To change initial value user may specify it manually, like. Changes to the initial message may improve stability in some situations
            dependencies = RequireMessageFunctionalDependencies(Δh = NormalMeanVariance(-1.0, θ_prior_var))
        }
    end
    
end

@constraints function variational_constraints_abs()
    q(h, θ) = q(h)q(θ)
    q(h_ref, θ) = q(h_ref)q(θ)
end

#---------------------------------------------------------------------------------------------------
# PROBABILISTIC MODEL DEFINITION
#---------------------------------------------------------------------------------------------------    
#Variational inference model with mean field approximation q(Δh, θ) = q(Δh)q(θ)
@model function EUM_pairwise_comparison_memory_decay_variational(feedbacks, u0, u, drift_var,Λ_prior,θ_prior_mean,θ_prior_var,indifferance)
    Λ = mean(Λ_prior)
    θ ~ Normal(mean=θ_prior_mean,var=θ_prior_var)
    for i in 1:length(feedbacks)
        Δh[i] ~ pairwiseComp(u[i],u0,θ,Λ,4.0+i*drift_var) 
        feedbacks[i] ~ feedbackNode(Δh[i],indifferance) where {
            # Probit node by default uses RequireMessage pipeline with vague(NormalMeanPrecision) message as initial value for `in` edge
            # To change initial value user may specify it manually, like. Changes to the initial message may improve stability in some situations
            dependencies = RequireMessageFunctionalDependencies(Δh = NormalMeanVariance(-1.0, θ_prior_var))
        }
    end
end

#---------------------------------------------------------------------------------------------------
#Expectation propagation inference model in pairwiseComp node

@model function EUM_pairwise_comparison_memory_decay(feedbacks, u0, u, drift_var,Λ_prior,θ_prior_mean,θ_prior_var,indifferance)
    Λ = mean(Λ_prior)
    θ ~ Normal(mean=θ_prior_mean,var=θ_prior_var)
    for i in 1:length(feedbacks)
        Δh[i] ~ pairwiseComp(u[i],u0,θ,Λ,0.05+i*drift_var) where {
            # Probit node by default uses RequireMessage pipeline with vague(NormalMeanPrecision) message as initial value for `in` edge
            # To change initial value user may specify it manually, like. Changes to the initial message may improve stability in some situations
            dependencies = RequireMessageFunctionalDependencies(out = NormalMeanVariance(-1.0, θ_prior_var), θ = NormalMeanVariance(θ_prior_mean, θ_prior_var))
        }
        feedbacks[i] ~ feedbackNode(Δh[i],indifferance) where {
            # Probit node by default uses RequireMessage pipeline with vague(NormalMeanPrecision) message as initial value for `in` edge
            # To change initial value user may specify it manually, like. Changes to the initial message may improve stability in some situations
            dependencies = RequireMessageFunctionalDependencies(Δh = NormalMeanVariance(-1.0, θ_prior_var))
        }
    end
end

@constraints function variational_constraints()
    q(Δh, θ) = q(Δh)q(θ)
    # q(feedbacks, Δh) = q(feedbacks)q(Δh)
end

@constraints function no_variational_constraints()
end

# Message initialisation (needed because variational message passing) #
@initialization function init(θ_prior_mean::Float64,θ_prior_var::Float64)
    # Initialize the marginal for the variables
    # q(Δh) = NormalMeanVariance(0,10)
    q(θ) = NormalMeanVariance(θ_prior_mean,θ_prior_var)
    # Initialize the message for the variable θ
    μ(θ) = NormalMeanVariance(θ_prior_mean,θ_prior_var)
end

@model function EUM_absolute_comparison_memory_decay(feedbacks, u0, u, drift_var,Λ_prior,θ_prior_mean,θ_prior_var,indifferance)
    Λ = mean(Λ_prior)
    θ ~ Normal(mean=θ_prior_mean,var=θ_prior_var)
    for i in 1:length(feedbacks)
        h_ref ~ absoluteComp(u0,θ,Λ,0.05+i*drift_var) where {
                    dependencies = RequireMessageFunctionalDependencies(θ = NormalMeanVariance(θ_prior_mean, θ_prior_var))
        }
        h[i]  ~ absoluteComp(u[i],θ,Λ,0.05) where {
     dependencies = RequireMessageFunctionalDependencies(θ = NormalMeanVariance(θ_prior_mean, θ_prior_var))
        }
        Δh[i] ~ h[i] - h_ref
        feedbacks[i] ~ feedbackNode(Δh[i],indifferance) where {
          dependencies = RequireMessageFunctionalDependencies(Δh = NormalMeanVariance(-1.0, θ_prior_var))
        }
    end
end


