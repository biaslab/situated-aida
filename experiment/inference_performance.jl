include("../environment/environment.jl")
using Base.Iterators
using CSV, DataFrames
using JSON3   

function check_positive(x)
    if isnan(x)
        @warn "Value is NaN"
        @error "Value is NaN"
        return false
    elseif isinf(x)
        @warn "Value is infinite: $(x)"
        @error "Value is infinite: $(x)"
        return false
    elseif x <= 0
        @warn "Value is not positive: $(x)"
        @error "Value is not positive: $(x)"
        return false
    else
        return true
    end
end




function run_experiment(θ::Float64, Λ::Float64, u_0::Float64, τ::Float64, β::Float64, θ_prior_var_init::Float64 ; horizon::Int64=5, nb_scanning::Int64=2, seeds=[1235, 1236, 1237, 1238, 1239]) #run the experiment on different seed

    Results = []
    θ_prior_mean_init = transform(u_0)

    for random_seed in seeds

        Random.seed!(random_seed) 
        results = Dict{Symbol,Any}() #saving results for analyse and plot
        results[:planning] = Float64[]
        results[:feedbacks] = Float64[]
        results[:u_0] = Float64[]
        results[:θ_est] = Float64[]
        results[:θ_var] = Float64[]       

        θ_prior_mean = θ_prior_mean_init
        θ_prior_var = θ_prior_var_init 

        # Conduct actions:
        for i in 1:nb_scanning
            mean_h_ref = - sqrt(Λ*(transform(u_0) - transform(θ))^2)
            h_ref =  rand(Normal(mean_h_ref,0.5)) 
            
            model = perfectUserModel(θ, Λ, u_0;τ=τ)
            
            wrapper_model = FeedbackFunc{Float64}(model)
            memory_state = Dict(:β => β,:h_ref => h_ref)
            pre_user = HAUser{Float64}(wrapper_model,memory_state)
            #agent model
            pre_agent=RxAgent{Float64}(θ_prior_mean_init, θ_prior_var_init, Λ, h_ref, θ_prior_var_init, wrapped_random_policy; τ=τ)
            

            # reative environment
            env = create_entity(pre_user; is_discrete = false, is_active = true)
            agent = create_entity(pre_agent; is_discrete = false, is_active = false)
            add!(env, agent)
            # Subscribe a logger actor to the observations of the agent
            RxEnvironments.subscribe_to_observations!(env, RxEnvironments.logger())
            RxEnvironments.subscribe_to_observations!(agent, RxEnvironments.logger())
            # pre_agent.user_preference[:θ_var] = 1.0 # recette before each planning incertitude to avoid being overconfident when learing
        
            d = pre_agent.user_preference 
            feedbacks = [1.0 for i in 1:horizon]
            result = infer(
            model =  EUM_planning_linearization( β=β, Λ=Λ, τ=τ, m_h_0=d[:h0_mean], V_h_0=d[:h0_var], m_theta=d[:θ_mean], V_theta=d[:θ_var], horizon=horizon),
            data = (r=feedbacks,),
            initialization = init(0.2,1.0),
            free_energy = false,  
            showprogress = true,
            )
            u = result.posteriors[:u]

            if any(x -> x == false,check_positive.([var(l) for l in u]))
                break
            end
            pre_agent.planning = [Setting(back_transform(rand(Normal(mean(l),sqrt(var(l))/i^2)))) for l in result.posteriors[:u]]
            # append!(results[:planning],pre_agent.planning)
            for j in 1:horizon
                push!(results[:u_0], u_0)
                action = popfirst!(pre_agent.planning) 
                push!(pre_agent.settings_history,action)
                RxEnvironments.send!(env, agent, action)
                push!(results[:θ_est], pre_agent.user_preference[:θ_mean])
                push!(results[:θ_var], pre_agent.user_preference[:θ_var])
                sleep(1)
            end
            
            u_0 = back_transform(pre_agent.user_preference[:θ_mean]) #setting the default to the estimated user preferred setting
            #Param to create new agent and new user in the next iteration
            θ_prior_mean = pre_agent.user_preference[:θ_mean]
            θ_prior_var = pre_agent.user_preference[:θ_var]
            #Save results
            append!(results[:feedbacks],[ convert_bool(i.data) for i in pre_agent.feedback_history] )
            append!(results[:planning],[ i.parameters for i in pre_agent.settings_history] )

        end

        m_θ_final = last(results[:θ_est])
        v_θ_final = last(results[:θ_var])
        push!(Results, results)
    end
    return Results
end





# policy parameters
Λ_real = [1.0, 2.0, 4.0, 8.0, 16.0]
θ_real = 0.1:0.1:0.9
τ_real = 0.1:1.0:9.0
u_0_used = 0.1:0.1:0.9
θ_prior_var_init_used = [1.0,2.0]
β = 0.05
β_real = [β] 


function batch_experiment(Λ_real, θ_real, u_0_used, τ_real, β_real, θ_prior_var_init_used)
    Results = []
    @show 1.2
    for (Λ, θ, u_0, τ, β, θ_prior_var_init) in Iterators.product(Λ_real, θ_real, u_0_used, τ_real, β_real, θ_prior_var_init_used)
        @show 1.3
        result = run_experiment(θ, Λ, u_0, τ, β, θ_prior_var_init;)
        append!(Results, (Λ, θ, u_0, τ, β, θ_prior_var_init,result))
    end
    return Results
end
Result = batch_experiment(Λ_real, θ_real, u_0_used, τ_real, β_real, θ_prior_var_init_used)



## Save Results
using Pkg
Pkg.add("CSV")
Pkg.add("DataFrames")
Pkg.add("JSON3")
using CSV
using DataFrames
using Statistics
using JSON3

# Example data
experiments = [
    (0.1, 0.5, Dict("accuracy" => [0.8, 0.85], "loss" => [0.3, 0.25])),
    (0.2, 0.6, Dict("accuracy" => [0.82, 0.88], "loss" => [0.28, 0.22]))
]


rows = []

for (Λ, θ, u_0, τ, β, θ_prior_var_init,result) in Result
    push!(rows, (
        Λ = Λ,
        θ = θ,
        u_0_init = u_0,
        τ = τ,
        β = β,
        θ_prior_var_init = θ_prior_var_init,
        planning =   JSON3.write(results[:planning]),
        feedbacks = JSON3.write(results[:feedbacks]),
        u_0 = JSON3.write(results[:u_0]),
        θ_est = JSON3.write(results[:θ_est]),
        θ_var = JSON3.write(results[:θ_var]) 
    ))
end

df = DataFrame(rows)
CSV.write("results/experiment_results.csv", df)


## Data Analysis

df = CSV.read("experiment_results.csv", DataFrame)


has_negative_theta_var(s) = try
    arr = JSON3.read(String(s))       
    any(<(0), arr) |> x -> x == false ? false : true  
catch
    false                             
end

# Filter
df_neg = filter(row -> has_negative_theta_var(row."θ_var"), df)

# Results
println("Nombre de lignes avec θ_var négatif : ", nrow(df_neg))
CSV.write("experiment_results_neg.csv", df_neg)



