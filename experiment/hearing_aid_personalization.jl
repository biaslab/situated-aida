
include("../sound_processing/world.jl")
include("../metrics/metrics.jl")
using Random
# Dependencies managed via Project.toml
using CSV
using DataFrames
using Statistics
using JSON3

file = FileIO.load("./data/clean.wav")
clean_sound = SampleBuf(file[1], file[2])


gmin_data = collect(range(1, stop=20, step=1.0))
NBANDS = 17
BUFFER_DURATION_S = 0.015
SPL_REF_DB = 0
SPL_POWER_EST = 100
GMINDB = 12
audio_file = "../data/noisy.wav"
result = []


filtered_data, input_data, fs = run_demo_pnr(
    nbands = NBANDS,
    buffer_duration_s = BUFFER_DURATION_S,
    spl_ref_db = SPL_REF_DB,
    spl_power_est = SPL_POWER_EST,
    gmindb = GMINDB,
    audio_file = audio_file
)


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


# user model
θ = 0.6
Λ = 4.0
u_0 = 0.3
# τ = 0.03
τ = 10.0
β = 0.05
θ_prior_mean_init = transform(u_0)
θ_prior_mean = θ_prior_mean_init
θ_prior_var_init = 1.0
θ_prior_var = θ_prior_var_init 

# policy parameters
horizon = 5



function run_experiment(Λ::Float64, u_0::Float64, τ::Float64, β::Float64, θ_prior_var_init::Float64, audio_file::String ; horizon::Int64=5, nb_scanning::Int64=2, seeds=[1235, 1236, 1237, 1238, 1239]) #run the experiment on different seed

    clean_file = FileIO.load("./data/clean.wav")
    clean_sound = SampleBuf(clean_file[1], clean_file[2])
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
            metric_ref = pesq_evaluation(model_to_audio(u_0), clean_sound, audio_file)
            mean_h_ref =  sample_happiness(metric_ref, Λ, 1.0)
            h_ref =  rand(Normal(mean_h_ref,0.5)) 
            
            pre_user  = User()
            #agent model
            pre_agent = RxAgent{Float64}(θ_prior_mean, θ_prior_var, Λ, h_ref, θ_prior_var, wrapped_random_policy; τ=τ)
            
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
            model =  EUM_planning_linearization(action_prior=d[:θ_mean], β=β, Λ=Λ, τ=τ, m_h_0=d[:h0_mean], V_h_0=1.0, m_theta=d[:θ_mean], V_theta=d[:θ_var], horizon=horizon),
            data = (r=feedbacks,),
            initialization = init(0.2,1.0),
            free_energy = false,  
            showprogress = true,
            )
            u = result.posteriors[:u]

            if any(x -> x == false,check_positive.([var(l) for l in u]))
                throw(DomainError(u, "negative variance in planning"))  
                break
            end
            pre_agent.planning = [Setting(back_transform(rand(Normal(mean(l),sqrt(var(l))/i^2)))) for l in result.posteriors[:u]]
            # append!(results[:planning],pre_agent.planning)
            for j in 1:horizon
                if length(pre_agent.planning) > 0.0
                    push!(results[:u_0], u_0)
                    action         = popfirst!(pre_agent.planning) 
                    push!(pre_agent.settings_history,action)
                    
                    current_metric = pesq_evaluation(model_to_audio(action.parameters), clean_sound, audio_file)
                    feedback       = sample_feedback(current_metric, metric_ref ; Λ=Λ, β=β, τ=τ)
                    RxEnvironments.send!(agent, env, feedback)
                    push!(results[:θ_est], pre_agent.user_preference[:θ_mean])
                    push!(results[:θ_var], pre_agent.user_preference[:θ_var])
                    sleep(1) # NOTE: RxEnvironments timing; can be removed to speed up batch runs
                else
                    break
                end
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




# user model
θ = 0.6
Λ = 4.0
u_0 = 0.3
τ = 0.4
β = 0.05
θ_prior_var_init = 1.0

NBANDS = 17
BUFFER_DURATION_S = 0.015
SPL_REF_DB = 0
SPL_POWER_EST = 100
audio_file = "../data/noisy.wav"

Results = run_experiment(Λ, u_0, τ, β, θ_prior_var_init, audio_file ;seeds=[1235])


NBANDS = 17
BUFFER_DURATION_S = 0.015
SPL_REF_DB = 0
SPL_POWER_EST = 100
audio_file = "./data/noisy.wav"
Λ_real = [1.0, 4.0, 16.0]
θ_real = 0.1:0.1:0.9
τ_real = 0.1:0.1:0.7
u_0_used = 0.1:0.1:0.5
θ_prior_var_init_used = [1.0]
β_real = [β] 


function batch_experiment(Λ_real, θ_real, u_0_used, τ_real, β_real, θ_prior_var_init_used)
    Results = []
    @show 1.2
    for (Λ, u_0, τ, β, θ_prior_var_init) in Iterators.product(Λ_real, u_0_used, τ_real, β_real, θ_prior_var_init_used)
        @show 1.3
        result = run_experiment( Λ, u_0, τ, β, θ_prior_var_init, audio_file)
        push!(Results, (Λ, u_0, τ, β, θ_prior_var_init,result))
    end
    return Results
end
Result = batch_experiment(Λ_real, u_0_used, τ_real, β_real, θ_prior_var_init_used)


#Saving batch experiment

rows = []
seeds=[1235, 1236, 1237, 1238, 1239]
for (Λ, θ, u_0, τ, β, θ_prior_var_init,result_dict) in Result
    for i in 1:length(result_dict)
        push!(rows, (
            Λ = Λ,
            θ = θ,
            u_0_init = u_0,
            τ = τ,
            β = β,
            seed = seeds[i],
            θ_prior_var_init = θ_prior_var_init,
            planning =   JSON3.write(result_dict[i][:planning]),
            feedbacks = JSON3.write(result_dict[i][:feedbacks]),
            u_0 = JSON3.write(result_dict[i][:u_0]),
            θ_est = JSON3.write(result_dict[i][:θ_est]),
            θ_var = JSON3.write(result_dict[i][:θ_var]) ,

        ))
    end
end


df = DataFrame(rows)
CSV.write("results/experiment_results_audio.csv", df)