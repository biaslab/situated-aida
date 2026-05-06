using StatsFuns: normcdf, normpdf


struct ExtendedProbit end

@node ExtendedProbit Stochastic [out, in, τ]

# Update with Expectation Propagation
@rule ExtendedProbit(:in, Marginalisation) (m_in::UnivariateGaussianDistributionsFamily, q_out::PointMass, q_τ::PointMass) = begin                                                                                  
    m_in, v_in = mean_var(m_in)
    m_τ        = mean(q_τ)
    r          = mean(q_out) # Obtain location parameter of poinmass, in {-1, 0, 1}
    if v_in < 0.0
        @show v_in
    end
    if r == 1.0
        temp = (m_in-m_τ)/(sqrt(1+v_in))
        mean_marginal = m_in +  (1/normcdf(temp)) * (v_in /sqrt(1+v_in)) *  normpdf(temp) 
        var_marginal  =  v_in - (1/normcdf(temp)) *  (v_in^2/(1+v_in)) * normpdf(temp) * (temp + normpdf(temp)/normcdf(temp))
    elseif r == -1.0
        temp = (m_in+m_τ)/(sqrt(1+v_in))
        mean_marginal = m_in -  (1/(1-normcdf(temp))) * (v_in /sqrt(1+v_in)) *  normpdf(temp) 
        var_marginal  = v_in + (1/(1-normcdf(temp))) *  (v_in^2/(1+v_in)) * normpdf(temp) * (temp + normpdf(temp)/(1-normcdf(temp)))
    elseif r == 0.0
        temp1 = (m_in+m_τ)/(sqrt(1+v_in))
        temp2 = (m_in-m_τ)/(sqrt(1+v_in))
        mean_marginal = m_in -  (1/(normcdf(temp1)-normcdf(temp2))) * (v_in /sqrt(1+v_in)) * (normpdf(temp1) - normpdf(temp2)) 
        var_marginal  = v_in + (1/(normcdf(temp1)-normcdf(temp2))) * (v_in^2/(1+v_in)) * (temp1 *normpdf(temp1) - temp2 * normpdf(temp2) - (normpdf(temp1) - normpdf(temp2))^2/(normcdf(temp1)-normcdf(temp2)))
    else
        throw("m_out message out of bound: mean(m_out) must be in {-1,0,1}")
    end
    w = 1/var_marginal - 1/v_in
    ξ = mean_marginal/var_marginal - m_in/v_in
    if w < 0.0
        w = 0.01
        ξ = 0.0
    end
    return NormalWeightedMeanPrecision(ξ, w)
end
