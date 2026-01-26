# ============================================================================
# Generate Dataset of Timeseries
# ============================================================================
#
# This script generates a dataset of timeseries for each dynamical system using
# AdaptiveRadau with tight tolerances (abstol=reltol=1e-14).
# Each sample contains input signal and corresponding state trajectories.
#
# Systems:
#   - Mass-Spring-Damper (MSD)
#   - Duffing Oscillator
#   - Linear Loudspeaker
#   - Nonlinear Loudspeaker
#
# Run: julia --project=. scripts/data/generate_dataset.jl --help
# ============================================================================

using OrdinaryDiffEqFIRK: AdaptiveRadau
using SciMLBase
using StaticArrays
using DataInterpolations
using Random
using Printf
using Statistics
using LinearAlgebra
using HDF5
using DataFrames
using SignalAnalysis
using DSP
using ArgParse


# TestSignals for pink noise generation

function BandPassedPinknoise(; dt::Real=0,
                               tspan::Tuple{Float64, Float64} = (0.0, 0.0),
                               t_start::Real=0.0,
                               t_end::Real=10.0,
                               f_low::Real=5.0,
                               f_high::Real=2000.0)
    tspan = tspan == (0.0, 0.0) ? (t_start, t_end) : tspan
    @assert tspan[2] > tspan[1] "t_end must be greater than t_start"

    dt = dt == 0 ? 1 / 48000 : dt
    @assert dt > 0 "dt must be positive"

    t = collect(tspan[1]:dt:tspan[2])
    N = length(t)
    @assert N >= 2 "time vector must contain at least two samples"

    # Generate pink noise using SignalAnalysis (Gaussian amplitude, 1/f spectrum)
    pink = rand(SignalAnalysis.PinkGaussian(N))

    # Design a Butterworth bandpass and apply zero-phase filtering
    fs = 1 / dt
    nyq = fs / 2
    @assert 0 < f_low < f_high "f_low must be < f_high and both positive"
    f_high = min(f_high, nyq * 0.95)
    if f_low >= f_high
        # Fallback to a band inside (0, nyq)
        f_low = nyq * 0.05
        f_high = nyq * 0.45
    end

    # Normalize frequencies to Nyquist (0 to 1 range where 1 = Nyquist = fs/2)
    f_low_norm = f_low / nyq
    f_high_norm = f_high / nyq
    bp = digitalfilter(Bandpass(f_low_norm, f_high_norm), Butterworth(4))
    y = filtfilt(bp, pink)

    return DataFrame(; t, data = y)
end

# ============================================================================
# SYSTEM DEFINITIONS
# ============================================================================

abstract type DynamicalSystem end

struct MassSpringDamperSystem <: DynamicalSystem
    f_n::Float64    # Natural frequency [Hz]
    ζ::Float64      # Damping ratio
    m::Float64      # Mass [kg]
    k::Float64      # Stiffness [N/m]
    c::Float64      # Damping [N·s/m]
end

function MassSpringDamperSystem(; f_n=25.0, ζ=0.05, m=0.05)
    omega_n = 2π * f_n
    k = m * omega_n^2
    c = 2 * ζ * m * omega_n
    MassSpringDamperSystem(f_n, ζ, m, k, c)
end

struct DuffingOscillatorSystem <: DynamicalSystem
    f_n::Float64    # Natural frequency [Hz]
    ζ::Float64      # Damping ratio
    m::Float64      # Mass [kg]
    k::Float64      # Linear stiffness [N/m]
    c::Float64      # Damping [N·s/m]
    α::Float64      # Cubic nonlinearity coefficient [N/m³]
end

# Duffing oscillator with hardening spring nonlinearity.
# The restoring force is: F = -k*x - α*x³
#
# This is equivalent to a displacement-dependent stiffness:
#   K(x) = k + α*x²
#
# For consistency with the nonlinear loudspeaker Km(d) model:
#   Km(d) = Km0 * (1 + Km2*d²)  =>  α = k * Km2
#
# With Km2 = 16000 /m² and k ≈ 1234 N/m:
#   α = 1234 * 16000 ≈ 2e7 N/m³
#
# Nonlinearity level at various displacements:
#   x = 1mm: |αx²/k| = 1.6%
#   x = 3mm: |αx²/k| = 14.6%
#   x = 5mm: |αx²/k| = 40.5%
#
function DuffingOscillatorSystem(; f_n=25.0, ζ=0.05, m=0.05, α=2.0e7)
    omega_n = 2π * f_n
    k = m * omega_n^2
    c = 2 * ζ * m * omega_n
    DuffingOscillatorSystem(f_n, ζ, m, k, c, α)
end

struct LoudspeakerSystem <: DynamicalSystem
    # Constant (linear) parameters
    Re::Float64     # DC resistance [Ohm]
    Mm::Float64     # Mechanical mass [kg]
    Rm::Float64     # Mechanical resistance [Ns/m]
    # Bl(d) = Bl0 + Bl1*d
    Bl0::Float64
    Bl1::Float64
    # Le(d) = Le0 + Le1*d
    Le0::Float64
    Le1::Float64
    # Km(d) = Km0 + Km1*d
    Km0::Float64
    Km1::Float64
end

# Default: Linear loudspeaker (Bl1=Le1=Km1=0) from Sec. 4.1 / Table 2.1
function LoudspeakerSystem(;
    Re=3.2, Mm=3.26e-3, Rm=0.48,
    Bl0=2.3, Bl1=0.0,
    Le0=0.17e-3, Le1=0.0,
    Km0=1146.0, Km1=0.0
)
    LoudspeakerSystem(Re, Mm, Rm, Bl0, Bl1, Le0, Le1, Km0, Km1)
end

struct NonlinearLoudspeakerSystem <: DynamicalSystem
    # Constant (linear) parameters from manufacturer (Table 2.1)
    Re::Float64     # DC resistance [Ohm]
    Mm::Float64     # Mechanical mass [kg]
    Rm::Float64     # Mechanical resistance [Ns/m]
    
    # Bl(d) = Bl0 * (1 - Bl2*d² - Bl4*d⁴)  [Symmetric, peaks at d=0]
    Bl0::Float64    # Force factor at rest [T·m]
    Bl2::Float64    # Quadratic coefficient [1/m²]
    Bl4::Float64    # Quartic coefficient [1/m⁴]
    
    # Le(d) = Le0 * (1 + Le1*d + Le2*d²)   [Asymmetric - more iron inward]
    Le0::Float64    # Inductance at rest [H]
    Le1::Float64    # Linear coefficient [1/m]
    Le2::Float64    # Quadratic coefficient [1/m²]
    
    # Km(d) = Km0 * (1 + Km2*d² + Km4*d⁴)  [Symmetric hardening spring]
    Km0::Float64    # Stiffness at rest [N/m]
    Km2::Float64    # Quadratic coefficient [1/m²]
    Km4::Float64    # Quartic coefficient [1/m⁴]
end

# Full nonlinear loudspeaker model with polynomial parameter dependencies.
# Linear parameters from manufacturer (Table 2.1), nonlinear coefficients from
# typical Klippel measurements on small drivers (Xmax ≈ 3-5mm).
#
# Nonlinearity levels at Xmax = 5mm:
#   - Bl drops to ~70% of Bl0 (typical for small drivers)
#   - Le varies by ~30% (asymmetric - decreases moving outward)
#   - Km increases by ~80% (symmetric hardening spring)
#
# References:
#   - Klippel, W. "Loudspeaker Nonlinearities" (AES Tutorial)
#   - Klippel GmbH: Typical parameter curves for small drivers
function NonlinearLoudspeakerSystem(;
    # Linear parameters from manufacturer
    Re=3.2, Mm=3.26e-3, Rm=0.48,
    # Bl(d) = Bl0 * (1 - Bl2*d² - Bl4*d⁴)
    # At d=5mm: Bl/Bl0 = 1 - 8000*(0.005)² - 8e6*(0.005)⁴ ≈ 0.70 (30% drop)
    Bl0=2.3, Bl2=8000.0, Bl4=8.0e6,
    # Le(d) = Le0 * (1 + Le1*d + Le2*d²)
    # Asymmetric: decreases outward (d>0), increases inward (d<0)
    # At d=+5mm: Le/Le0 ≈ 0.85, at d=-5mm: Le/Le0 ≈ 1.15
    Le0=0.17e-3, Le1=-20.0, Le2=2000.0,
    # Km(d) = Km0 * (1 + Km2*d² + Km4*d⁴)
    # At d=±5mm: Km/Km0 = 1 + 16000*(0.005)² + 3.2e8*(0.005)⁴ ≈ 1.80 (80% increase)
    Km0=1146.0, Km2=16000.0, Km4=3.2e8
)
    NonlinearLoudspeakerSystem(Re, Mm, Rm, Bl0, Bl2, Bl4, Le0, Le1, Le2, Km0, Km2, Km4)
end

n_states(::MassSpringDamperSystem) = 2
n_states(::DuffingOscillatorSystem) = 2
n_states(::LoudspeakerSystem) = 3       # [i, d, v]
n_states(::NonlinearLoudspeakerSystem) = 3  # [i, d, v] (no eddy current in simplified model)

# State names for each system
state_names(::MassSpringDamperSystem) = ["displacement", "velocity"]
state_names(::DuffingOscillatorSystem) = ["displacement", "velocity"]
state_names(::LoudspeakerSystem) = ["current", "displacement", "velocity"]
state_names(::NonlinearLoudspeakerSystem) = ["current", "displacement", "velocity"]

# State units for each system
state_units(::MassSpringDamperSystem) = ["m", "m/s"]
state_units(::DuffingOscillatorSystem) = ["m", "m/s"]
state_units(::LoudspeakerSystem) = ["A", "m", "m/s"]
state_units(::NonlinearLoudspeakerSystem) = ["A", "m", "m/s"]

# ============================================================================
# DYNAMICS FUNCTIONS
# ============================================================================

@inline function msd_dynamics(u::SVector{2,T}, sys::MassSpringDamperSystem, F::Real) where T
    x, v = u[1], u[2]
    RT = promote_type(T, typeof(F))
    SVector{2,RT}(
        v,
        (F - sys.c*v - sys.k*x) / sys.m
    )
end

@inline function duffing_dynamics(u::SVector{2,T}, sys::DuffingOscillatorSystem, F::Real) where T
    x, v = u[1], u[2]
    RT = promote_type(T, typeof(F))
    SVector{2,RT}(
        v,
        (F - sys.c*v - sys.k*x - sys.α*x^3) / sys.m
    )
end

@inline function loudspeaker_dynamics(u::SVector{3,T}, sys::LoudspeakerSystem, v_in::Real) where T
    i, d, v = u[1], u[2], u[3]
    RT = promote_type(T, typeof(v_in))
    
    # Linear loudspeaker: Bl, Le, Km are constants (no displacement dependence)
    Bl = sys.Bl0
    Le = sys.Le0
    Km = sys.Km0
    
    SVector{3,RT}(
        (v_in - sys.Re*i - Bl*v) / Le,
        v,
        (Bl*i - sys.Rm*v - Km*d) / sys.Mm
    )
end


"""
Full nonlinear loudspeaker model (3 states: i, d, v).

States: [i (current), d (displacement), v (velocity)]

Nonlinear parameter dependencies (polynomial in displacement d):
  - Bl(d) = Bl0 * (1 - Bl2*d² - Bl4*d⁴)     [Symmetric - peaks at rest]
  - Le(d) = Le0 * (1 + Le1*d + Le2*d²)      [Asymmetric - motor geometry]
  - Km(d) = Km0 * (1 + Km2*d² + Km4*d⁴)     [Symmetric hardening spring]

Electrical equation (with flux modulation):
  u_in = Re*i + Bl(d)*v + d/dt[Le(d)*i]
       = Re*i + Bl(d)*v + Le(d)*di/dt + i*dLe/dd*v

Mechanical equation:
  Mm*dv/dt = Bl(d)*i - Rm*v - Km(d)*d
"""
@inline function loudspeaker_dynamics(
    u::SVector{3,T},
    sys::NonlinearLoudspeakerSystem,
    u_in::Real,
) where {T}

    @inbounds begin
        i = u[1]
        d = u[2]
        v = u[3]
    end

    RT = promote_type(T, typeof(u_in))
    d2 = d * d
    d4 = d2 * d2

    # Nonlinear parameters as functions of displacement d
    # Bl(d) = Bl0 * (1 - Bl2*d² - Bl4*d⁴)  [Symmetric]
    Bl = sys.Bl0 * (1.0 - sys.Bl2 * d2 - sys.Bl4 * d4)
    
    # Le(d) = Le0 * (1 + Le1*d + Le2*d²)   [Asymmetric]
    Le = sys.Le0 * (1.0 + sys.Le1 * d + sys.Le2 * d2)
    
    # Km(d) = Km0 * (1 + Km2*d² + Km4*d⁴)  [Symmetric hardening]
    Km = sys.Km0 * (1.0 + sys.Km2 * d2 + sys.Km4 * d4)
    
    # Derivative of Le with respect to d (for flux modulation term)
    # dLe/dd = Le0 * (Le1 + 2*Le2*d)
    dLe_dd = sys.Le0 * (sys.Le1 + 2.0 * sys.Le2 * d)
    
    # Electrical dynamics: u_in = Re*i + Bl*v + Le*di/dt + i*dLe/dd*v
    # => di/dt = (u_in - Re*i - Bl*v - i*dLe_dd*v) / Le
    di_dt = (u_in - sys.Re*i - Bl*v - i*dLe_dd*v) / Le
    
    # Mechanical dynamics: Mm*dv/dt = Bl*i - Rm*v - Km*d
    dd_dt = v
    dv_dt = (Bl*i - sys.Rm*v - Km*d) / sys.Mm

    return SVector{3,RT}(di_dt, dd_dt, dv_dt)
end


# ============================================================================
# CONFIGURATION (defaults, can be overridden via CLI)
# ============================================================================

# These are set to sensible defaults and can be overridden via CLI args
GLOBAL_FS = Ref(8000)           # Sampling frequency [Hz]
GLOBAL_DURATION = Ref(5.0)       # Duration per sample [s]
GLOBAL_N_SAMPLES = Ref(128)      # Total samples per system

const F_LOW = 10.0         # Low frequency [Hz]
const F_HIGH = 500.0     # High frequency [Hz]
const BATCH_SIZE = 64     # Process in batches of 64

# Solver configuration - AdaptiveRadau with very tight tolerances
const ABSTOL = 1e-14
const RELTOL = 1e-14
const MAXITERS = 100_000_000

# ============================================================================
# INPUT SIGNAL GENERATION
# ============================================================================

function generate_pink_noise(tvec::Vector{Float64}; seed::Int)
    Random.seed!(seed)
    tspan = (tvec[1], tvec[end])
    dt = tvec[2] - tvec[1]
    
    df = BandPassedPinknoise(dt=dt, tspan=tspan, f_low=F_LOW, f_high=F_HIGH)
    
    if length(df.data) != length(tvec)
        @warn "BandPassedPinknoise generated $(length(df.data)) samples but expected $(length(tvec)), using interpolation"
        interp = LinearInterpolation(df.data, df.t;
            extrapolation_left=ExtrapolationType.Constant,
            extrapolation_right=ExtrapolationType.Constant)
        return interp.(tvec)
    end
    
    return df.data
end

# ============================================================================
# SIMULATION FUNCTIONS
# ============================================================================

function simulate_system(system::MassSpringDamperSystem, input_signal::Vector{Float64},
                         tvec::Vector{Float64}; tspan::Tuple{Float64,Float64})
    interp = CubicSpline(input_signal, tvec;
        extrapolation_left=ExtrapolationType.Constant,
        extrapolation_right=ExtrapolationType.Constant)
    
    function dudt(u, p, t)
        F = interp(t)
        msd_dynamics(u, system, F)
    end
    
    u0 = SA[0.0, 0.0]
    prob = ODEProblem{false,SciMLBase.FullSpecialize}(dudt, u0, tspan, nothing)
    
    sol = solve(prob, AdaptiveRadau(); 
        saveat=tvec, abstol=ABSTOL, reltol=RELTOL, maxiters=MAXITERS)
    
    success = (sol.retcode == SciMLBase.ReturnCode.Success)
    states = hcat([Vector(u) for u in sol.u]...)
    
    return states, success
end

function simulate_system(system::DuffingOscillatorSystem, input_signal::Vector{Float64},
                         tvec::Vector{Float64}; tspan::Tuple{Float64,Float64})
    interp = CubicSpline(input_signal, tvec;
        extrapolation_left=ExtrapolationType.Constant,
        extrapolation_right=ExtrapolationType.Constant)
    
    function dudt(u, p, t)
        F = interp(t)
        duffing_dynamics(u, system, F)
    end
    
    u0 = SA[0.0, 0.0]
    prob = ODEProblem{false,SciMLBase.FullSpecialize}(dudt, u0, tspan, nothing)
    
    sol = solve(prob, AdaptiveRadau(); 
        saveat=tvec, abstol=ABSTOL, reltol=RELTOL, maxiters=MAXITERS)
    
    success = (sol.retcode == SciMLBase.ReturnCode.Success)
    states = hcat([Vector(u) for u in sol.u]...)
    
    return states, success
end

function simulate_system(system::LoudspeakerSystem, input_signal::Vector{Float64},
                         tvec::Vector{Float64}; tspan::Tuple{Float64,Float64})
    interp = CubicSpline(input_signal, tvec;
        extrapolation_left=ExtrapolationType.Constant,
        extrapolation_right=ExtrapolationType.Constant)
    
    function dudt(u, p, t)
        v_in = interp(t)
        loudspeaker_dynamics(u, system, v_in)
    end
    
    u0 = SA[0.0, 0.0, 0.0]
    prob = ODEProblem{false,SciMLBase.FullSpecialize}(dudt, u0, tspan, nothing)
    
    sol = solve(prob, AdaptiveRadau(); 
        saveat=tvec, abstol=ABSTOL, reltol=RELTOL, maxiters=MAXITERS)
    
    success = (sol.retcode == SciMLBase.ReturnCode.Success)
    states = hcat([Vector(u) for u in sol.u]...)
    
    return states, success
end

function simulate_system(system::NonlinearLoudspeakerSystem, input_signal::Vector{Float64},
                         tvec::Vector{Float64}; tspan::Tuple{Float64,Float64})
    interp = CubicSpline(input_signal, tvec;
        extrapolation_left=ExtrapolationType.Constant,
        extrapolation_right=ExtrapolationType.Constant)
    
    function dudt(u, p, t)
        v_in = interp(t)
        loudspeaker_dynamics(u, system, v_in)
    end
    
    u0 = SA[0.0, 0.0, 0.0]  # [i, d, v] - 3 states now
    prob = ODEProblem{false,SciMLBase.FullSpecialize}(dudt, u0, tspan, nothing)
    
    sol = solve(prob, AdaptiveRadau(); 
        saveat=tvec, abstol=ABSTOL, reltol=RELTOL, maxiters=MAXITERS)
    
    success = (sol.retcode == SciMLBase.ReturnCode.Success)
    states = hcat([Vector(u) for u in sol.u]...)
    
    return states, success
end

# ============================================================================
# CACHING FUNCTIONS
# ============================================================================

"""
Check if a sample exists in the HDF5 file.
"""
function sample_exists(h5file::String, system_name::String, sample_idx::Int)
    if !isfile(h5file)
        return false
    end
    
    try
        h5open(h5file, "r") do file
            if !haskey(file, system_name)
                return false
            end
            sys_group = file[system_name]
            sample_name = @sprintf("sample_%06d", sample_idx)
            return haskey(sys_group, sample_name)
        end
    catch
        return false
    end
end

"""
Save system parameters to HDF5 group.
"""
function save_system_params!(group, system::MassSpringDamperSystem)
    group["f_n"] = system.f_n
    group["zeta"] = system.ζ
    group["m"] = system.m
    group["k"] = system.k
    group["c"] = system.c
end

function save_system_params!(group, system::DuffingOscillatorSystem)
    group["f_n"] = system.f_n
    group["zeta"] = system.ζ
    group["m"] = system.m
    group["k"] = system.k
    group["c"] = system.c
    group["alpha"] = system.α
end

function save_system_params!(group, system::LoudspeakerSystem)
    # Linear loudspeaker parameters (from paper Sec 4.1)
    group["Re"] = system.Re
    group["Le0"] = system.Le0
    group["Mm"] = system.Mm
    group["Rm"] = system.Rm
    group["Bl0"] = system.Bl0
    group["Km0"] = system.Km0
end

function save_system_params!(group, system::NonlinearLoudspeakerSystem)
    # Linear parameters (from manufacturer)
    group["Re"] = system.Re
    group["Mm"] = system.Mm
    group["Rm"] = system.Rm
    
    # Bl(d) = Bl0 * (1 - Bl2*d² - Bl4*d⁴) coefficients
    group["Bl0"] = system.Bl0
    group["Bl2"] = system.Bl2
    group["Bl4"] = system.Bl4
    
    # Le(d) = Le0 * (1 + Le1*d + Le2*d²) coefficients
    group["Le0"] = system.Le0
    group["Le1"] = system.Le1
    group["Le2"] = system.Le2
    
    # Km(d) = Km0 * (1 + Km2*d² + Km4*d⁴) coefficients
    group["Km0"] = system.Km0
    group["Km2"] = system.Km2
    group["Km4"] = system.Km4
end

"""
Generate and cache samples for a system in batches.
"""
function generate_system_samples(system_name::String, system::DynamicalSystem, 
                                start_idx::Int, end_idx::Int; h5file::String)
    println("Generating $system_name samples $start_idx-$end_idx...")
    
    # Get current config values
    fs = GLOBAL_FS[]
    duration = GLOBAL_DURATION[]
    n_samples_total = GLOBAL_N_SAMPLES[]
    
    # Create time vector (shared across all samples)
    tspan = (0.0, duration)
    dt = 1.0 / fs
    n_t = Int(round(duration / dt)) + 1
    tvec = collect(range(tspan..., length=n_t))
    
    # Generate samples
    for sample_idx in start_idx:end_idx
        if sample_exists(h5file, system_name, sample_idx)
            @printf("  Sample %d: already exists, skipping\n", sample_idx)
            continue
        end
        
        # Generate unique seed for this sample
        seed = sample_idx * 1000 + Int(system_name[1]) * 100 + Int(system_name[end]) * 10
        
        # Generate input signal
        input_signal = generate_pink_noise(tvec; seed=seed)
        
        # Simulate system
        local states, success, solve_time
        solve_time = @elapsed begin
            states, success = simulate_system(system, input_signal, tvec; tspan=tspan)
        end
        
        if !success
            @warn "Sample $sample_idx failed to solve, skipping"
            continue
        end
        
        # Save to HDF5
        h5open(h5file, "cw") do file
            # Create system group if it doesn't exist
            if !haskey(file, system_name)
                sys_group = create_group(file, system_name)
                # Save system parameters
                params_group = create_group(sys_group, "parameters")
                save_system_params!(params_group, system)
                # Save metadata
                attrs(sys_group)["state_names"] = state_names(system)
                attrs(sys_group)["state_units"] = state_units(system)
                attrs(sys_group)["n_states"] = n_states(system)
                attrs(sys_group)["n_samples"] = n_samples_total
                attrs(sys_group)["duration_s"] = duration
                attrs(sys_group)["sample_rate_hz"] = fs
            end
            
            sys_group = file[system_name]
            
            # Create sample group
            sample_name = @sprintf("sample_%06d", sample_idx)
            sample_group = create_group(sys_group, sample_name)
            
            # Save data as Float64
            sample_group["input_signal"] = Float64.(input_signal)
            sample_group["states"] = Float64.(states)
            
            # Metadata
            attrs(sample_group)["sample_idx"] = sample_idx
            attrs(sample_group)["seed"] = seed
            attrs(sample_group)["solve_time_s"] = solve_time
            attrs(sample_group)["success"] = success
        end
        
        @printf("  Sample %d: ✓ (%.2f s)\n", sample_idx, solve_time)
    end
    
    println("Completed $system_name samples $start_idx-$end_idx")
end

# ============================================================================
# BATCH PROCESSING FUNCTIONS
# ============================================================================

function generate_mass_spring_damper(start_idx::Int, end_idx::Int; h5file::String)
    system = MassSpringDamperSystem()
    generate_system_samples("mass_spring_damper", system, start_idx, end_idx; h5file=h5file)
end

function generate_duffing_oscillator(start_idx::Int, end_idx::Int; h5file::String)
    system = DuffingOscillatorSystem()
    generate_system_samples("duffing_oscillator", system, start_idx, end_idx; h5file=h5file)
end

function generate_linear_loudspeaker(start_idx::Int, end_idx::Int; h5file::String)
    system = LoudspeakerSystem()
    generate_system_samples("linear_loudspeaker", system, start_idx, end_idx; h5file=h5file)
end

function generate_nonlinear_loudspeaker(start_idx::Int, end_idx::Int; h5file::String)
    system = NonlinearLoudspeakerSystem()
    generate_system_samples("nonlinear_loudspeaker", system, start_idx, end_idx; h5file=h5file)
end

# ============================================================================
# MAIN
# ============================================================================

using Dates

function parse_commandline()
    s = ArgParseSettings(description="Generate timeseries dataset for dynamical systems")
    
    @add_arg_table! s begin
        "--systems"
            help = "Comma-separated list of systems to generate (msd,duffing,linear,nonlinear)"
            arg_type = String
            default = "msd,duffing,linear,nonlinear"
        "--duration"
            help = "Duration per sample in seconds"
            arg_type = Float64
            default = 5.0
        "--sample-rate"
            help = "Sample rate in Hz"
            arg_type = Int
            default = 8000
        "--n-samples"
            help = "Number of samples per system"
            arg_type = Int
            default = 128
        "--output"
            help = "Output HDF5 file path"
            arg_type = String
            default = ""
    end
    
    return parse_args(s)
end

function main()
    args = parse_commandline()
    
    # Parse CLI arguments and set global config
    duration_s = args["duration"]
    sample_rate = args["sample-rate"]
    n_samples = args["n-samples"]
    
    # Set global config
    GLOBAL_FS[] = sample_rate
    GLOBAL_DURATION[] = duration_s
    GLOBAL_N_SAMPLES[] = n_samples
    
    output_dir = joinpath(@__DIR__, "../../data")
    mkpath(output_dir)
    h5file = if isempty(args["output"])
        joinpath(output_dir, "timeseries_dataset.h5")
    else
        args["output"]
    end
    
    # Parse systems list
    system_map = Dict(
        "msd" => ("mass_spring_damper", generate_mass_spring_damper),
        "duffing" => ("duffing_oscillator", generate_duffing_oscillator),
        "linear" => ("linear_loudspeaker", generate_linear_loudspeaker),
        "nonlinear" => ("nonlinear_loudspeaker", generate_nonlinear_loudspeaker),
    )
    
    requested_systems = split(args["systems"], ",")
    systems = []
    for sys_key in requested_systems
        sys_key = strip(sys_key)
        if haskey(system_map, sys_key)
            push!(systems, system_map[sys_key])
        else
            @warn "Unknown system '$sys_key', skipping (valid: msd, duffing, linear, nonlinear)"
        end
    end
    
    if isempty(systems)
        error("No valid systems specified")
    end
    
    println("="^70)
    println("GENERATING TIMESERIES DATASET")
    println("="^70)
    println("Systems: ", join([s[1] for s in systems], ", "))
    @printf("Samples per system: %d\n", n_samples)
    @printf("Duration per sample: %.1f s\n", duration_s)
    @printf("Sample rate: %d Hz\n", sample_rate)
    @printf("Batch size: %d\n", BATCH_SIZE)
    println("Solver: AdaptiveRadau")
    @printf("Tolerances: abstol=%.0e, reltol=%.0e\n", ABSTOL, RELTOL)
    println("="^70)
    println()
    
    # Compute time vector
    dt = 1.0 / sample_rate
    n_t = Int(round(duration_s / dt)) + 1
    tspan = (0.0, duration_s)
    tvec = collect(range(tspan..., length=n_t))
    
    # Create HDF5 file with global metadata (only if it doesn't exist)
    if !isfile(h5file)
        h5open(h5file, "w") do file
            attrs(file)["description"] = "Timeseries dataset for dynamical systems"
            attrs(file)["solver"] = "AdaptiveRadau"
            attrs(file)["abstol"] = ABSTOL
            attrs(file)["reltol"] = RELTOL
            attrs(file)["sample_rate_hz"] = sample_rate
            attrs(file)["f_low_hz"] = F_LOW
            attrs(file)["f_high_hz"] = F_HIGH
            attrs(file)["duration_per_sample_s"] = duration_s
            attrs(file)["samples_per_system"] = n_samples
            attrs(file)["created"] = string(now())
            attrs(file)["julia_version"] = string(VERSION)
            attrs(file)["float_precision"] = "Float64"
            
            # Save shared time vector
            file["time"] = Float64.(tvec)
            attrs(file["time"])["description"] = "Shared time vector for all samples"
            attrs(file["time"])["units"] = "s"
        end
    end
    
    # Process each system in batches
    for (system_name, generate_func) in systems
        println("-"^70)
        println("Processing system: $system_name")
        println("-"^70)
        
        # Process in batches of BATCH_SIZE
        for batch_start in 1:BATCH_SIZE:n_samples
            batch_end = min(batch_start + BATCH_SIZE - 1, n_samples)
            @printf("Batch: %d-%d\n", batch_start, batch_end)
            
            generate_func(batch_start, batch_end; h5file=h5file)
            println()
        end
    end
    
    # Print summary
    println("="^70)
    println("DATASET GENERATION COMPLETE")
    println("="^70)
    
    # Count total samples generated
    total_samples = 0
    for (system_name, _) in systems
        n_existing = 0
        for sample_idx in 1:n_samples
            if sample_exists(h5file, system_name, sample_idx)
                n_existing += 1
            end
        end
        println("$system_name: $n_existing/$n_samples samples")
        total_samples += n_existing
    end
    
    println()
    @printf("Total samples: %d/%d\n", total_samples, n_samples * length(systems))
    println("Output file: $h5file")
    
    # Print file size
    file_size = filesize(h5file)
    if file_size > 1e9
        @printf("File size: %.2f GB\n", file_size / 1e9)
    elseif file_size > 1e6
        @printf("File size: %.2f MB\n", file_size / 1e6)
    else
        @printf("File size: %.2f KB\n", file_size / 1e3)
    end
    
    println()
    println("="^70)
    println("DONE")
    println("="^70)
    
    return h5file
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
