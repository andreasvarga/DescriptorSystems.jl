module DescriptorSystemsSLICOTExt

using DescriptorSystems
using DescriptorSystems: gbalqual, dssdata, gir, rcond, _has_slicot
using LinearAlgebra
using LinearAlgebra: BlasInt
using SLICOT_jll

DescriptorSystems._has_slicot(::typeof(SLICOT_jll)) = true

function chkargsok(ret::BlasInt)
    if ret < 0
        throw(ArgumentError("invalid argument #$(-ret) to SLICOT call"))
    end
end

const BlasBool = BlasInt

# Extend the function or dispatch on a specific type/argument
function DescriptorSystems._ghinfnorm_ab13hd!(sys::DescriptorStateSpace{T}; hinfnorm::Bool = false, rtolinf::Real = float(real(T))(0.001), fast::Bool = true, 
                   offset::Real = sqrt(eps(float(real(T)))), atol::Real = zero(float(real(T))), atol1::Real = atol, atol2::Real = atol,  
                   rtol::Real = sys.nx*eps(real(float(one(T))))*iszero(min(atol1,atol2)), prescale = gbalqual(sys) > 10000) where {T <: Float64}
    T <: Float64 || return nothing

    β = abs(offset)
    Ts = abs(sys.Ts)
    disc = !iszero(Ts)

    # quick exit for zero dimensions  
    (sys.nu == 0 || sys.ny == 0) && (return 0., 0.)

    # quick exit in constant case  
    sys.nx == 0 && (return opnorm(sys.D), 0.)


    if disc || sys.E == I || rcond(sys.E) >= sys.nx*eps(float(real(T)))
       # eliminate uncontrollable or unobservable finite eigenvalues
       A, E, B, C, D = dssdata(gir(sys, fast = fast, finite = true, atol1 = atol1, atol2 = atol2, rtol = rtol))
    else
       # eliminate uncontrollable or unobservable eigenvalues 
       A, E, B, C, D = dssdata(gir(sys, fast = fast, noseig = true, atol1 = atol1, atol2 = atol2, rtol = rtol))
    end

    n = size(A,1)

    # quick exit in constant case  
    n == 0 && (return opnorm(D), real(T)(0))


    # check properness in continuous-time case
    disc || E == I || rcond(E) >= n*eps(float(real(T))) || (return Inf, Inf)
    
    # check for poles on the boundary of the stability domain
    E == I ? ft = eigvals(A) : (ft = eigvals(A,E); ft = ft[isfinite.(ft)])
    if disc
        hinfnorm && any(abs.(ft) .> 1-β) && (return Inf, NaN)
        for i = 1:length(ft)
            abs(ft[i]) >= 1-β && abs(ft[i]) <= 1+β && (return Inf, abs(log(complex(ft[i]))/Ts))
        end 
    else
        hinfnorm && any(real.(ft) .> -β) && (return Inf, NaN)
        for i = 1:length(ft)
            real(ft[i]) >= -β && real(ft[i]) <= β && (return Inf, abs(imag(ft[i])))
        end
    end

    # calling the wrapper: no order reduction, no properness check
    dico = Ts == 0. ? 'C' : 'D'
    E == I ? (jobe = 'I'; DE = Matrix{Float64}(undef, 1, 1) ) : (jobe = 'G'; DE = E) 
    equil = prescale ? 'S' : 'N'
    jobd = iszero(D) ? 'Z' : 'D'
    ckprop = 'N'
    reduce = 'N'
    poles = 'A'
    p, m = size(D)
    ranke = n
    fpeak = Ts == 0. ? [0.; 1.] : [rand()*pi; 1.]
    gpeak = Vector{Float64}(undef, 2)
    tol = [rtolinf;-0.5;0.;0.]
    iwarn, info, = ab13hd!(dico, jobe, equil, jobd, ckprop, reduce, poles, n, m, p, ranke, 
                           fpeak, A, DE, B, C, D, gpeak, tol) 
    iszero(info) || error("ab13hd! exited with info = $info (see documentation of SLICOT routine AB13HD)")                        
    if iwarn != 0
        iwarn == 1 && @warn "the descriptor system is singular"                        
        iwarn == 2 && @warn "the descriptor system is improper"  
    end                      
    omega = Ts == 0. ? fpeak[1]/fpeak[2] : fpeak[1]/fpeak[2]/abs(Ts)
    return gpeak[1]/gpeak[2], omega
end
function ab13hd!(dico::AbstractChar, jobe::AbstractChar, equil::AbstractChar, jobd::AbstractChar, 
                 ckprop::AbstractChar, reduce::AbstractChar, poles::AbstractChar, 
                 n::Integer, m::Integer, p::Integer, ranke::Integer, fpeak::AbstractVector{Float64},
                 a::AbstractMatrix{Float64}, de::AbstractMatrix{Float64}, b::AbstractMatrix{Float64}, 
                 c::AbstractMatrix{Float64}, d::AbstractMatrix{Float64}, 
                 gpeak::AbstractVector{Float64}, tol::AbstractVector{Float64})

    lda = max(1,stride(a,2))
    ldde = max(1,stride(de,2))
    ldb = max(1,stride(b,2))
    ldc = max(1,stride(c,2))
    ldd = max(1,stride(d,2))
    nr = Ref{BlasInt}()
    iwarn = Ref{BlasInt}()
    info = Ref{BlasInt}()
    liwork = 2*n + m + p + 13
    iwork = Vector{BlasInt}(undef, liwork)
    ldwork = BlasInt(-1)
    dwork = Vector{Float64}(undef, 1)
    lzwork = BlasInt(-1)
    zwork = Vector{ComplexF64}(undef, 1)
    bwork = Vector{BlasBool}(undef, n)
   
    for iwq in 1:2
        ccall((:ab13hd_, SLICOT_jll.libslicot), Cvoid, 
            (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, # dico, jobe, equil, jobd, ckprop, reduce, poles,
            Ref{BlasInt}, Ref{BlasInt}, Ref{BlasInt}, Ref{BlasInt}, Ptr{Float64}, # n, m, p, ranke, fpeak, 
            Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}, 
            Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}, # a, lda, de, ldde, b, ldb, c, ldc, d, ldd
            Ref{BlasInt}, Ptr{Float64}, Ptr{Float64}, # nr, gpeak, tol, 
            Ptr{BlasInt}, Ptr{Float64}, Ref{BlasInt}, Ptr{ComplexF64}, Ref{BlasInt}, Ptr{BlasBool}, # iwork, dwork, ldwork, zwork, lzwork, bwork
            Ptr{BlasInt}, Ptr{BlasInt}, Clong, Clong, Clong, Clong, Clong, Clong, Clong), 
            dico, jobe, equil, jobd, ckprop, reduce, poles,
            n, m, p, ranke, fpeak, 
            a, lda, de, ldde, b, ldb, c, ldc, d, ldd, 
            nr, gpeak, tol, 
            iwork, dwork, ldwork, zwork, lzwork, bwork, iwarn, info, 1, 1, 1, 1, 1, 1, 1)
        chkargsok(info[])
        if iwq == 1
            ldwork = max(BlasInt(1), BlasInt(dwork[1]))
            resize!(dwork, ldwork)
            lzwork = max(BlasInt(1), BlasInt(real(zwork[1])))
            resize!(zwork, lzwork)
        end
    end

    return iwarn[], info[], nr[]
end

end