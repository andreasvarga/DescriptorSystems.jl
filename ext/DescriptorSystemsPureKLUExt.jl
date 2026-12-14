module DescriptorSystemsPureKLUExt

using LinearAlgebra
using LinearAlgebra: BlasFloat
using SparseArrays
using DescriptorSystems
using PureKLU

# Only handle non-BlasFloat sparse matrices here; BlasFloat uses standard lu(M)
# defined in DescriptorSystems.
function DescriptorSystems._sparse_lu(M::SparseMatrixCSC{T,Ti}) where {T,Ti}
    T <: BlasFloat && return lu(M)
    return PureKLU.klu(M)
end

function DescriptorSystems._sparse_lu!(
    F::PureKLU.KLUFactorization,
    M::SparseMatrixCSC{T,Ti}
) where {T,Ti}
    T <: BlasFloat && return PureKLU.klu!(F, M)
    PureKLU.klu!(F, M)
    return F
end

end