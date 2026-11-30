module DescriptorSystemsExponentialUtilitiesExt

using LinearAlgebra
using ExponentialUtilities
using DescriptorSystems

function LinearAlgebra.exp!(A::AbstractMatrix{T}) where {T}
    if T <: LinearAlgebra.BlasFloat
        return invoke(exp!, Tuple{AbstractMatrix}, A)
    end
    return exponential!(A)
end

end