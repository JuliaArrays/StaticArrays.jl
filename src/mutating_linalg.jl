# Mutating ("in-place") factorizations such as `eigen!` and `lu!` are allowed to use their
# input as workspace, but are not required to. Generic code calls them to save an
# allocation, so they must work for static matrices too: forward them to the corresponding
# non-mutating StaticArrays method.
#
# We only forward input types for which StaticArrays implements the non-mutating method
# itself. For other types (e.g., `UpperTriangular{<:Any,<:SMatrix}`), the non-mutating
# method is LinearAlgebra's generic one, which copies its input and calls the mutating
# method on that copy; depending on the Julia version, that copy may be static again, so
# forwarding would recurse indefinitely.

# `eigen!`, `eigvals!`, `svd!`, `svdvals!`: LinearAlgebra has no generic fallback for these
# (only LAPACK-backed methods for strided matrices), so the MethodError hits mutable and
# immutable static matrices alike.
# (complex `Symmetric` matrices are excluded: StaticArrays' `eigvals` does not support them)
const StaticMatrixOrHermSym = Union{
    StaticMatrix,
    LinearAlgebra.RealHermSymComplexHerm{<:Real,<:StaticMatrix}
}
@inline LinearAlgebra.eigen!(A::StaticMatrixOrHermSym; kws...) = eigen(A; kws...)
@inline LinearAlgebra.eigvals!(A::StaticMatrixOrHermSym; kws...) = eigvals(A; kws...)
@inline LinearAlgebra.svd!(A::StaticMatrix; kws...) = svd(A; kws...)
@inline LinearAlgebra.svdvals!(A::StaticMatrix) = svdvals(A)

# `lu!`, `qr!`: LinearAlgebra's generic fallbacks already work in place on mutable static
# matrices (on recent Julia versions), so we only forward the immutable ones, which they
# would fail to `setindex!` into.
# The `pivot` argument is typed with each pivot type that the non-mutating method accepts,
# rather than left untyped: LinearAlgebra's generic `lu!(::AbstractMatrix, pivot::<type>)`
# and `qr!(::AbstractMatrix, pivot::<type>)` methods are more specific in `pivot`, so an
# untyped `pivot` would be ambiguous with them (the same holds for `lu` and `qr`, see
# lu.jl and qr.jl). `NoPivot` etc. only exist on Julia ≥ 1.7.
const SMatrixOrHermSym = Union{
    SMatrix,
    Symmetric{<:Any,<:SMatrix},
    Hermitian{<:Any,<:SMatrix}
}
@inline LinearAlgebra.lu!(A::SMatrixOrHermSym; kws...) = lu(A; kws...)
@inline LinearAlgebra.qr!(A::SMatrix) = qr(A)
let has_strategies = isdefined(LinearAlgebra, :PivotingStrategy)
    lu_pivots = has_strategies ? (:(Val{true}), :(Val{false}), :NoPivot, :RowMaximum) :
                                 (:(Val{true}), :(Val{false}))
    qr_pivots = has_strategies ? (:(Val{true}), :(Val{false}), :NoPivot, :ColumnNorm) :
                                 (:(Val{true}), :(Val{false}))
    for pv in lu_pivots
        @eval @inline function LinearAlgebra.lu!(A::SMatrixOrHermSym, pivot::$pv; kws...)
            lu(A, pivot; kws...)
        end
    end
    for pv in qr_pivots
        @eval @inline LinearAlgebra.qr!(A::SMatrix, pivot::$pv) = qr(A, pivot)
    end
end
