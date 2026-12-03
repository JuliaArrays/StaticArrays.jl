using StaticArrays, Test, LinearAlgebra

# Mutating factorizations may, but need not, use their input as workspace: for static
# matrices, they should give the same result as their non-mutating counterpart.
@testset "Mutating factorizations" begin
    S  = @SMatrix [2.0 1.0; 1.0 3.0]
    Sc = @SMatrix [2.0 1.0im; -1.0im 3.0]

    @testset "eigen!, eigvals!" begin
        for A in (S, MMatrix(S), Symmetric(S), Hermitian(S), Hermitian(Sc))
            E = eigen(A)
            E! = eigen!(copy(A))
            @test E!.values == E.values
            @test E!.vectors == E.vectors
            @test eigvals!(copy(A)) == eigvals(A)
        end
        # keyword arguments are passed on
        @test eigen!(copy(S); permute = false).values == eigen(S; permute = false).values
        @test eigvals!(MMatrix(S); scale = false) == eigvals(S; scale = false)
    end

    @testset "svd!, svdvals!" begin
        for A in (S, MMatrix(S), Sc)
            F = svd(A)
            F! = svd!(copy(A))
            @test F!.U == F.U
            @test F!.S == F.S
            @test F!.Vt == F.Vt
            @test svdvals!(copy(A)) == svdvals(A)
        end
        @test svd!(copy(S); full = true).U == svd(S; full = true).U
    end

    @testset "lu!" begin
        for A in (S, Symmetric(S), Hermitian(S), Hermitian(Sc))
            F = lu(A)
            for F! in (lu!(A), lu!(A, Val(true)), lu!(A; check = false))
                @test F!.L == F.L
                @test F!.U == F.U
                @test F!.p == F.p
            end
            @test lu!(A, Val(false)).U == lu(A, Val(false)).U
            @static if isdefined(LinearAlgebra, :PivotingStrategy)
                @test lu!(A, RowMaximum()).U == lu(A, RowMaximum()).U
                @test lu!(A, NoPivot()).U == lu(A, NoPivot()).U
            end
        end
        # mutable static matrices are left to LinearAlgebra's in-place algorithm
        @test !any(m -> m.module === StaticArrays, methods(lu!, (MMatrix{2,2,Float64,4},)))
    end

    @testset "qr!" begin
        F = qr(S)
        F! = qr!(S)
        @test F!.Q == F.Q
        @test F!.R == F.R
        @test qr!(S, Val(true)).R == qr(S, Val(true)).R
        @test qr!(S, Val(false)).R == qr(S, Val(false)).R
        @static if isdefined(LinearAlgebra, :PivotingStrategy)
            @test qr!(S, ColumnNorm()).R == qr(S, ColumnNorm()).R
            @test qr!(S, NoPivot()).R == qr(S, NoPivot()).R
        end
        @test !any(m -> m.module === StaticArrays, methods(qr!, (MMatrix{2,2,Float64,4},)))
    end
end
