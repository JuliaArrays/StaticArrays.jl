using StaticArrays, Test, LinearAlgebra
using LinearAlgebra: PosDefException

@testset "Cholesky decomposition" begin
    for elty in [Float32, Float64, ComplexF64]
        @testset "1×1" begin
            m = @SMatrix [4.0]
            (c,) = cholesky(m).U
            @test c === 2.0
        end

        @testset "2×2" for i = 1:100
            m_a = randn(elty, 2,2)
            #non hermitian
            @test_throws PosDefException cholesky(SMatrix{2,2}(m_a))
            m_a = m_a*m_a'
            m = SMatrix{2,2}(m_a)
            @test cholesky(Hermitian(m)).U ≈ cholesky(m_a).U
            @test cholesky(Hermitian(m)).L ≈ cholesky(m_a).L
        end

        @testset "3×3" for i = 1:100
            m_a = randn(elty, 3,3)
            #non hermitian
            @test_throws PosDefException cholesky(SMatrix{3,3}(m_a))
            m_a = m_a*m_a'
            m = SMatrix{3,3}(m_a)
            @test cholesky(m).U ≈ cholesky(m_a).U
            @test cholesky(m).L ≈ cholesky(m_a).L
            @test cholesky(Hermitian(m)).U ≈ cholesky(m_a).U
            @test cholesky(Hermitian(m)).L ≈ cholesky(m_a).L
        end
        @testset "4×4" for i = 1:100
            m_a = randn(elty, 4,4)
            #non hermitian
            @test_throws PosDefException cholesky(SMatrix{4,4}(m_a))
            
            m_a = m_a*m_a'
            m = SMatrix{4,4}(m_a)
            @test cholesky(m).L ≈ cholesky(m_a).L
            @test cholesky(m).U ≈ cholesky(m_a).U
            @test cholesky(Hermitian(m)).L ≈ cholesky(m_a).L
            @test cholesky(Hermitian(m)).U ≈ cholesky(m_a).U
        end

        @testset "large (25x25)" begin
            m_a = randn(elty, 25, 25)
            m_a = m_a*m_a'
            m = SMatrix{25,25}(m_a)
            @test cholesky(m).L ≈ cholesky(m_a).L
        end

        @testset "Hermitian uplo" for n in (2, 3, 4, 25)
            m_a = randn(elty, n, n)
            m_a = m_a*m_a'
            # Zero the unused triangle to ensure reading it would give different factors
            m_upper = Hermitian(SMatrix{n,n}(triu(m_a)), :U)
            m_lower = Hermitian(SMatrix{n,n}(tril(m_a)), :L)
            # Use @inferred to ensure uplo handling doesn't introduce type instability
            @test @inferred(cholesky(m_upper)).L ≈ cholesky(m_a).L
            @test @inferred(cholesky(m_upper)).U ≈ cholesky(m_a).U
            @test @inferred(cholesky(m_lower)).L ≈ cholesky(m_a).L
            @test @inferred(cholesky(m_lower)).U ≈ cholesky(m_a).U
        end

        @testset "Inverse" begin
            m_a = randn(elty, 3, 3)
            m_a = m_a*m_a'
            m = SMatrix{3,3}(m_a)
            c = cholesky(m)
            @test (@inferred inv(c)) isa SMatrix{3,3,elty}
            @test inv(c) ≈ SMatrix{3,3}(inv(m_a))
            # Check special case of 2 × 2 inverse that used to trigger an
            # error
            c2 = cholesky(@SMatrix elty[π 3.1; 3.1 12.0])
            d2 = inv(c2)
            @test d2[1,2] == d2[2,1]
        end

        @testset "Division" begin
            m_a = randn(elty, 3, 3)
            m_a = m_a*m_a'
            m = SMatrix{3,3}(m_a)
            c = cholesky(m)
            c_a = cholesky(m_a)
            
            d_a = randn(elty, 3, 3)
            d = SMatrix{3,3}(d_a)

            @test (@inferred c \ d) isa SMatrix{3,3,elty}
            @test c \ d ≈ c_a \ d_a
            @test (@inferred c \ Symmetric(d)) isa SMatrix{3,3,elty}
            @test c \ Symmetric(d) ≈ c_a \ Symmetric(d_a)

            @test (@inferred d / c) isa SMatrix{3,3,elty}
            @test d / c ≈ d_a / c_a
            @test (@inferred Symmetric(d) / c) isa SMatrix{3,3,elty}
            @test Symmetric(d) / c ≈ Symmetric(d_a) / c_a

            v_a = randn(elty, 3)
            v = SVector{3}(v_a)
            @test (@inferred c \ v) isa SVector{3,elty}
            @test c \ v ≈ c_a \ v_a
        end

        @testset "Check" begin
            for i ∈ [1,2,3,7,25]
                x = SVector(ntuple(elty, i))
                psd = x * x'
                if i == 1
                    # [1;;] isn't semidefinite, we need [0;;]
                    psd = zero(psd)
                end
                @test_throws PosDefException cholesky(psd)
                @test !issuccess(cholesky(psd,check=false))
                @test_throws PosDefException cholesky(Hermitian(psd))
                @test !issuccess(cholesky(Hermitian(psd),check=false))

                # When creating an indefinite matrix, we only subtract 0.5I, such that all
                # diagonal entries remain positive (except at i == 1) and indefiniteness
                # must be discovered during the factorization.
                nonpd = psd - elty(1//2)I
                @test_throws PosDefException cholesky(nonpd)
                @test !issuccess(cholesky(nonpd,check=false))
                @test_throws PosDefException cholesky(Hermitian(nonpd))
                @test !issuccess(cholesky(Hermitian(nonpd),check=false))
            end
        end

        if elty <: Complex
            @testset "Imaginary diagonal part" begin
                # The diagonal of Hermitian(A) is real, so imaginary parts of
                # A's diagonal must not affect the factorization
                m = SMatrix{2,2}(elty[4+3im 1+2im; 1-2im 5+7im])
                m_a = Hermitian(Matrix(m))
                @test cholesky(Hermitian(m)).L ≈ cholesky(m_a).L
                @test cholesky(Hermitian(m)).U ≈ cholesky(m_a).U
            end
        end
    end

    @testset "static blockmatrix" for i = 1:10
        m_a = randn(3,3)
        m_a = m_a*m_a'
        m = SMatrix{3,3}(m_a)
        @test_broken cholesky(reshape([m, 0m, 0m, m], 2, 2)) ==
            reshape([chol(m), 0m, 0m, chol(m)], 2, 2)
    end
end

@testset "cholesky! respects selected triangle" begin
    for T in (Float32, Float64, Int, ComplexF32, ComplexF64), uplo in (:U, :L)
        offdiag = T <: Complex ? T(1 + 2im) : T(1)
        parent = [T(30) offdiag; T(2) T(30)]
        # Unused triangle differs, so the parent is not Hermitian.
        @testset "$T $uplo $make" for make in (SMatrix{2,2}, MMatrix{2,2})
            A = make(parent)
            H = Hermitian(A, uplo)
            ref = cholesky(Hermitian(Matrix(A), uplo))
            C = cholesky!(H)
            @test issuccess(C)
            @test C.info == 0
            @test C.uplo == (uplo == :U ? 'U' : 'L')
            @test C.U ≈ ref.U
            @test C.L ≈ ref.L
            @test C.U' * C.U ≈ Matrix(Hermitian(parent, uplo))
            @test issuccess(cholesky!(Hermitian(make(parent), uplo); check=false))
            @test_throws PosDefException cholesky(make(parent))
            # Julia 1.6 only exposes the bare mutating API for StridedMatrix.
            if applicable(cholesky!, make(parent))
                @test_throws PosDefException cholesky!(make(parent))
            end
            B = [T(1) T(2); T(3) T(1)]
            failed = cholesky!(Hermitian(make(B), uplo); check=false)
            @test !issuccess(failed)
            @test failed.info == 2
            @test_throws PosDefException cholesky!(Hermitian(make(B), uplo))
            if T <: Real
                S = Symmetric(make(parent), uplo)
                refS = cholesky(Symmetric(parent, uplo))
                @test cholesky!(S).U ≈ refS.U
                @test !issuccess(cholesky!(Symmetric(make(B), uplo); check=false))
                @test_throws PosDefException cholesky!(Symmetric(make(B), uplo))
            end
        end
    end
end

@testset "cholesky! ignores unused triangle and imaginary diagonal" for uplo in (:U, :L)
    A = ComplexF64[30+3im 1+2im; 1-2im 30+4im]
    expected = cholesky(Hermitian(copy(A), uplo))
    if uplo == :U
        A[2,1] = NaN + NaN*im
    else
        A[1,2] = NaN + NaN*im
    end
    C = cholesky!(Hermitian(MMatrix{2,2}(A), uplo))
    @test C.U ≈ expected.U
    @test C.L ≈ expected.L
end
