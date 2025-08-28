using LinearAlgebra
using StaticArrays

# Atlanta   mean    std     skew    kurtosis
# Max temp  -0.005  1.000   -0.363  2.97
# min temp  0.008   0.949   -0.189  3.15
# solar     0.010   1.010   -0.550  3.46
#
#           r1(j,i) r0(i,j) r1(i,j)
# max-min   0.537   0.687   0.635
# max-solar 0.076   0.235   0.040
# min-solar -0.145  -0.248  -0.106

# serial coeff
# max-min   0.67
# max-solar 0.7
# min-solar 0.24

M0 = SA[
    1       0.687   0.235;
    0.687   1       -0.248;  
    0.235   -0.248  1;
]

M1 = SA[
    0.67    0.537   0.076;
    0.635   0.7     -0.145;
    0.040   -0.106  0.24
]

A = M1 * inv(M0)
BBT = M0 - M1 * inv(M0) * M1'

U, E, V = svd(BBT) # BBT is pos semidef, so V=U
B = U * Diagonal(sqrt.(E))
@assert B*B' ≈ BBT

x_mean = SA[-0.005, 0.008, 0.010]
x_std  = SA[ 1.000, 0.949, 1.010]

x_res = SA[0.0, 0.0, 0.0]

x_res = A * x_res + B * rand(SVector{3})


