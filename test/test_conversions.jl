module Test_conversions

using DescriptorSystems
using LinearAlgebra
using Polynomials
using Test
using SparseArrays
using JLD2
using GenericLinearAlgebra
using GenericSchur
using ExponentialUtilities
using PureKLU


println("Test_conversions")

@testset "gbilin" begin

s = rtf('s'); # define the complex variable s
Gc = [s^2 s/(s+1); 0 1/s] # define the 2-by-2 improper Gc(s)
@time sysc = dss(Gc);            # build continuous-time descriptor system realization
g = (s+0.01)/(1+0.01*s); 

@time syst, = gbilin(sysc,g,atol = 1.e-7,minimal=true); 

@test opnorm(evalfr(sysc-syst,1)) < 1.e-7
# compute the ν-gap
@time nugap = gnugap(sysc,syst,atol=1.e-4)[1];
@test nugap < 0.02


z = rtf('z');
Gd = [z^2 z/(z-2); 0 1/z]     # define the 2-by-2 improper Gd(z)
@time syst, = gbilin(dss(Gd),rtfbilin("cayley")[2],atol=1.e-7,minimal = true); 
@time sysi, = gbilin(syst,rtfbilin("c2d")[1],atol = 1.e-7,minimal = true); 

@test ghinfnorm(gminreal(dss(Gd)-sysi,atol=1.e-7))[1] < 1.e-7

for Ty in (Float64,Complex{Float64},BigFloat,Complex{BigFloat})

type = "c2d"; 
sys = rss(T = Ty, 3,2,3); 
@time g, ginv = rtfbilin(type,T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "c2d"; 
sys = rdss(T = Ty, 3,2,3); 
@time g, ginv = rtfbilin(type,T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "cayley"; 
sys = rss(T = Ty, 3,2,3,disc = true); 
@time g, ginv = rtfbilin(type,T = Ty)
@time syst, g1 = gbilin(sys,ginv,atol=1.e-7); 
@time sysi, gi1 = gbilin(syst,g,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && g1 == g && ginv == gi1

type = "cayley"; 
sys = rdss(T = Ty, 3,2,3,disc = true); 
@time g, ginv = rtfbilin(type,T = Ty)
@time syst, g1 = gbilin(sys,ginv,atol=1.e-7); 
@time sysi, gi1 = gbilin(syst,g,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && g1 == g && ginv == gi1

type = "tustin"; 
sys = rss(T = Ty, 3,2,3); 
@time g, ginv = rtfbilin(type,Ts=0.1,T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1


type = "lft"; 
sys = rss(T = Ty, 3,2,3); 
val = rand(Ty,4)
@time g, ginv = rtfbilin(type,a=val[1],b=val[2],c=val[3],d=val[4],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "lft"; 
sys = rss(T = Ty, 3,2,3,disc=true); 
val = rand(Ty,4)
@time g, ginv = rtfbilin(type,Ts=1, Tsi=1, a=val[1],b=val[2],c=val[3],d=val[4],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "lft"; 
sys = rss(T = Ty, 3,2,3,disc=true); 
val = rand(Ty,4)
@time g, ginv = rtfbilin(type,Ts=0, Tsi=-1, a=val[1],b=val[2],c=val[3],d=val[4],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "lft"; 
sys = rss(T = Ty, 3,2,3,disc=false); 
val = rand(Ty,4)
@time g, ginv = rtfbilin(type,Ts=-1, Tsi=0, a=val[1],b=val[2],c=val[3],d=val[4],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "lft"; 
sys = rss(T = Ty, 3,2,3,disc=false); 
val = rand(Ty,2)
@time g, ginv = rtfbilin(type,Ts=-1, Tsi=0, a=val[1],b=val[2],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi ≈ ginv && g ≈ g1

type = "lft"; 
sys = rdss(T = Ty, 3,2,3); 
val = rand(Ty,4)
g, ginv = rtfbilin(type,a=val[1],b=val[2],c=val[3],d=val[4],T = Ty)
syst, gi = gbilin(sys,g,atol=1.e-7); 
sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "lft"; 
sys = rdss(T = Ty, 3,2,3); 
val = rand(Ty,2)
@time g, ginv = rtfbilin(type,a=val[1],b=val[2],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi ≈ ginv && g ≈ g1

type = "lft"; 
sys = rdss(T = Ty, 3,2,3,disc=true); 
val = rand(Ty,4)
@time g, ginv = rtfbilin(type,Ts=1, Tsi=1, a=val[1],b=val[2],c=val[3],d=val[4],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7) 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "lft"; 
sys = rdss(T = Ty, 3,2,3,disc=true); 
val = rand(4)
@time g, ginv = rtfbilin(type,Ts=0, Tsi=-1, a=val[1],b=val[2],c=val[3],d=val[4],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

type = "lft"; 
sys = rdss(T = Ty, 3,2,3,disc=false); 
val = rand(Ty,4)
@time g, ginv = rtfbilin(type,Ts=-1, Tsi=0, a=val[1],b=val[2],c=val[3],d=val[4],T = Ty)
@time syst, gi = gbilin(sys,g,atol=1.e-7); 
@time sysi, g1 = gbilin(syst,ginv,atol=1.e-7); 
@test iszero(sys-sysi,atol=1.e-7) && gi == ginv && g == g1

end #Ty
end # gbilin

@testset "c2d - descriptor systems" begin

a = [-4 -2;1 0]; b = [2;0]; c = [0.5 1]; d = [0]; x0 = [1,2]; u0 = [1];
sysc = dss(a,b,c,d);
@time sysd, xd0, Mx, Mu = c2d(sysc,1; x0 = [1,2], u0 = [1], state_mapping = true); 
EAt = exp(a); 
@test dcgain(sysd) ≈ dcgain(sysc) && sort(gpole(sysd)) ≈ sort(exp.(gpole(sysc))) && 
      sysd.A ≈ EAt && sysd.B ≈ a\(EAt-I)*b && x0 ≈ Mx*xd0+Mu*u0
@time sysd_foh, xd0, Mx, Mu = c2d(sysc,1,"foh"; x0, u0, state_mapping = true); 
@test dcgain(sysd_foh) ≈ dcgain(sysc) && x0 ≈ Mx*xd0+Mu*u0
@time sysd_imp, xd0, Mx, Mu = c2d(sysc,1,"impulse"; x0, u0, state_mapping = true); 
@test sort(gpole(sysd_imp)) ≈ sort(exp.(gpole(sysc))) && x0 ≈ Mx*xd0+Mu*u0
@time sysd1, xd1, Mx1, Mu1 = c2d(sysc,1,"tustin"; x0, u0, standard = true, state_mapping = true)
@time sysd2, xd2, Mx2, Mu2 = c2d(sysc,1,"tustin"; x0, u0, standard = false, state_mapping = true)
syst = gbilin(sysc,rtfbilin("Tustin"; Ts = 1)[1])[1] 
@test iszero(sysd1 - sysd2, atol=1.e-7) && iszero(sysd1-syst, atol=1.e-7) &&
      xd1-xd2 ≈ (sysd2.E-I)*x0 && x0 ≈ [Mx1 Mu1]*[xd1;u0] && x0 ≈ [Mx2 Mu2]*[xd2;u0]

@time sysd1, xd1, Mx1, Mu1 = c2d(sysc,1,"tustin"; prewarp_freq=1, x0, u0, standard = true, state_mapping = true)
@time sysd2, xd2, Mx2, Mu2 = c2d(sysc,1,"tustin"; prewarp_freq=1, x0, u0, standard = false, state_mapping = true)
syst = gbilin(sysc,rtfbilin("Tustin"; Ts = 1, prewarp_freq=1)[1])[1] 
@test gnrank(sysd1 - sysd2, atol=1.e-7) == 0 && iszero(sysd1-syst, atol=1.e-7) && xd1-xd2 ≈ (sysd2.E-I)*x0 &&
      evalfr(sysc,fval=1) ≈ evalfr(sysd1,fval=1) && evalfr(sysc,fval=1) ≈ evalfr(sysd2,fval=1)  && 
      x0 ≈ [Mx1 Mu1]*[xd1;u0] && x0 ≈ [Mx2 Mu2]*[xd2;u0]

# extended precision test      
a = BigFloat[-4 -2;1 0]; b = [2;0]; c = [0.5 1]; d = [0]; x0 = [1,2]; u0 = [1];
sysc = dss(a,b,c,d);
@time sysd, xd0, Mx, Mu = c2d(sysc,1; x0 = [1,2], u0 = [1], state_mapping = true); 
EAt = exp(a); 
@test dcgain(sysd) ≈ dcgain(sysc) && sort(gpole(sysd)) ≈ sort(exp.(gpole(sysc))) && 
      sysd.A ≈ EAt && sysd.B ≈ a\(EAt-I)*b && x0 ≈ Mx*xd0+Mu*u0
@time sysd_foh, xd0, Mx, Mu = c2d(sysc,1,"foh"; x0, u0, state_mapping = true); 
@test dcgain(sysd_foh) ≈ dcgain(sysc) && x0 ≈ Mx*xd0+Mu*u0
@time sysd_imp, xd0, Mx, Mu = c2d(sysc,1,"impulse"; x0, u0, state_mapping = true); 
@test sort(gpole(sysd_imp)) ≈ sort(exp.(gpole(sysc))) && x0 ≈ Mx*xd0+Mu*u0
@time sysd1, xd1, Mx1, Mu1 = c2d(sysc,1,"tustin"; x0, u0, standard = true, state_mapping = true)
@time sysd2, xd2, Mx2, Mu2 = c2d(sysc,1,"tustin"; x0, u0, standard = false, state_mapping = true)
syst = gbilin(sysc,rtfbilin("Tustin"; Ts = 1)[1])[1] 
@test iszero(sysd1 - sysd2, atol=1.e-7) && iszero(sysd1-syst, atol=1.e-7) &&
      xd1-xd2 ≈ (sysd2.E-I)*x0 && x0 ≈ [Mx1 Mu1]*[xd1;u0] && x0 ≈ [Mx2 Mu2]*[xd2;u0]

@time sysd1, xd1, Mx1, Mu1 = c2d(sysc,1,"tustin"; prewarp_freq=1, x0, u0, standard = true, state_mapping = true)
@time sysd2, xd2, Mx2, Mu2 = c2d(sysc,1,"tustin"; prewarp_freq=1, x0, u0, standard = false, state_mapping = true)
syst = gbilin(sysc,rtfbilin("Tustin"; Ts = 1, prewarp_freq=1)[1])[1] 
@test gnrank(sysd1 - sysd2, atol=1.e-7) == 0 && iszero(sysd1-syst, atol=1.e-7) && xd1-xd2 ≈ (sysd2.E-I)*x0 &&
      norm(evalfr(sysc,fval=1) - evalfr(sysd1,fval=1)) < 1.e-10 && 
      norm(evalfr(sysc,fval=1) - evalfr(sysd2,fval=1)) < 1.e-10  && 
      x0 ≈ [Mx1 Mu1]*[xd1;u0] && x0 ≈ [Mx2 Mu2]*[xd2;u0]
      

@test_throws ErrorException c2d(sysc,1,"Euler")

a = [-4 -2;1 0]; b = [2;0]; c = [0.5 1]; d = [0]; e = [1 2; 3 0]; x0 = [1,2]; u0 = [1];  
sysc = dss(a,e,b,c,d);
@time sysd, xd0, Mx, Mu = c2d(sysc,1; x0, u0, state_mapping = true); 
a1, e1, b1, c1, d1 = dssdata(sysc);
EAt = exp(e1\a1); 
@test dcgain(sysd) ≈ dcgain(sysc) && sort(gpole(sysd)) ≈ sort(exp.(gpole(sysc))) && 
      sysd.A ≈ EAt && sysd.B ≈ (e1\a1)\(EAt-I)*(e1\b1) && x0 ≈ Mx*xd0+Mu*u0

a = [-4 -2;1 0]; b = [2;0]; c = [0.5 1]; d = [0]; e = [1 2; 0 0]; x0 = [1,2]; u0 = [1];  
sysc = dss(a,e,b,c,d);
@time sysd, xd0, Mx, Mu = c2d(sysc,1; x0, u0, state_mapping = true, simple_infeigs = false); 
@test norm(Mx*xd0+Mu*u0 - x0) > 0.001

x0 = Mx*xd0+Mu*u0;
@time sysd, xd1, Mx, Mu = c2d(sysc,1; x0, u0, state_mapping = true, simple_infeigs = false); 
@test norm(Mx*xd1+Mu*u0 - x0) < 0.001

@time sysd, xd0, Mx, Mu = c2d(sysc,1; x0, u0, state_mapping = true, simple_infeigs = true); 
@test norm(Mx*xd0+Mu*u0 - x0) > 0.001

x0 = Mx*xd0+Mu*u0;
@time sysd, xd1, Mx, Mu = c2d(sysc,1; x0, u0, state_mapping = true, simple_infeigs = true); 
@test norm(Mx*xd1+Mu*u0 - x0) < 0.001

a = [-4 -2;1 0]; b = [2;1]; c = [0.5 1]; d = [0]; e = [1 2; 0 0]; x0 = [1,2]; u0 = [1];  
sysc = dss(a,e,b,c,d);
@time sysd, xd0, Mx, Mu = c2d(sysc,1; x0, u0, state_mapping = true); 
a1, e1, b1, c1, d1 = dssdata(gir(sysc,contr=false,obs=false,noseig=true));
EAt = exp(e1\a1); 
@test dcgain(sysd) ≈ dcgain(sysc) && sort(gpole(sysd)) ≈ sort(exp.(gpole(sysc))) && 
      sysd.A ≈ EAt && sysd.B ≈ (e1\a1)\(EAt-I)*(e1\b1) && x0 ≈ Mx*xd0+Mu*u0
@time sysd_foh, xd0, Mx, Mu = c2d(sysc,1,"foh"; x0, u0, state_mapping = true); 
@test dcgain(sysd_foh) ≈ dcgain(sysc) && x0 ≈ Mx*xd0+Mu*u0
@time sysd_imp, xd0, Mx, Mu = c2d(sysc,1,"impulse"; x0, u0, state_mapping = true); 
@test sort(gpole(sysd_imp)) ≈ sort(exp.(gpole(sysc))) && x0 ≈ Mx*xd0+Mu*u0

@time sysd1, xd1, Mx1, Mu1 = c2d(sysc,1,"tustin"; x0, u0, standard = true, state_mapping = true)
@time sysd2, xd2, Mx2, Mu2 = c2d(sysc,1,"tustin"; x0, u0, standard = false, state_mapping = true)
syst = gbilin(sysc,rtfbilin("Tustin"; Ts = 1)[1])[1] 
@test iszero(sysd1 - sysd2, atol=1.e-7) && iszero(sysd1-syst, atol=1.e-7) &&
      xd1-xd2 ≈ (sysd2.E-I)*x0 && x0 ≈ [Mx1 Mu1]*[xd1;u0] && x0 ≈ [Mx2 Mu2]*[xd2;u0]

@time sysd1, xd1, Mx1, Mu1 = c2d(sysc,1,"tustin"; prewarp_freq=1, x0, u0, standard = true, state_mapping = true)
@time sysd2, xd2,Mx2, Mu2 = c2d(sysc,1,"tustin"; prewarp_freq=1, x0, u0, standard = false, state_mapping = true)
syst = gbilin(sysc,rtfbilin("Tustin"; Ts = 1, prewarp_freq=1)[1])[1] 
@test iszero(sysd1 - sysd2, atol=1.e-7) && iszero(sysd1-syst, atol=1.e-7) &&
      evalfr(sysc,fval=1) ≈ evalfr(sysd1,fval=1) && evalfr(sysc,fval=1) ≈ evalfr(sysd2,fval=1) && 
      x0 ≈ [Mx1 Mu1]*[xd1;u0] && x0 ≈ [Mx2 Mu2]*[xd2;u0]

a = [-4 -2;1 0]; b = [2;0]; c = [0.5 1]; d = [0]; e = [0 0; 0 0]; x0 = [1,2]; u0 = [1];  
sysc = dss(a,e,b,c,d);
@time sysd, xd0, Mx, Mu = c2d(sysc,1; x0, u0, state_mapping = true, simple_infeigs = true); 
@test norm(Mx*xd0+Mu*u0 - x0) > 0.001
x0 = Mx*xd0+Mu*u0;
@time sysd, xd1, Mx, Mu = c2d(sysc,1; x0, u0, state_mapping = true, simple_infeigs = true); 
@test norm(Mx*xd1+Mu*u0 - x0) < 0.001

end # c2d

@testset "c2d - rational transfer functions" begin

s = rtf('s'); z = rtf('z',Ts=1);
rc = 1/s;

rd1 = 1/(z-1);
@time rd = c2d(rc, 1, "zoh"); 
@test rd1 ≈ rd

rd2 = 0.5*(z+1)/(z-1);
@time rd = c2d(rc, 1, "foh"); 
@test rd2 ≈ rd

rd3 = z/(z-1);
@time rd = c2d(rc, 1, "impulse"); 
@test rd3 ≈ rd

rd4 = 0.5*(z+1)/(z-1);
@time rd = c2d(rc, 1, "tustin"); 
@test rd4 ≈ rd

rd5 = 1.0001/(z-1);
@time rd = c2d(rc, 1, "matched"); 
@test norm((rd5-rd).num.coeffs,Inf) < 0.001


rc = 1/(s+1); 

z1 = exp(-1);
rd1 = (1-z1)/(z-z1);
@time rd = c2d(rc, 1, "zoh"); 
@test rd1 ≈ rd

z2 = 1-2*z1;
rd2 = (z1*z+z2)/(z-z1); 
@time rd = c2d(rc, 1, "foh"); 
@test rd2 ≈ rd

rd3 = z/(z-z1);
@time rd = c2d(rc, 1, "impulse"); 
@test rd3 ≈ rd

rd4 = 1/3*(z+1)/(z-1/3);
@time rd = c2d(rc, 1, "tustin"); 
@test rd4 ≈ rd

rd5 = (1-z1)/(z-z1);
@time rd = c2d(rc, 1, "matched"); 
@test rd5 ≈ rd

rc = s+1; 

rd4 = (3*z-1)/(z+1);
@time rd = c2d(rc, 1, "tustin"); 
@test rd4 ≈ rd

z1 = exp(-1);
k1 = 1/(1-z1); 
rd5 = k1*(z-z1);
@time rd = c2d(rc, 1, "matched"); 
@test rd5 ≈ rd

s = rtf('s'); 
Gc = [s^2 s/(s+1); 0 1/s]
@time Gd = c2d(Gc, 1, "matched");
@test [exp.(v) for v in gzero.(Gc)] ≈ gzero.(Gd) &&
       [exp.(v) for v in gpole.(Gc)] ≈ gpole.(Gd) &&
       dcgain(Gd) ≈ dcgain(Gc)

s = rtf(BigFloat,'s'); 
Gc = [s^2 s/(s+1); 0 1/s]
@time Gd = c2d(Gc, 1, "matched");
atol = 100*sqrt(eps(BigFloat));
@test isapprox([exp.(v) for v in gzero.(Gc)], gzero.(Gd); atol) &&
      isapprox([exp.(v) for v in gpole.(Gc)], gpole.(Gd); atol) &&
       dcgain(Gd) ≈ dcgain(Gc)

end 

@testset "dss2pm & dss2rm" begin

# Example 3: P = [λ^2 λ; λ 1] DeTeran, Dopico, Mackey, ELA 2009
λ = Polynomial([0,1],:s)
P = [λ^2 λ; λ 1]
@test all(P .≈ dss2pm(dss(P)))    
@test all(P .≈ dss2rm(dss(P)))  

λ = Polynomial(BigFloat[0,1],:s)
P = [λ^2 λ; λ 1]
@test all(P .≈ dss2pm(dss(P)))    
@test all(P .≈ dss2rm(dss(P)))  

z = rtf('z')
@test_throws ErrorException dss2pm(dss(z+1/z))

s = Polynomial([0, 1],:s);
R = rtf.([s^2+3*s+3 1; -1 2*s^2+7*s+4] .// [(s+1)^2 s+2; (s+1)^3 (s+1)*(s+2)]);
@test all(R .≈ dss2rm(dss(R))) 

s = Polynomial(BigFloat[0, 1],:s);
R = rtf.([s^2+3*s+3 1; -1 2*s^2+7*s+4] .// [(s+1)^2 s+2; (s+1)^3 (s+1)*(s+2)]);
@test all(R .≈ dss2rm(dss(R))) 

end # dss2pm & dss2rm

@testset "gprescale" begin

# example in https://github.com/andreasvarga/MatrixPencils.jl/issues/12

A = [-6.537773175952662 0.0 0.0 0.0 -9.892378564622923e-9 0.0; 
     0.0 -6.537773175952662 0.0 0.0 0.0 -9.892378564622923e-9; 
     2.0163803998106024e8 2.0163803998106024e8 -0.006223894167415392 -1.551620418759878e8 0.002358202548321148 0.002358202548321148;
     0.0 0.0 5.063545034365582e-9 -0.4479539754649166 0.0 0.0; 
     -2.824060629317756e8 2.0198389074625736e8 -0.006234569427701143 -1.5542817673286995e8 -0.7305736722226711 0.0023622473513548576; 
     2.0198389074625736e8 -2.824060629317756e8 -0.006234569427701143 -1.5542817673286995e8 0.0023622473513548576 -0.7305736722226711];

B = [0.004019511633336128; 0.004019511633336128; 0.0; 0.0; 297809.51426114445; 297809.51426114445]

C = [0.0 0.0 0.0 1.0 0.0 0.0]

sys = dss(A,B,C,0)
sysb = dss(dssdata(BigFloat,sys)...)
@time sys_scaled, D1, D2 = gprescale(sys);
ev = gpole(sys); evs = gpole(sys_scaled); 
@test iszero(sys_scaled-sys) && sort(real(ev)) ≈ sort(real(evs)) && sort(imag(ev)) ≈ sort(imag(evs)) 
@test sys_scaled.A == D1*sys.A*D2 && sys_scaled.B == D1*sys.B && sys_scaled.C == sys.C*D2
@test gbalqual(sys) > 100000*gbalqual(sys_scaled)

@time sysb_scaled, D1, D2 = gprescale(sysb);
ev = gpole(sysb); evs = gpole(sysb_scaled); 
@test iszero(sysb_scaled-sysb) && sort(real(ev)) ≈ sort(real(evs)) && sort(imag(ev)) ≈ sort(imag(evs)) 
@test sysb_scaled.A == D1*sysb.A*D2 && sysb_scaled.B == D1*sysb.B && sysb_scaled.C == sysb.C*D2
@test gbalqual(sysb) > 100000*gbalqual(sysb_scaled)


@time sys_scaled, D1, D2 = gprescale(sys,withB = false, withC = false);
evs = gpole(sys_scaled); 
@test iszero(sys_scaled-sys) && sort(real(ev)) ≈ sort(real(evs)) && sort(imag(ev)) ≈ sort(imag(evs)) 
@test sys_scaled.A == D1*sys.A*D2 && sys_scaled.B == D1*sys.B && sys_scaled.C == sys.C*D2
@test gbalqual(sys) > 100000*gbalqual(sys_scaled)

@time sysb_scaled, D1, D2 = gprescale(sysb,withB = false, withC = false);
evs = gpole(sysb_scaled); 
@test iszero(sysb_scaled-sysb) && sort(real(ev)) ≈ sort(real(evs)) && sort(imag(ev)) ≈ sort(imag(evs)) 
@test sysb_scaled.A == D1*sysb.A*D2 && sysb_scaled.B == D1*sysb.B && sysb_scaled.C == sys.C*D2
@test gbalqual(sysb) > 100000*gbalqual(sysb_scaled)



sys1, sys2 = gsdec(sys_scaled,job="stable"); 
@test iszero(sys-sys1-sys2,atol=1.e-7) && iszero(sys2,atol=1.e-7)
sysb1, sysb2 = gsdec(sysb_scaled,job="stable"); 
@test iszero(sysb-sysb1-sysb2,atol=1.e-7) && iszero(sysb2,atol=1.e-7)

sys1, sys2 = gsdec(sys,prescale = true, job="stable"); 
@test iszero(sys-sys1-sys2,atol=1.e-7) && iszero(sys2,atol=1.e-7)
sysb1, sysb2 = gsdec(sysb,prescale = true, job="stable"); 
@test iszero(sysb-sysb1-sysb2,atol=1.e-7) && iszero(sysb2,atol=1.e-7)

sys1, sys2 = gsdec(sys,job="stable"); 
@test iszero(sys-sys1-sys2,atol=1.e-7) && iszero(sys2,atol=1.e-7)
sysb1, sysb2 = gsdec(sysb,job="stable"); 
@test iszero(sysb-sysb1-sysb2,atol=1.e-7) && iszero(sysb2,atol=1.e-7)



sysr = gminreal(sys_scaled)
@test iszero(sys-sysr) && iszero(sys1-sysr)
sysrb = gminreal(sysb_scaled)
@test iszero(sysb-sysrb) && iszero(sysb1-sysrb)


sysr = gminreal(sys; prescale = true)
@test iszero(sys-sysr) && iszero(sys1-sysr)
sysrb = gminreal(sysb; prescale = true)
@test iszero(sysb-sysrb) && iszero(sysb1-sysrb)


sysr = gminreal(sys)
@test iszero(sys-sysr) && iszero(sys1-sysr)


n = 10; m = 3; p = 2; k = 10
T = rand(n,n);
T[1, 2 : n] = 10^(k)*T[1, 2 : n]
T[4:n, 3] = 10^(k)*T[4:n, 3]
D = round.(Int,1. ./ rand(n))
A = T*Diagonal(D); E = T;
ev = eigvals(A,E)
@test !(sort(ev,by=real) ≈ sort(D))

B = rand(n,m); B[1,:] = 10^(k)*B[1,:]; 
C = rand(p,n); C[:, 3] = 10^(k)*C[:, 3];

sys = dss(A,E,B,C,0)

@time sys_scaled, D1, D2 = gprescale(sys);
@test iszero(sys_scaled-sys) && sort(D) ≈ sort(gpole(sys_scaled),by=real) 
@test sys_scaled.A == D1*sys.A*D2 && sys_scaled.E == D1*sys.E*D2 && 
      sys_scaled.B == D1*sys.B && sys_scaled.C == sys.C*D2
@test gbalqual(sys) > 100000*gbalqual(sys_scaled)

@time sys_scaled, D1, D2 = gprescale(sys,withB = false, withC = false);
@test iszero(sys_scaled-sys) && sort(D) ≈ sort(gpole(sys_scaled),by=real) 
@test sys_scaled.A == D1*sys.A*D2 && sys_scaled.B == D1*sys.B && sys_scaled.C == sys.C*D2
@test gbalqual(sys) > 100000*gbalqual(sys_scaled)


end

@testset "Sparse models" begin

# sparse models 
cd(joinpath(pkgdir(DescriptorSystems), "test"))
A, E, B, C, D = load("mirror315.jld2","A","E","B","C","D");
#sysc = dss(sparse(A-0.0001*E),sparse(E),sparse(B),sparse(C),sparse(D));
sysc = dss(sparse(A),sparse(E),sparse(B),sparse(C),sparse(D));
x0 = rand(315); u0 = rand(2);
@time sysd, xd0, Mx, Mu = c2d(sysc,.1; x0, u0, state_mapping = true); 
#@test norm(dcgain(sysd) - dcgain(sysc),Inf) < 1.e-5
@test norm(Mx*xd0+Mu*u0 - x0) < 0.001
prewarp_freq = 0.01
@time sysd, = c2d(sysc,.1; prewarp_freq); 
@test norm(evalfr(sysd,fval = prewarp_freq) - evalfr(sysc,fval = prewarp_freq),Inf) < 1.e-5

@time sys_scaled, D1, D2 = gprescale(sysc, withB = false, withC = false);
@test sys_scaled.A == D1*sysc.A*D2 && sys_scaled.B == D1*sysc.B && sys_scaled.C == sysc.C*D2
@test sys_scaled != sysc && iszero(sysc-sys_scaled)
@test gbalqual(sysc) > gbalqual(sys_scaled)

type = "cayley"; 
@time g, ginv1 = rtfbilin(type)
@time syst, g1 = gbilin(sysd,ginv1); 
@time sysi, gi1 = gbilin(syst,g1); 
@test iszero(sysd-sysi,atol=1.e-7) && iszero(g-g1) && ginv1 == gi1

type = "tustin"; 
@time g, ginv1 = rtfbilin(type,Ts=0.1)
@time syst, gi = gbilin(sysc,g); 
@test iszero(syst-sysd)

syscb = dss(dssdata(BigFloat,sysc)...);
x0 = rand(BigFloat,315); u0 = rand(BigFloat,2);
@time sysdb, xd0b, Mxb, Mub = c2d(syscb,.1; x0, u0, state_mapping = true); 
#@test norm(dcgain(sysdb) - dcgain(syscb),Inf) < 1.e-5
@test norm(Mxb*xd0b+Mub*u0 - x0) < 0.001
prewarp_freq = big(0.01)
@time sysdb, = c2d(syscb,big(.1); prewarp_freq); 
@test norm(evalfr(sysdb,fval = prewarp_freq) - evalfr(syscb,fval = prewarp_freq),Inf) < 1.e-5

@time sysb_scaled, D1, D2 = gprescale(syscb, withB = false, withC = false);
@test sysb_scaled.A == D1*syscb.A*D2 && sysb_scaled.B == D1*syscb.B && sysb_scaled.C == syscb.C*D2
@test sysb_scaled != syscb && iszero(syscb-sysb_scaled)
@test gbalqual(syscb) > gbalqual(sysb_scaled)

type = "cayley"; 
@time g, ginv1 = rtfbilin(type,T = BigFloat)
@time systb, g1 = gbilin(sysdb,ginv1); 
@time sysib, gi1 = gbilin(systb,g1); 
@test iszero(sysdb-sysib,atol=1.e-7) && iszero(g-g1) && ginv1 == gi1

type = "tustin"; 
@time g, ginv1 = rtfbilin(type,Ts=big(1.)/big(10),T = BigFloat)
@time systb, gi = gbilin(syscb,g); 
@test iszero(systb-sysdb,rtol=1.e-10)  


end


end #module





