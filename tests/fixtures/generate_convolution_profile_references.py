"""Print independent reference values for test_convolution_boundaries.cpp.

Run with Python and mpmath. These calculations do not call VSSMath.
"""
import mpmath as mp

mp.mp.dps = 60
sqrt2 = mp.sqrt(2)
phi = lambda x: mp.exp(-x*x/2) / mp.sqrt(2*mp.pi)
Phi = lambda x: mp.erfc(-x/sqrt2) / 2
sf = lambda x: mp.erfc(x/sqrt2) / 2


def show(label, values):
    print(label, ", ".join(mp.nstr(v, 20) for v in values))


def nested_profiles():
    # Normal plus Uniform(-1,1), then conditioning on [-1,2].
    primitive = lambda x: x*Phi(x) + phi(x)
    cdf = lambda x: (primitive(x+1) - primitive(x-1)) / 2
    density = lambda x: (Phi(x+1) - Phi(x-1)) / 2
    lower, upper = mp.mpf(-1), mp.mpf(2)
    z = cdf(upper) - cdf(lower)
    g = lambda x: density(x) / z
    G = lambda x: (cdf(x) - cdf(lower)) / z
    shape = mp.mpf("0.75")

    def gamma_sum(x, want_density):
        if want_density:
            a = max(mp.mpf(0), x-upper)**mp.mpf(".25")
            b = (x-lower)**mp.mpf(".25")
            return mp.quad(lambda u: g(x-u**4)*4*u**2*mp.exp(-u**4)
                           / mp.gamma(shape), [a, b])
        return mp.quad(lambda y: g(y)*mp.gammainc(shape, 0, x-y)/mp.gamma(shape),
                       [lower, min(upper, x)])

    def poisson_sum(x, want_density):
        total = mp.mpf(0)
        for k in range(5):
            y = x-k
            if y < lower:
                continue
            weight = mp.exp(-1)/mp.factorial(k)
            if want_density:
                if y <= upper:
                    total += weight*g(y)
            else:
                total += weight if y >= upper else weight*G(y)
        return total

    for name, function in [("gamma", gamma_sum), ("poisson", poisson_sum)]:
        start = function(mp.mpf(0), False)
        norm = function(mp.mpf(3), False)-start
        for x in map(mp.mpf, ["0", ".125", ".5", "1", "1.5", "2", "2.5", "3"]):
            show(name, [x, function(x, True)/norm,
                        (function(x, False)-start)/norm])


def gamma_profiles():
    for a, b in [(".25", ".25"), (".5", ".5"), (".75", ".75"), (".25", "2")]:
        shape = mp.mpf(a)+mp.mpf(b)
        for x in [mp.mpf(2)**-20, mp.mpf(".1"), mp.mpf(1), mp.mpf(8)]:
            lower = mp.gammainc(shape, 0, x)/mp.gamma(shape)
            upper = mp.gammainc(shape, x, mp.inf)/mp.gamma(shape)
            show("gamma tails", [shape, x, mp.log(lower), mp.log(upper)])


def count_profiles():
    # For rates <=8 the omitted mass after k=219 is below 1e-220.
    for rate in [1, 8]:
        weights = [mp.exp(-rate)*mp.mpf(rate)**k/mp.factorial(k)
                   for k in range(220)]
        for x in [-12, 0, 1, 12]:
            d = sum(w*phi(x-k) for k, w in enumerate(weights))
            c = sum(w*Phi(x-k) for k, w in enumerate(weights))
            s = sum(w*sf(x-k) for k, w in enumerate(weights))
            show("Poisson + normal", [rate, x, mp.log(d), mp.log(c), mp.log(s)])
    for x in [mp.mpf(0), 1-mp.mpf(2)**-16, mp.mpf(1), 1+mp.mpf(2)**-16,
              2-mp.mpf(2)**-16, mp.mpf(2), 2+mp.mpf(2)**-16]:
        d = c = s = mp.mpf(0)
        for k in range(30):
            w = mp.exp(-1)/mp.factorial(k)
            t = x-k
            if t < 0:
                s += w
            elif t == 0:
                d = mp.inf
                s += w
            else:
                d += w*mp.exp(-t)/mp.sqrt(mp.pi*t)
                c += w*mp.erf(mp.sqrt(t))
                s += w*mp.erfc(mp.sqrt(t))
        if x == 0:
            s = mp.mpf(1)  # Exact endpoint, including the omitted count tail.
        show("Poisson + gamma", [x, mp.log(d), mp.log(c), mp.log(s)])


def collision_profiles():
    # y=L*u^8/(u^8+(1-u)^8) regularizes both endpoint singularities.
    with mp.workdps(75):
        def reference(a, b, x):
            length = min(mp.mpf(1), x)

            def integrand(u, density):
                if u == 0 or u == 1:
                    return mp.mpf(0)
                v, w = u**8, (1-u)**8
                den = v+w
                y = length*v/den
                t = x-y
                if t <= 0 or y >= 1:
                    return mp.mpf(0)
                jac = length*8*u**7*(1-u)**7/den**2
                weight = a*(1-y)**(a-1)*jac
                factor = (t**(b-1)*mp.exp(-t)/mp.gamma(b) if density
                          else mp.gammainc(b, 0, t)/mp.gamma(b))
                return weight*factor

            knots = [0, mp.mpf(".25"), mp.mpf(".5"), mp.mpf(".75"), 1]
            c = mp.quad(lambda u: integrand(u, False), knots)
            d = (mp.inf if x == 1 and a+b <= 1
                 else mp.quad(lambda u: integrand(u, True), knots))
            return [mp.log(d), mp.log(c), mp.log(1-c)]

        for a in map(mp.mpf, [".25", ".5", ".75"]):
            for j in [8, 16, 24, 0, -8, -16, -24]:
                x = 1 + mp.sign(j)*mp.mpf(2)**(-abs(j)) if j else mp.mpf(1)
                show("Beta + gamma", [a, x, *reference(a, a, x)])


if __name__ == "__main__":
    nested_profiles()
    gamma_profiles()
    count_profiles()
    collision_profiles()
