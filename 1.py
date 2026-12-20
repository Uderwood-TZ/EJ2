from functools import lru_cache
from math import comb, factorial
from pathlib import Path
from itertools import product
import sympy as s
from sympy.polys.rings import ring
from mpmath import mp

mp.dps = 150
Q, I, sqrt = s.Rational, s.I, s.sqrt
X, Y, z, h, v, u, eta, lam = s.symbols("x y z h v u eta lam", real=True)
cache = lru_cache(maxsize=None)
tol = mp.mpf("1e-28")
stats = {}


def require(test, *info):
    if not test:
        raise ArithmeticError(" ".join(map(str, info)) or "Failed check")


def zero(*values):
    for value in values:
        if isinstance(value, s.MatrixBase):
            zero(*list(value))
            continue
        if value == 0:
            continue
        a = s.expand(value)
        if a != 0:
            a = s.cancel(a)
        if a != 0:
            a = s.simplify(s.radsimp(a))
        if a != 0:
            require(a.is_algebraic and s.minpoly(a, z) == z, "Nonzero expression", a)


def close(tag, a, b=0):
    err = abs(a-b)/max(1, abs(b))
    require(mp.isfinite(err) and err < tol, tag, mp.nstr(err, 10), mp.nstr(a, 15), mp.nstr(b, 15))
    stats[tag] = max(err, stats.get(tag, 0))


def number(a):
    return mp.mpf(str(s.N(a, mp.dps)))


def fmt(a, digits=6):
    scale = 10**digits
    k = int(mp.nint(abs(a)*scale))
    return ("-" if a < 0 else "") + f"{k//scale}.{k%scale:0{digits}d}"


def primitive(i, t, shift=1):
    return sum(comb(i, j)*(-shift)**(i-j)*t**(2*j+1)*Q(1, 2*j+1) for j in range(i+1))


def basis(n, shift):
    return s.Matrix(n, n, lambda i, j: comb(i, j)*(-shift)**(i-j) if i >= j else 0)


def borders(n, shift, t):
    return (s.Matrix([[(1-shift)**j for j in range(n)]]),
            s.Matrix([primitive(j, t, shift) for j in range(n)]))


def block(B, row, col):
    return B.row_join(col).col_join(row.row_join(s.zeros(1)))


def hankel(values, n):
    return s.Matrix(n, n, lambda i, j: values[i+j])


def cofactor_row(B):
    return [(-1)**j*B.minor_submatrix(0, j).det(method="berkowitz") for j in range(B.rows)]


mu = s.symbols("m0:7")
b = s.symbols("b0:7")
translated = [sum(comb(i, j)*(-h)**(i-j)*mu[j] for j in range(i+1)) for i in range(7)]


proofs = {}


def tex(expr):
    labels = {a: r"\mu_{%d}" % i for i,a in enumerate(mu)}
    labels.update({lam:r"\lambda",eta:r"\eta"})
    return s.latex(expr, symbol_names=labels, imaginary_unit="ri").replace(r"\left(","(").replace(r"\right)",")")


def add_line(title, line):
    line = line.replace("+1(r_h)", "+(r_h)").replace("+1 F_", "+F_").replace("+1 b_", "+b_")
    if r",\qquad 0=" in line:
        first, second = line.split(r",\qquad 0=",1)
        proofs.setdefault(title, []).extend((first,"0="+second))
    else:
        proofs.setdefault(title, []).append(line)


def signed_terms(seq):
    parts = []
    for item in seq:
        a = s.sympify(item)
        if a == 0:
            continue
        neg = a.could_extract_minus_sign()
        b0 = -a if neg else a
        word = tex(b0)
        if b0.is_Add:
            word = r"\bigl(" + word + r"\bigr)"
        parts.append(("-" if neg else "+" if parts else "")+word)
    return "".join(parts) or "0"


def compare(title, lhs, value0, expected, caption="", terms=None, rhs=None):
    zero(value0-expected)
    if terms is not None:
        zero(sum(terms)-expected)
        rhs = signed_terms(terms)
    if rhs is None:
        rhs = tex(expected)
    if rhs=="0":
        line = lhs
    elif rhs.startswith("-") and not isinstance(expected,s.Add) and terms is None:
        line = lhs+"+"+rhs[1:].strip()
    elif isinstance(expected,s.Add) or (terms is not None and len(terms)>1):
        line = lhs+r"-\left("+rhs+r"\right)"
    else:
        line = lhs+"-"+rhs
    add_line(title,"0="+line+caption)


def cancel_terms(title, terms, lhs=""):
    zero(sum(terms))
    line = signed_terms(terms)
    require(line != "0", "empty cancellation")
    add_line(title,"0="+(lhs+"=" if lhs else "")+line)


def verified(title, expression, *differences):
    require(len(differences)>0,"empty check")
    zero(*differences)
    add_line(title,"0="+expression)


def format_results(results, terms, sections, zeros, intervals, accepted, rejected):
    rows = []
    for title, lines in proofs.items():
        name = title.replace(r"\(", "").replace(r"\)", "").replace("--", "-")
        name = name.replace(r"\bigl(", "(").replace(r"\bigr)", ")").replace(r"\ ", " ")
        rows.extend([name, *lines, ""])
    rows.extend([r"Common arc   \eta=\theta=1",
                 "n       lambda        |q|        M/a      |psi|      a g_f      ratio"])
    for n, root, *values in results[reproduce_table]:
        rows.append(f"{n}  {root:>11}"+"".join(f"{item:>11}" for item in values))
    rows.extend(["",r"Two points   \eta=1, \lambda=7-4\sqrt{3}",
                 "y       slope       response    order"])
    for y, slope, (angle, order) in zip(("5/7","3/7"),results[reproduce_slopes],results[reproduce_angles]):
        rows.append(f"{y}     {slope}     {angle}       {order}")
    rows.extend(["", f"PASS  {len(results)}/{len(results)} checks",
                 f"Expansions: {terms} exact matches. Ernst: {results[check_ernst]} exact matches. Unequal weights: nonzero.",
                 f"Root derivatives: {results[check_all_roots]} matches. Fixed-y slices: {sections}. Crossings: {zeros}. Intervals: {intervals}.",
                 f"Point data: {accepted} recovered, {rejected} altered inputs rejected.",
                 f"Max scaled numerical error: {mp.nstr(max(stats.values()),4)}"])
    return "\n".join(rows)+"\n"


def check_entries():
    poly = [s.expand((v-h)**i) for i in range(7)]
    for i in range(4):
        for j in range(4):
            minor = s.Matrix([[1,poly[j]],[poly[i],poly[i+j]]]).det()
            zero(minor,poly[i+j]-poly[i]*poly[j])
            if 1<=i<=j:
                verified(r"Evaluation minors for \(\pi_j(v)=(v-h)^j\)",
                         r"\pi_{%d}(v)-\pi_{%d}(v)\pi_{%d}(v)" % (i+j,i,j),minor)
    a, c, d, e, f, g, k = mu
    printed = [a, c-h*a, d-2*h*c+h**2*a, e-3*h*d+3*h**2*c-h**3*a,
               f-4*h*e+6*h**2*d-4*h**3*c+h**4*a,
               g-5*h*f+10*h**2*e-10*h**3*d+5*h**4*c-h**5*a,
               k-6*h*g+15*h**2*f-20*h**3*e+15*h**4*d-6*h**5*c+h**6*a]
    row = [1, 1-h, 1-2*h+h**2, 1-3*h+3*h**2-h**3]
    col = [z, z**3/3-h*z, z**5/5-2*h*z**3/3+h**2*z,
           z**7/7-3*h*z**5/5+h**2*z**3-h**3*z]
    for i,item in enumerate(printed):
        pieces = [comb(i,j)*(-h)**(i-j)*mu[j] for j in range(i,-1,-1)]
        compare("Translated moments",r"b_{%d}" % i, translated[i],item,terms=pieces)
    for j in range(4):
        compare("Border row",r"(r_h)_{%d}" % j,(1-h)**j,row[j],
                terms=[comb(j,k)*(-h)**k for k in range(j+1)])
        compare("Border column",r"F_{h,%d}(z)" % j,s.integrate((u*u-h)**j,(u,0,z)),col[j],
                terms=[comb(j,k)*(-h)**(j-k)*z**(2*k+1)/(2*k+1) for k in range(j,-1,-1)])
    return len(printed)+len(row)+len(col)


def check_inverse_shift():
    T = basis(4, h)
    A = T*basis(4, -h)
    zero(A-s.eye(4), basis(4, -h)*T-s.eye(4))
    inv = basis(4,-h)
    for i in range(1,4):
        for j in range(i):
            cancel_terms("Inverse translation", [inv[i,k]*T[k,j] for k in range(j,i+1)],
                         r"[T(-h)T(h)]_{%d%d}" % (i,j))
    return 6


def check_cofactors():
    _, a, c, d, e, f, g = b
    printed = {
        2: [c, -a],
        3: [c*e-d**2, c*d-a*e, a*d-c**2],
        4: [c*e*g-c*f**2-d**2*g+2*d*e*f-e**3,
            -a*e*g+a*f**2+c*d*g-c*e*f-d**2*f+d*e**2,
            a*d*g-a*e*f-c**2*g+c*e**2+c*d*f-d**2*e,
            -a*d*f+a*e**2+c**2*f-2*c*d*e+d**3]}
    for n, cs in printed.items():
        B = hankel(b, n)
        row, col = borders(n, 1, z)
        actual = cofactor_row(B)
        for j, entry in enumerate(cs):
            compare("Signed cofactors",r"C_{%d%d}" % (n,j),actual[j],entry)
        det_terms = "+".join(r"b_{%d}C_{%d%d}" % (i,n,i) for i in range(n))
        q_terms = "+".join(r"F_{1,%d}(z)C_{%d%d}" % (i,n,i) for i in range(n))
        verified("Expansion along the border",r"\det B_h^{[%d]}-\bigl(%s\bigr)" % (n,det_terms),
                 B.det()-sum(b[i]*cs[i] for i in range(n)))
        verified("Expansion along the border",r"Q^{[%d]}(z)-\left.(%s)\right|_{h=1}" % (n,q_terms),
                 block(B, row, col).det(method="berkowitz")+sum(col[i]*cs[i] for i in range(n)))
    return sum(map(len, printed.values()))


def check_transport():
    for n in range(2, 5):
        B0, Bh = hankel(mu, n), hankel(translated, n)
        T = basis(n, h)
        N = s.Matrix(n, n, lambda i, j: i if i == j+1 else 0)
        r0, f0 = borders(n, 0, z)
        r, f = borders(n, h, z)
        U = s.diag(T, 1)
        B, A = block(B0, r0, f0), block(Bh, r, f)
        zero(Bh-T*B0*T.T, r-r0*T.T, f-T*f0, A-U*B*U.T,
             Bh.diff(h)+N*Bh+Bh*N.T, r.diff(h)+r*N.T, f.diff(h)+N*f,
             T.det()-1)
        for M, L in [(Bh, B0), (A, B)]:
            delta = M.det(method="domain-ge")-L.det(method="domain-ge")
            symbol = "B" if M.rows==n else r"\mathscr B"
            verified("Ordinary and bordered determinants",
                     r"\det %s_h^{[%d]}-\det %s_0^{[%d]}" % (symbol,n,symbol,n),
                     delta,delta.subs(h,1),delta.subs(h,0))
        if n==4:
            label = r"Translation derivatives at \(n=4\)"
            for i in range(1,n):
                verified(label,r"\partial_h (r_h)_{%d}+%d(r_h)_{%d}" % (i,i,i-1),
                         r[0,i].diff(h)+i*r[0,i-1])
                verified(label,r"\partial_h F_{h,%d}(z)+%d F_{h,%d}(z)" % (i,i,i-1),
                         f[i].diff(h)+i*f[i-1])
            for j in range(1,7):
                verified(label,r"\partial_h b_{%d}+%d b_{%d}" % (j,j,j-1),
                         translated[j].diff(h)+j*translated[j-1])


def moments(n, p2, q2, shift=1, weight=1):
    def entry(k):
        return (p2*((X**2-shift)**k-(1-shift)**k)
                +weight*q2*((Y**2-shift)**k-(1-shift)**k))/k
    return hankel([entry(k) for k in range(1, 2*n)], n)


@cache
def exact_border(n, p2, q2, shift=1, weight=1):
    B = moments(n, p2, q2, shift, weight)
    row, col = borders(n, shift, z)
    if shift == 1:
        expr = sum(c*col[j] for j, c in enumerate(cofactor_row(B)))
    else:
        expr = -block(B, row, col).det(method="berkowitz")
    return s.expand(expr)


def direct_test(n, q, xx, yy, shift, singular, weight=1):
    p = s.sqrt(1-q*q).simplify()
    p2, q2 = s.expand(p*p), s.expand(q*q)
    t = {X: xx, Y: yy}
    B = moments(n, p2, q2, shift, weight)
    det = s.simplify(B.subs(t).det())
    require((det == 0) == singular, "block", n, det)
    F = exact_border(n, p2, q2, shift, weight)
    zero(F-exact_border(n, p2, q2, 1, weight))
    U = p*F.subs(z, X)-I*q*F.subs(z, Y)
    W = F.subs(z, 1)
    N, D = s.expand(U-W), s.expand(U+W)
    at = lambda f: s.expand(f.subs(t))
    a, b0 = at(N), at(D)
    ac, bc = s.conjugate(a), s.conjugate(b0)
    require(s.simplify(b0*bc).is_positive, "field denominator", n)
    V = a*bc+ac*b0
    if singular:
        zero(V)
        require(s.simplify(a*bc-ac*b0) != 0, "twist")
    lap, square = 0, 0
    pieces, directions = [], []
    for axis, factor, first in [(X, xx**2-1, 2*xx), (Y, 1-yy**2, -2*yy)]:
        dn, dd = at(N.diff(axis)), at(D.diff(axis))
        omega = dn*b0-a*dd
        second = (at(N.diff(axis, 2))*b0-a*at(D.diff(axis, 2)))*b0-2*omega*dd
        lap += factor*second+first*omega*b0
        square += factor*omega**2
        pieces.append(-2*bc*factor*omega**2)
        directions.append(omega)
    result = s.expand(V*lap-2*bc*square)
    if weight == 1:
        zero(s.re(result), s.im(result))
        xy = ",".join(tex(c) for c in (n,q,xx,yy,shift))
        label = r"Ernst equation at \((n,q,x,y,h)=\bigl("+xy+r"\bigr)\)"
        for op,symbol in [(s.re,r"\operatorname{Re}"),(s.im,r"\operatorname{Im}")]:
            vals = [s.expand(op(s.expand(a0))) for a0 in [V*lap,*pieces]]
            name = symbol+r"\,\mathcal D"
            if not singular and vals[0] != 0:
                terms = [s.cancel(item/vals[0]) for item in vals]
                lhs = r"\frac{"+name+"}{"+symbol+r"\,\mathcal D_0}"
                if len(signed_terms(terms))>140 and all(v.is_Rational for v in terms):
                    den = s.ilcm(*[int(v.q) for v in terms])
                    nums = [v*den for v in terms]
                    zero(sum(nums))
                    numerator = signed_terms(nums)
                    add_line(label,r"0="+lhs+r"=\frac{"+numerator+"}{"+str(den)+"}")
                else:
                    cancel_terms(label,terms,lhs)
            else:
                verified(label,name,sum(vals))
        if singular:
            dx,dy = directions
            a0, a1 = xx**2-1, 1-yy**2
            zero(a0*dx**2+a1*dy**2)
            require(s.expand(dx)!=0,"nonzero x derivative")
            verified(label,r"(x^2-1)+(1-y^2)(\mathcal E_y/\mathcal E_x)^2="+tex(a0)+"-"+tex(a0),
                     a0*dx**2+a1*dy**2)
            verified(label,r"|\nabla_{\rm W}f|^2-|\nabla_{\rm W}\psi|^2",
                     s.re(s.expand(a0*dx**2+a1*dy**2)))
            verified(label,r"\nabla_{\rm W} f\cdot\nabla_{\rm W}\psi",
                     s.im(s.expand(a0*dx**2+a1*dy**2)))
    else:
        zero(det+Q(1, 25), at(W)-Q(2, 15), B[0, 1].subs(t)-Q(1, 5))
        xi = U/W
        x0 = at(xi)
        zero((xx**2-1)*at(xi.diff(X))**2+(1-yy**2)*at(xi.diff(Y))**2-Q(27, 160))
        zero(at(differential(xi)))
        require(s.simplify(result) != 0, "unequal weights")
        label = r"Unequal weights at \(C_+=1,\ C_-=4,\ x=\sqrt{3/2},\ y=1/\sqrt2,\ q=1/\sqrt5\)"
        compare(label,r"\det B_{1,w}",det,-Q(1,25))
        compare(label,r"W_w", at(W),Q(2,15))
        compare(label,r"\Gamma(\xi_w,\xi_w)",(xx**2-1)*at(xi.diff(X))**2+
                (1-yy**2)*at(xi.diff(Y))**2,Q(27,160))
        verified(label,r"\mathcal L\xi_w",at(differential(xi)))
        zero(20*result+27*s.conjugate(x0)*at(W)**4*b0, result/(b0**4*bc)
             +27*s.conjugate(x0)/(20*(x0+1)**3*(s.conjugate(x0)+1)))
        add_line(label,r"0=\mathcal R_w+\frac{27\overline{\xi_w}}{20(\xi_w+1)^3(\overline{\xi_w}+1)}")
        add_line(label,r"\mathcal R_w=(\mathcal E_w+\overline{\mathcal E_w})\mathcal L\mathcal E_w"
                       r"-2\Gamma(\mathcal E_w,\mathcal E_w)\ne 0")


def check_ernst():
    spin = (sqrt(6)-sqrt(2))/4
    cases = [(1, Q(3,5), sqrt(34)/5, Q(3,5), 1, True),
             (3, -1/sqrt(2), sqrt(7)/2, Q(1,2), -Q(2,3), True),
             (4, -Q(3,5), Q(5,3), s.S.Zero, 0, False),
             (4, s.S.Zero, Q(7,4), -Q(7,8), Q(3,7), False),
             (2, spin, sqrt(73)/7, Q(5,7), 0, True),
             (2, spin, sqrt(89)/7, Q(3,7), 1, True)]
    add_line("Complex equation after clearing denominators",
             r"\mathcal D=D_Q^4\overline{D_Q}\left[(\mathcal E+\overline{\mathcal E})"
             r"\mathcal L\mathcal E-2\Gamma(\mathcal E,\mathcal E)\right],\qquad D_Q=U_Q+W_Q\ne0")
    add_line("Complex equation after clearing denominators",
             r"\mathcal D_0=D_Q^4\overline{D_Q}(\mathcal E+\overline{\mathcal E})\mathcal L\mathcal E")
    for case in cases:
        direct_test(*case)
    return len(cases)


def check_unequal_weights():
    delta = s.Symbol("delta",real=True)
    Z = z*(1-(z**2-1)/(2+3*delta))
    factor = (z**2-1)*(3*delta-2*(z**2-1))/(2*z*(2+3*delta))
    zero(Z-(z*z+1)/(2*z)-factor)
    verified(r"Endpoint weights with \(3\delta_\pm=2(z^2-1)\)",
             r"Z-\frac{z^2+1}{2z}=\frac{(z^2-1)[3\delta_\pm-2(z^2-1)]}{2z(2+3\delta_\pm)}",
             (Z-(z*z+1)/(2*z)).subs(delta,2*(z*z-1)/3),factor.subs(delta,2*(z*z-1)/3))
    direct_test(2, 1/sqrt(5), sqrt(Q(3,2)), 1/sqrt(2), 1, False, 4)


def differential(expr):
    return ((X**2-1)*expr.diff(X)).diff(X)+((1-Y**2)*expr.diff(Y)).diff(Y)


def check_classical():
    p, q = Q(4, 5), Q(3, 5)
    a0, a1 = s.symbols("p q",real=True)
    xi = a0*X-I*a1*Y
    verified("Kerr",r"\mathcal L\xi-2\overline{\xi}",differential(xi)-2*s.conjugate(xi))
    verified("Kerr",r"\Gamma(\xi,\xi)-|\xi|^2+1\qquad(p^2+q^2=1)",
             s.expand((X**2-1)*xi.diff(X)**2+(1-Y**2)*xi.diff(Y)**2-xi*s.conjugate(xi)+1).subs(a0**2,1-a1**2))
    F2 = exact_border(2,a0**2,a1**2)
    ax,ay = a0*X*(X**2-1),a1*Y*(Y**2-1)
    r0 = a0**2*X**4+a1**2*Y**4-1
    t0 = 2*a0*a1*X*Y*(X**2-Y**2)
    ids = [6*a0*F2.subs(z,X)-r0*ax+t0*ay,6*a1*F2.subs(z,Y)-r0*ay-t0*ax,
           3*F2.subs(z,1)-ax**2-ay**2]
    for name,val in zip((r"6pQ(x)-UA_x+VA_y",r"6qQ(y)-UA_y-VA_x",r"3Q(1)-A_x^2-A_y^2"),ids):
        verified(r"Tomimatsu--Sato at \(n=2\)",name,s.rem(s.expand(val),a0*a0+a1*a1-1,a0))
    for n in range(1, 5):
        F = exact_border(n, p*p, q*q)
        U, W = p*F.subs(z, X)-I*q*F.subs(z, Y), F.subs(z, 1)
        if n == 1:
            zero(F-z, U-W-(p*X-I*q*Y-1), U+W-(p*X-I*q*Y+1))
        if n == 2:
            ax, ay = p*X*(X**2-1), q*Y*(Y**2-1)
            r, t = p*p*X**4+q*q*Y**4-1, 2*p*q*X*Y*(X**2-Y**2)
            zero(6*p*F.subs(z, X)-r*ax+t*ay, 6*q*F.subs(z, Y)-r*ay-t*ax,
                 3*W-ax**2-ay**2, 2*U*(ax+I*ay)-W*(r-I*t))
        T = exact_border(n, s.S.One, s.S.Zero)
        a, b0 = T.subs(z, X), T.subs(z, 1)
        verified("Static potentials",r"\mathcal E_{%d}\big|_{q=0}-\left(\frac{x-1}{x+1}\right)^{%d}" % (n,n),
                 (a-b0)*(X+1)**n-(a+b0)*(X-1)**n)
        den = s.Poly(U+W, X)
        mult = n/p
        J = q*mult**2
        remainder = s.Poly(s.expand((U-W)*X**2-(U+W)*(X**2-2*mult*X+2*(mult**2-I*J*Y))), X)
        require(remainder.degree() <= den.degree()-1, "asymptotic series", n)
        add_line(r"Far field at \(p=4/5,\ q=3/5\)",
                 r"0=[x^{-1}]\mathcal E_{%d}+%s,\qquad 0=[x^{-2}]\mathcal E_{%d}-\left(%s\right)" %
                 (n,tex(2*mult),n,tex(2*(mult**2-I*J*Y))))
    for j in range(1, 7):
        zero((2*j+1)*primitive(j,z)+2*j*primitive(j-1,z)-z*(z*z-1)**j)


def signed_matrix(n, t=eta, l=lam):
    return hankel([(t**(k+1)-l*(-1)**k)*Q(1, k+1) for k in range(2*n-1)], n)


def check_dale():
    for n in range(1, 5):
        M = signed_matrix(n)
        tau = s.expand(M.det(method="berkowitz"))
        C = s.expand(M[1:,1:].det(method="berkowitz"))
        N = s.expand((1+lam)*eta*C)
        L = s.expand(N.diff(eta)*tau-N*tau.diff(eta))
        R = s.expand(L.diff(eta)*tau-2*L*tau.diff(eta))
        zero(N-eta*(1+eta)*tau.diff(eta)+n*n*eta*tau,
             (eta*(1+eta)*R)**2-4*L*(eta*L-N*tau)*(N*tau-(1+eta)*L-n*n*tau**2))
        title = r"Cosgrove--Dale equation for \(1\leq n\leq 4,\ \tau\ne0\)"
        if n==1:
            add_line(title,r"0=H-\eta(1+\eta)\tau_\eta/\tau+n^2\eta")
            add_line(title,r"0=[\eta(1+\eta)H'']^2-4H'(\eta H'-H)[H-(1+\eta)H'-n^2]")
        p, q = Q(4, 5), Q(3, 5)
        F = exact_border(n, p*p, q*q)
        U, W = p*F.subs(z, X)-I*q*F.subs(z, Y), F.subs(z,1)
        a, b0 = U-W, U+W
        for xx, yy in [(Q(5,3), Q(2,5)), (Q(7,5), -Q(2,7))]:
            at = lambda expr: expr.subs({X:xx, Y:yy})
            x2, d = xx**2-1, 1-yy**2
            par = {eta:x2/d, lam:q**2/p**2}
            require(tau.subs(par) != 0 and at(b0) != 0, "metric domain")
            H, Hp = N.subs(par)/tau.subs(par), L.subs(par)/tau.subs(par)**2
            E = at(a)/at(b0)
            f = s.simplify(s.re(E))
            require(f != 0, "metric division")
            fx, fy = [s.simplify((at(a.diff(t))-E*at(b0.diff(t)))/at(b0)) for t in (X,Y)]
            zero(s.re(fx*s.conjugate(fy)), 4*f*f*H-x2**2*abs(fx)**2+x2*d*abs(fy)**2,
                 4*f*f*Hp+d**2*abs(fy)**2)
            if n==1 and yy>0:
                name = r"Field derivatives at \(p=4/5,\ q=3/5,\ 1\leq n\leq4\)"
                add_line(name,r"(x,y)\in\{(5/3,2/5),(7/5,-2/7)\}")
                add_line(name,r"0=\operatorname{Re}(\mathcal E_x\overline{\mathcal E_y})")
                add_line(name,r"0=4 f^2 H-X^2|\mathcal E_x|^2+Xd|\mathcal E_y|^2")
                add_line(name,r"0=4 f^2 H'+d^2|\mathcal E_y|^2")


ring0, e, l = ring("e,l", s.QQ)


def polynomial_det(rows):
    n = len(rows)
    @cache
    def det(mask):
        if mask == 0:
            return ring0.one
        i = n-mask.bit_count()
        ans, flag, left = ring0.zero, 1, mask
        while left:
            bit = left & -left
            ans += flag*rows[i][bit.bit_length()-1]*det(mask-bit)
            flag = -flag
            left -= bit
        return ans
    return det((1 << n)-1)


@cache
def tau_data(n):
    a = [(e**(k+1)-(-1)**k*l)/(k+1) for k in range(2*n-1)]
    M = [a[i:i+n] for i in range(n)]
    tau = polynomial_det(M)
    co = [(-1)**j*polynomial_det([row[:j]+row[j+1:] for row in M[1:]]) for j in range(n)]
    c00, c01 = co[0], sum((-1)**j*co[j] for j in range(n))
    c11 = polynomial_det([[a[i+j]+2*a[i+j+1]+a[i+j+2] for j in range(n-1)] for i in range(n-1)])
    minor = polynomial_det([[a[i+j+2]+2*a[i+j+3]+a[i+j+4] for j in range(n-2)] for i in range(n-2)]) if n >= 2 else ring0.zero
    return tau, c00, c01, c11, minor


def check_tau_minors():
    for n in range(1, 8):
        tau, C, S, B, minor = tau_data(n)
        t, tt = tau.diff(e), tau.diff(e).diff(e)
        checks = [(1+l)*C-(1+e)*t+n*n*tau, l*B-e*t+n*n*tau,
                  C*B-S*S-tau*minor,
                  e*(1+e)*(t*t-tau*tt)-(1+2*e)*tau*t+n*n*tau*tau-l*(1+l)*S*S]
        require(all(not f for f in checks), "tau polynomial", n)
        if n==1:
            label = r"Determinant identities for \(1\le n\le7\)"
            add_line(label,r"0=(1+\lambda)\mathcal C(0,0)-(1+\eta)\tau_\eta+n^2\tau")
            add_line(label,r"0=\lambda\mathcal C(-1,-1)-\eta\tau_\eta+n^2\tau")
            add_line(label,r"0=\eta(1+\eta)(\tau_\eta^2-\tau\tau_{\eta\eta})-(1+2\eta)\tau\tau_\eta+n^2\tau^2"
                           r"-\lambda(1+\lambda)S(-1)^2")
        if n >= 2:
            rhs = e*(1+e)*tt-(n*n-1)*(1+2*e)*t+n*n*(n*n-1)*tau
            require(rhs == l*(1+l)*minor, "minor", n)
            static = lambda a: sum((e**i*c for (i,j), c in a.items() if j == 0), ring0.zero)
            require(static(rhs.diff(l)) == static(minor), "static derivative", n)
            if n == 2:
                require(minor == 1, "empty minor")
                label = r"Reduced determinants for \(2\le n\le 7\)"
                add_line(label,r"0=\mathcal C(0,0)\mathcal C(-1,-1)-S(-1)^2-\tau D_{n-2}")
                add_line(label,r"0=\eta(1+\eta)\tau_{\eta\eta}-(n^2-1)(1+2\eta)\tau_\eta"
                               r"+n^2(n^2-1)\tau-\lambda(1+\lambda)D_{n-2}")
                add_line(label,r"0=D_{n-2}(\eta,0)-\left[\eta(1+\eta)\tau_{\eta\eta\lambda}-(n^2-1)(1+2\eta)"
                               r"\tau_{\eta\lambda}+n^2(n^2-1)\tau_\lambda\right]_{\lambda=0}")
                add_line(label,r"0=D_0-1")
            if n == 3:
                require(static(minor) == e**3/3+e**4/2+e**5/5, "static order three")
                compare(label,r"D_1(\eta,0)",static(minor).as_expr().subs(s.Symbol("e"),eta),
                        eta**3/3+eta**4/2+eta**5/5)


def check_order_three():
    M = signed_matrix(3, s.S.One)
    t = s.factor(M.det())
    zero(2160*t-(1-lam)*(lam**2-254*lam+1))
    r = min(s.solve(t, lam))
    zero(r-127+48*sqrt(7))
    N = M.subs(lam,r)
    B, A = [s.simplify(a) for a in -N[:2,:2].inv()*N[:2,2]]
    w = 3*sqrt(7)/8
    zero(B-Q(1,5), A+2*sqrt(7)/5, N*s.Matrix([B,A,1]),
         3*A+w*(6*B+2), 6*B+3+4*w*A, 15*A+w*(20*B+12))
    label = r"Third order at \(\eta=1\)"
    compare(label,r"2160\tau_3",2160*t,(1-lam)*(lam**2-254*lam+1))
    compare(label,r"\lambda_{1,3}",r,127-48*sqrt(7))
    compare(label,r"A_*",A,-2*sqrt(7)/5)
    compare(label,r"B_*",B,Q(1,5))
    compare(label,r"\mu_*",(1-r)/(1+r),w)
    cancel_terms(label,[3*A,6*w*B,2*w],r"3A_*+\mu_*(6B_*+2)")
    cancel_terms(label,[6*B,3,4*w*A],r"6B_*+3+4\mu_*A_*")
    cancel_terms(label,[15*A,20*w*B,12*w],r"15A_*+\mu_*(20B_*+12)")
    p = -1-z*(1-v*v)
    P = s.integrate(p*p+A*p+B, (v,0,1))
    compare(label,r"\mathscr R_3(1)",P.subs(z,1)/P.subs(z,0),(46+10*sqrt(7))/(18+6*sqrt(7)))
    compare(label,r"\sigma_3(1)",P.diff(z).subs(z,1)/P.subs(z,1),(36+4*sqrt(7))/(46+10*sqrt(7)))
    verified(label,r"\theta\mathcal P_3'-\mathcal P_3+\mathcal P_3(0)-8\theta^2/15",
             z*P.diff(z)-P+P.subs(z,0)-8*z*z/15)
    zero(P.subs(z,1)/P.subs(z,0)-(46+10*sqrt(7))/(18+6*sqrt(7)),
         P.diff(z).subs(z,1)/P.subs(z,1)-(36+4*sqrt(7))/(46+10*sqrt(7)),
         z*P.diff(z)-P+P.subs(z,0)-8*z*z/15)


def check_frame():
    xx, yy, p, q = Q(5,3), Q(2,5), Q(4,5), Q(3,5)
    pt = {X:xx, Y:yy}
    for n in range(1, 5):
        B = moments(n, p*p, q*q)
        W = B.subs(pt).inv()
        pts = [xx, yy, s.S.One]
        c = [p*p, q*q, -s.S.One]
        D = s.diag(*c)
        basis_e = lambda t: s.Matrix([(t*t-1)**j for j in range(n)])
        E = s.Matrix.hstack(*[basis_e(t) for t in pts])
        K = E.T*W*E
        F = s.Matrix.hstack(*[borders(n,1,t)[1] for t in pts])
        V = F.T*W*E*s.diag(*pts)
        frame = s.eye(3)-2*V*D
        zero(2*V.T*D*V-V-V.T, frame.T*D*frame-D)
        name = r"Three endpoints at \(x=5/3,\ y=2/5,\ p=4/5,\ q=3/5\)"
        if n==1:
            add_line(name,r"0=2\mathsf V^T\mathsf D\mathsf V-\mathsf V-\mathsf V^T,\qquad 1\le n\le4")
            add_line(name,r"0=\mathsf E^T\mathsf D\mathsf E-\mathsf D,\qquad 1\le n\le4")
        if n==2:
            common = s.ilcm(*[int(a.q) for a in frame])
            for i in range(3):
                left = ",".join(r"\mathsf E_{%d%d}" % (i+1,j+1) for j in range(3))
                right = ",".join(tex(common*frame[i,j]) for j in range(3))
                add_line(name,r"(%s)\big|_{n=2}=\frac{1}{%d}(%s)" % (left,common,right))
            coeffs = [int(25*c0) for c0 in c]
            for i in range(3):
                for j in range(i,3):
                    vals = [coeffs[k]*frame[k,i]*frame[k,j] for k in range(3)]+[-25*D[i,j]]
                    expressions = []
                    for k,ck in enumerate(coeffs):
                        term = r"\mathsf E_{%d%d}" % (k+1,i+1)
                        term += "^2" if i==j else r"\mathsf E_{%d%d}" % (k+1,j+1)
                        expressions.append(("%+d" % ck if k else str(ck))+term)
                    if i==j:
                        expressions.append("%+d" % -coeffs[i])
                    verified(name,"".join(expressions),sum(vals))
        for i, a in enumerate([X,Y]):
            bi = B.diff(a).subs(pt)
            ei = basis_e(a)
            ki = (ei.diff(a).subs(pt).T*W*E[:,2]-E[:,i].T*W*bi*W*E[:,2])[0]
            t, w = pts[i], pts[1-i]
            flux = (1-2*i)*(2*t*K[i,2]+(t*t-1)*ki)
            target = 2*c[1-i]*t*abs(w*w-1)*K[0,1]*K[1-i,2]
            zero(bi-2*c[i]*t*E[:,i]*E[:,i].T, flux+target)
            if n==2:
                expr = (r"\partial_x(X\mathcal K_{13})+2xq^2 d\mathcal K_{12}\mathcal K_{23}",
                        r"\partial_y(d\mathcal K_{23})+2yp^2 X\mathcal K_{12}\mathcal K_{13}")[i]
                verified(r"Endpoint derivatives at the same point for \(n=2\)",expr,flux+target)


def pencil(m, t):
    A = hankel([t**(k+2)*Q(1,k+2) for k in range(2*m)], m)
    B = hankel([Q((-1)**k,k+2) for k in range(2*m)], m)
    return A, B


def check_small_pencils():
    polys = [1-v, v*v-34*v+1, (1-v)*(v*v-898*v+1)]
    for m, target in enumerate(polys, 1):
        A, B = pencil(m, s.S.One)
        D = (A-v*B)*(2,12,60)[m-1]
        f = D.det()
        compare(r"Characteristic polynomials at \(\eta=1\)",
                r"\frac{\det(A-vB)}{\det A}",f/f.subs(v,0),target,r"\qquad(m=%d)" % m)
        if m == 3:
            a, b0 = 1-v, 1+v
            zero(f-30*a*(150*a*a-144*b0*b0)+20*b0*20*a*b0-15*a*(240*b0*b0-225*a*a))


def check_jets():
    for m in range(1, 4):
        t, y, l0 = Q(3,2), Q(1,2), s.S.One
        d = 1-y**2
        A, B = pencil(m,t)
        ar = s.Matrix([t**(i+m+2)/(i+m+2) for i in range(m)])
        br = s.Matrix([Q((-1)**(i+m),i+m+2) for i in range(m)])
        c = (-(A+lam*B).inv()*(ar+lam*br)).applyfunc(s.cancel)
        P = list(c.subs(lam,l0))+[s.S.One]
        mt = [(t**(i+1)-l0*(-1)**i)/(i+1) for i in range(2*m+1)]
        for k in range(1,m+1):
            vals = [mt[j+k]*P[j] for j in range(m+1)]
            cancel_terms(r"Moment constraints at \(\eta=3/2,\ \lambda=1\)",vals,
                         r"\ell(u^{%d}P_\lambda)\big|_{m=%d}" % (k,m))
        integ = lambda a0: sum(P[j]*mt[j+a0] for j in range(m+1))
        kappa = d**(m+1)*integ(0)/(1+l0)
        for k in range(m+1):
            functional = d**(m+1)*sum(comb(k,j)*d**j*integ(j) for j in range(k+1))/(1+l0)
            zero(functional-kappa)
        verified(r"Polynomial tests at \(d=3/4,\ \eta=3/2,\ \lambda=1\)",
                 r"\Lambda(\Pi s^k)-\kappa\qquad (m=%d,\ 0\le k\le %d)" % (m,m),functional-kappa)
        table = s.Matrix([d**(m-i)*primitive(i,y) for i in range(m+1)])
        J = s.cancel(c.dot(table[:m,0])+table[m])
        L = c.subs(lam,l0)
        inv = (A+l0*B).inv()
        jet, coeffs, data = [], [], []
        num, den = J.as_numer_denom()
        for k in range(1, 2*m+2):
            L = -inv*(B*L+(br if k == 1 else s.zeros(m,1)))
            direct = s.diff(J,lam,k).subs(lam,l0)/factorial(k)
            zero(L.dot(table[:m,0])-direct)
            jet.append((-1)**(m+k)*direct)
            if k <= m:
                coeffs.append((-1)**(k+1)*L)
                data.append((-1)**(k+1)*direct)
        H0, H1 = hankel(jet,m), hankel(jet[1:],m)
        for H in (H0,H1):
            require(all(H[:i,:i].det()>0 for i in range(1,m+1)), "jet positivity")
        zero(hankel(jet,m+1).det(), (H0-(l0+v)*H1).det()/H1.det()-(A-v*B).det()/B.det())
        power = (H0-l0*H1).det()/H1.det()
        trec = power**Q(1,m*(m+1))
        zero(trec-t)
        label = r"Rotation derivatives at \(\eta=3/2,\ y=1/2,\ \lambda=1\)"
        verified(label,r"\det(s_{i+j})_{0\le i,j\le %d}" % m,hankel(jet,m+1).det())
        compare(label,r"\frac{\det(H_0-H_1)}{\det H_1}",power,t**(m*(m+1)),
                r"\qquad (m=%d)" % m)
        verified(label,r"\frac{\det[H_0-(1+v)H_1]}{\det H_1}-\frac{\det(A-vB)}{\det B}\qquad(m=%d)" % m,
                 (H0-(l0+v)*H1).det()/H1.det()-(A-v*B).det()/B.det())
        system = s.Matrix.hstack(*coeffs).T
        if m == 1:
            system = system.row_join(s.zeros(1,1)).col_join(s.Matrix([[c[0].subs(lam,l0), 1]]))
            data.append(J.subs(lam,l0))
        unscaled = system.inv()*s.Matrix(data)*Q(11,7)
        drec = -2*unscaled[0]/(unscaled[0]+3*unscaled[1])
        zero(drec-d, sqrt(1-drec)-y, sqrt(1+trec*drec)-sqrt(1+t*d))
        left = (-B.inv()*br).dot(table[:m,0])+table[m]
        zero((-1)**m*left-((1+y)**(2*m+2)-(1-y)**(2*m+2))/(4*(m+1)*comb(2*m+1,m)))
        require(s.degree(den,lam) == m and s.gcd(s.Poly(num,lam),s.Poly(den,lam)).degree()==0,
                "pole cancellation",m)
        pos = s.Poly(den,lam).intervals(sup=0,eps=Q(1,10**50))
        require(len(pos) == m and all(mult==1 for _,mult in pos), "negative simple poles")
        for (a,c0), _ in pos:
            bound = s.Poly(num*den.diff(lam),lam)
            require(bound.count_roots(a,c0)==0, "residue sign isolation")
            center = (a+c0)/2
            require((-1)**m*num.subs(lam,center)*den.diff(lam).subs(lam,center)>0, "residue")
    y1,y2 = Q(5,7),Q(3,7)
    def border2(y):
        F = exact_border(2,1/(1+lam),lam/(1+lam)).subs({X:sqrt(2-y*y), Y:y})
        return s.cancel(F.subs(z,y)/(3*F.coeff(z,3)))
    delta = s.cancel(border2(y1)-border2(y2))
    require(delta != 0 and not delta.has(lam), "order two ambiguity")
    verified("Two positions with equal positive-order derivatives",
             r"\frac57\left(1-\frac{25}{49}\right)-\frac37\left(1-\frac9{49}\right)",
             y1*(1-y1*y1)-y2*(1-y2*y2))
    compare("Two positions with equal positive-order derivatives",
            r"J_\lambda(5/7)-J_\lambda(3/7)",delta,(-y1-y1**3+y2+y2**3)/3)
    zero(y1*(1-y1*y1)-Q(120,343),y2*(1-y2*y2)-Q(120,343))


def field_series(n, x, y, l0):
    t = (x*x-1)/(1-y*y)
    B = moments(n, s.S.One, lam).subs({X:x,Y:y})
    c = cofactor_row(B)
    F = lambda a: s.expand(sum(c[i]*primitive(i,a) for i in range(n)))
    U,V,W = F(x),F(y),F(s.S.One)
    Z = s.cancel((U**2+lam*V**2-(1+lam)*W**2)/(W*V))
    num, den = Z.as_numer_denom()
    require(den.subs(lam,l0)!=0 and s.degree(num,lam)==n and s.degree(den,lam)==n-1, "degrees",n)
    G = signed_matrix(n,t)
    d = 1-y**2
    m = n-1
    a, b0 = pencil(m,t)
    g = (a+lam*b0).det() if m else 1
    J = V/((2*n-1)*s.expand(F(z)).coeff(z,2*n-1))
    zero(Z*g*(-1)**m*J-d**n*G.det())
    series = s.series(Z.subs(lam,l0+v),v,0,2*n).removeO().expand()
    return [series.coeff(v,i) for i in range(2*n)], Z


def invert_series(jet, l0):
    n = len(jet)//2
    coeff = [s.S.One]
    if n > 1:
        H = s.Matrix(n-1,n-1,lambda i,j: jet[n+i-j])
        coeff += list(H.inv()*s.Matrix([-jet[k] for k in range(n+1,2*n)]))
    sums = [sum(coeff[j]*jet[i-j] for j in range(min(i+1,n))) for i in range(2*n)]
    zero(*sums[n+1:])
    D = s.Poly(sum(q*(lam-l0)**j for j,q in enumerate(coeff)),lam)
    N = s.Poly(sum(q*(lam-l0)**j for j,q in enumerate(sums[:n+1])),lam)
    t = ((-1)**n*N.eval(0)/N.LC())**Q(1,n*n)
    k = (-1)**n*N.LC()/D.LC()
    r = ((2+sqrt(4+k*k))/k)**Q(1,n)
    y = (r-1)/(r+1)
    return sqrt(1+t*(1-y*y)), y, N.as_expr()/D.as_expr()


def check_field_inverse():
    count = 0
    for n in range(1,5):
        for x,y,l0 in [(Q(5,3),Q(1,3),Q(2,5)),(Q(7,5),Q(1,5),s.S.One)]:
            jet, field = field_series(n,x,y,l0)
            xx, yy, ratio = invert_series(jet,l0)
            zero(xx-x, yy-y, ratio-field)
            title = r"Taylor inversion at \(\lambda_0="+tex(l0)+r"\)"
            verified(title,r"\widehat x_{%d}-%s,\qquad 0=\widehat y_{%d}-%s" % (n,tex(x),n,tex(y)),
                     xx-x,yy-y)
            if jet[0]==0:
                verified(title,r"\mathcal Z_{%d}(\lambda_0)" % n,field.subs(lam,l0))
            count += int(jet[0] == 0)
    require(count>=2, "stationary Taylor centers")
    return count


ratios = (Q(1,13), s.S.One, s.Integer(11))
step = mp.mpf("1e-32")


def matrix(n, entry):
    return mp.matrix([[entry(i,j) for j in range(n)] for i in range(n)])


def value(poly,t):
    return mp.polyval(poly[::-1],t)


def signed_poly(P, t):
    return sum(P[i]*t**(2*j+1)*comb(i,j)*(-1)**(i-j)/(2*j+1)
               for i in range(len(P)) for j in range(i+1))


def potential(n,x,y,p,q):
    seq = [(p*p*(x*x-1)**i+q*q*(y*y-1)**i)/i for i in range(1,2*n)]
    def border(t):
        f = [sum(comb(i,j)*(-1)**(i-j)*t**(2*j+1)/(2*j+1) for j in range(i+1))
             for i in range(n)]
        return mp.det(matrix(n,lambda i,j: seq[i+j] if j else f[i]))
    U, W = p*border(x)-mp.j*q*border(y), border(mp.one)
    require(U+W != 0, "field pole")
    return (U-W)/(U+W)


@cache
def root_set(n, ratio):
    tau = tau_data(n)[0]
    var = s.Symbol("e")
    def specialize(poly):
        return s.Poly(poly.as_expr().subs(s.Symbol("l"),ratio),var)
    poly, dl = specialize(tau), specialize(tau.diff(l))
    require(poly.degree()==n*n and poly.gcd(poly.diff()).degree()==0, "multiple root",n,ratio)
    isolations = poly.intervals(inf=0,eps=Q(1,10**115))
    require(len(isolations)==n and all(k==1 and a>0 for (a,b0),k in isolations), "positive roots",n)
    dp = [number(a) for a in poly.diff().all_coeffs()]
    dq = [number(a) for a in dl.all_coeffs()]
    roots = []
    for (lo,hi),_ in reversed(isolations):
        t = number((lo+hi)/2)
        l0 = number(ratio)
        M = matrix(n,lambda i,j: (t**(i+j+1)-(-1)**(i+j)*l0)/(i+j+1))
        N = matrix(n,lambda i,j: mp.mpf((-1)**(i+j))/(i+j+1))
        vec = list(mp.lu_solve(M[:-1,:-1],-M[:-1,n-1]))+[mp.one] if n>1 else [mp.one]
        w = mp.matrix(vec)
        close("kernel", mp.norm(M*w)/(mp.norm(w)*mp.norm(N)))
        norm = (w.T*N*w)[0]
        implicit = -mp.polyval(dp,t)/mp.polyval(dq,t)
        slope = value(vec,t)**2/norm
        require(implicit>0 and (-1)**len(roots)*mp.polyval(dp,t)>0,"root orientation")
        close("root derivatives",implicit/slope,1)
        roots.append(t)
    return tuple(roots)


def check_all_roots():
    total = sum(len(root_set(n,r)) for n in range(1,8) for r in ratios)
    require(total == 84, "root count")
    return total


def check_crossings():
    sections = crossings = intervals = 0
    for n,ratio,sgn,y in product(range(1,7),ratios,(-1,1),(mp.mpf(2)/7,mp.mpf(4)/5)):
        p = 1/mp.sqrt(1+number(ratio))
        q = sgn*mp.sqrt(number(ratio))*p
        f = lambda x: potential(n,x,y,p,q)
        xs = [mp.sqrt(1+(1-y*y)*r) for r in root_set(n,ratio)]
        bounds = [xs[0]+2]+xs+[mp.one]
        sections += 1
        for j,x in enumerate(xs):
            field = f(x)
            close("crossings",field.real)
            require(sgn*field.imag<0,"twist at root",n,j)
            slope = (f(x+step).real-f(x-step).real)/(2*step)
            require((-1)**j*slope>0,"crossing direction",n,j)
            crossings += 1
        for j,(a,b0) in enumerate(zip(bounds,bounds[1:])):
            require(a>b0 and (-1)**j*f((a+b0)/2).real>0,"interval sign",n,j)
            intervals += 1
    counts = (sections,crossings,intervals)
    require(counts == (72,252,324),"crossing counts")
    return counts


@cache
def outer(n,t):
    C = matrix(n,lambda i,j: mp.sqrt((2*i+1)/t)*comb(i,j)*comb(i+j,j)/t**j)
    H = matrix(n,lambda i,j: mp.one/(1+i+j))
    vals, vecs = mp.eigsy(C*H*C.T)
    root = 1/vals[n-1]
    vec = C.T*vecs[:,n-1]
    P = [(-1)**(i+n-1)*vec[i]/vec[n-1] for i in range(n)]
    coeff = [mp.fsum((-1)**(i+n-1)*P[i]*comb(i,k) for i in range(k,n))*
             4**k*factorial(k)**2/factorial(2*k+1) for k in range(n)]
    require(root>0 and min(coeff)>0, "outer polynomial",n)
    M = matrix(n,lambda i,j: (t**(i+j+1)-(-1)**(i+j)*root)/(i+j+1))
    close("outer kernel",mp.norm(M*mp.matrix(P))/(mp.norm(M)+1))
    return root, P, coeff


def amp(n,t,theta):
    poly = outer(n,t)[2]
    return value(poly,theta)/poly[0]


def sigma(n,t,theta):
    c = outer(n,t)[2]
    return value([i*a for i,a in enumerate(c)],theta)/value(c,theta)


def geometry(t,theta):
    d = 1/(1+theta)
    return mp.sqrt(1+t*d),mp.sqrt(1-d),mp.sqrt(t)*d,mp.sqrt((1+t*d)*(1-d))


@cache
def field_data(n,t,theta,sign):
    root = outer(n,t)[0]
    p = 1/mp.sqrt(1+root)
    q = sign*p*mp.sqrt(root)
    x,y,r,az = geometry(t,theta)
    def field(i,j):
        a = mp.hypot(r+i*step,az+j*step+1)
        b0 = mp.hypot(r+i*step,az+j*step-1)
        return potential(n,(a+b0)/2,(a-b0)/2,p,q)
    f = field(0,0)
    close("stationary",f.real)
    a,b0,c,d = field(1,0),field(-1,0),field(0,1),field(0,-1)
    dr, dz = (a-b0)/(2*step),(c-d)/(2*step)
    dr2, dz2 = (a+b0-2*f)/step**2,(c+d-2*f)/step**2
    cross = (field(1,1)-field(1,-1)-field(-1,1)+field(-1,-1))/(4*step**2)
    return r, az, f.imag, dr, dz, dr2, dz2, cross, q


def tuples():
    for t,theta,n,sign in product((mp.one/5,mp.one,mp.mpf(4)),
                                   (mp.one/7,mp.one,mp.mpf(7)),range(1,7),(-1,1)):
        yield n,t,theta,sign,field_data(n,t,theta,sign)


def local_numbers(data):
    r, az, psi, dr, dz, rr, zz, rz, q = data
    g = mp.hypot(dr.real,dz.real)
    c, b0 = dr.real/g,dz.real/g
    normal = c*c*rr.real+2*c*b0*rz.real+b0*b0*zz.real
    mixed = c*b0*(zz.real-rr.real)+(c*c-b0*b0)*rz.real
    twist_t = c*dz.imag-b0*dr.imag
    derivative = -b0/r+mixed/g-twist_t/psi
    y2 = (1-c)/(1-c+r*b0/az)
    angle = -r*y2*derivative/b0-(1+y2)/2
    slope = 2*abs(q)/(1-q*q)*r*g/abs(psi)
    ratio = mp.sqrt((1+c)/2)*abs(psi)/(az*g)
    return g,c,r*normal/g,angle,slope,ratio


def recover(r, az, psi, fr, fz):
    if min(r,az,fz)<=0 or psi==0:
        return []
    g = mp.hypot(fr,fz)
    c = fr/g
    b0 = c-r*fz/(g*az)
    if not -1 < b0 < c < 1:
        return []
    t = (1-b0)/(1+b0)
    d = (c-b0)/(1-b0)
    theta = (1-c)/(c-b0)
    x,y = mp.sqrt(1+t*d),mp.sqrt(1-d)
    a = r/(mp.sqrt(t)*d)
    R = mp.sqrt((1+c)/2)*abs(psi)/(az*g)
    if R < 1-tol:
        return []
    low = 1+mp.log(R)/mp.log1p(theta)
    high = 1+mp.log(R)/mp.log1p(2*theta/(3*(1+t)))
    found = []
    for n in range(max(1,int(mp.ceil(low-tol))),int(mp.floor(high+tol))+1):
        root,P,poly = outer(n,t)
        candidate = value(poly,theta)/poly[0]
        if candidate > R+tol:
            break
        if abs(candidate-R)>tol:
            continue
        p = 1/mp.sqrt(1+root)
        q = -mp.sign(psi)*p*mp.sqrt(root)
        weights = [P[i]*d**(n-1-i) for i in range(n)]
        den = signed_poly(weights,mp.one)+p*signed_poly(weights,x)
        if den == 0:
            continue
        pred = -q*signed_poly(weights,y)/den
        grad = abs(pred)*mp.sqrt((1+c)/2)/(az*candidate)
        diff = max(abs(az-a*x*y),abs(pred-psi),abs(grad*c-fr),abs(grad*mp.sqrt(1-c*c)-fz))
        if diff < tol:
            mass = n*a/p
            found.append((n,q,x,y,a,mass,q*mass**2))
    return found


def check_point_data():
    valid = rejected = 0
    for n,t,theta,sign,data in tuples():
        r,az,psi,dr,dz,_,_,_,q = data
        fr,fz = dr.real,dz.real
        hits = recover(r,az,psi,fr,fz)
        require(len(hits)==1 and hits[0][0]==n, "point reconstruction", n, t,theta)
        x,y,_,_ = geometry(t,theta)
        mass = n/mp.sqrt(1-q*q)
        for actual,expected in zip(hits[0][1:],(q,x,y,mp.one,mass,q*mass**2)):
            close("recovery",actual,expected)
        valid += 1
        for invalid in ((2*psi,2*fr,2*fz),(psi,fr,-fz),(psi,fr,mp.zero)):
            require(not recover(r,az,*invalid), "invalid tuple",n)
            rejected += 1
    require(valid==108 and rejected==324, "point count")
    return valid,rejected


def check_zero_identities():
    for n,t,theta,sign,data in tuples():
        r,az,psi,dr,dz = data[:5]
        g2 = dr.real**2+dz.real**2
        close("gradient dot",(dr.real*dr.imag+dz.real*dz.imag)/g2)
        close("gradient norms",(dr.imag**2+dz.imag**2)/g2,1)
        require(mp.sign(psi)==-sign,"spin sign")
        root,P,poly = outer(n,t)
        high,low,mid = value(P,t)**2, value(P,-1)**2, P[0]**2
        close("endpoint sum",high-(1+root)*mid+root*low)
        close("endpoint moment",t*high-root*low)
        close("normalization",t*high/(abs(P[0])*mp.sqrt(root*(1+root))),
              mp.sqrt(t/(1+t))*poly[0])


def check_kerr_gap():
    exact_gap()
    for n,t,theta,sign,data in tuples():
        r,az,psi,dr = data[:4]
        g,c,_,_,_,ratio = local_numbers(data)
        gap = 2*theta/(t+2+mp.sqrt(t*t+t+1))
        lhs = (g+dr.real)*psi**2/(2*az**2*g**3)
        close("Kerr factor",lhs,ratio**2)
        if n==1:
            w = mp.sqrt((1+c)/2)
            close("Kerr equality",lhs,1)
            close("Kerr twist",psi**2,(1-w)/(1+w))
        elif n==2:
            require(lhs>1,"strict Kerr bound")
            close("second order gap",ratio-1,gap)
            root = outer(2,t)[0]
            close("second order root",root,t**3/(1+t+mp.sqrt(t*t+t+1))**2)
        else:
            require(lhs>1 and ratio-1>gap,"strict gap",n)


def check_order_laws():
    for n,t,theta,sign,data in tuples():
        g,c,b0,angle,slope,R = local_numbers(data)
        close("normal curvature",b0,(1-t)/(1+t))
        close("normal direction",c,1-2*t*theta/((1+t)*(1+theta)))
        close("angle",angle,sigma(n,t,theta))
        close("ratio",R,amp(n,t,theta))
        require(1+angle-tol<=n<=1+(1+3*(1+t)/(2*theta))*angle+tol, "angular interval")
        delta = angle-1+1/R
        if n<=2:
            close("angular equality",delta)
        else:
            require(delta>0,"angular inequality")
    for t,theta in product((mp.one/5,mp.one,mp.mpf(4)),(mp.one/7,mp.one,mp.mpf(7))):
        R,ang = mp.one,mp.zero
        for k in range(2,9):
            newR,newang = amp(k,t,theta),sigma(k,t,theta)
            require(newR>R and newang>ang,"order comparison",k)
            require((1+2*theta/(3*(1+t)))**(k-1)<newR<(1+theta)**(k-1),"bounds",k)
            lo = 1+mp.log(newR)/mp.log1p(theta)
            hi = 1+mp.log(newR)/mp.log1p(2*theta/(3*(1+t)))
            require(lo<k<hi,"order bracket",k)
            R,ang = newR,newang


def check_uncertainty():
    B,C = s.symbols("B C", real=True)
    w = sqrt(3+B*B)
    F = (3+B+w)/(1+B)
    gap = 2*(1-C)/((C-B)*F)
    identities = [F.diff(B)-(-2+(B-3)/w)/(1+B)**2,
                  gap.diff(B)/gap-1/(C-B)+F.diff(B)/F,
                  gap.diff(C)/gap+1/(1-C)+1/(C-B)]
    name = "Gap derivatives"
    for word,item in zip((r"F_*'(b)-\frac{-2+(b-3)/\sqrt{3+b^2}}{(1+b)^2}",
                          r"\partial_b\log\Delta_{12}-\frac{1}{c-b}+\frac{F_*'(b)}{F_*(b)}",
                          r"\partial_c\log\Delta_{12}+\frac{1}{1-c}+\frac{1}{c-b}"),identities):
        verified(name,word,s.together(item).as_numer_denom()[0])
    grid = list(product((-Q(2,3),-Q(1,3),s.S.Zero),(Q(1,5),Q(1,2),Q(4,5))))
    least = gap.subs({B:-Q(2,3),C:Q(4,5)})
    for a,c in grid:
        sub = {B:a,C:c}
        require(gap.diff(B).subs(sub)>0 and gap.diff(C).subs(sub)<0,"gap monotonicity")
        require(s.simplify(gap.subs(sub)-least)>=0,"gap bound")
        t,theta = (1-a)/(1+a),(1-c)/(c-a)
        expected = gap.subs(sub)
        zero(expected-2*theta/(t+2+sqrt(t*t+t+1)))
        for f,sgn in [(Q(1,4),1),(Q(1,2),0),(Q(3,4),-1)]:
            err = expected*f
            distance = s.simplify((1+expected-err)-(1+err))
            require(s.sign(distance)==sgn,"uncertainty")


def reproduce_slopes():
    out = []
    for a in (Q(25,24),Q(9,40)):
        theta = number(a)
        data = field_data(2,mp.one,theta,1)
        slope = local_numbers(data)[4]
        ref = (8/mp.sqrt(3)-4)/(mp.sqrt(theta*(1+theta))*(1+1/mp.sqrt(3)+2*theta/3))
        close("slope",slope,ref)
        out.append(slope)
    require(0 < mp.log(mp.mpf(5)/3) < 2*mp.log(out[1]/out[0])/3,"slope stability")
    vals = [fmt(a,5) for a in out]
    require(vals==["0.18678","0.68236"], "printed slopes")
    return vals


def reproduce_angles():
    out = []
    for a in (Q(25,24),Q(9,40)):
        theta = number(a)
        data = field_data(2,mp.one,theta,1)
        angle = local_numbers(data)[3]
        close("spin",data[-1],(mp.sqrt(6)-mp.sqrt(2))/4)
        close("response",angle,2*theta/(3+mp.sqrt(3)+2*theta))
        lo,hi = 1+angle,1+(1+3/theta)*angle
        require(mp.ceil(lo)==mp.floor(hi)==2, "angular order")
        out.append((fmt(angle), int(mp.ceil(lo))))
    require([a for a,order in out]==["0.305681","0.086838"],"printed angles")
    return out


def exact_outer(n, root, x, y, F, J, expected):
    t = s.S.One
    M = signed_matrix(n,t,root)
    if n == 1:
        vec = s.Matrix([1])
    else:
        top = -M[:-1,:-1].inv()*M[:-1,-1]
        vec = s.Matrix([s.radsimp(s.simplify(a)) for a in top]+[1])
    zero(M*vec)
    P = sum(a*u**i for i,a in enumerate(vec))
    high,low,mid = [s.expand(P.subs(u,w)**2) for w in (1,-1,0)]
    label = r"Endpoint sums at \(\eta=1,\ \lambda=\lambda_{1,n}\)"
    cancel_terms(label,[high,-s.expand((1+root)*mid),s.expand(root*low)],
                 r"P_{%d}(1)^2-(1+\lambda)P_{%d}(0)^2+\lambda P_{%d}(-1)^2" % (n,n,n))
    verified(label,r"\eta P_{%d}(\eta)^2-\lambda P_{%d}(-1)^2" % (n,n),t*high-root*low)
    tau = signed_matrix(n).det()
    slopes = -tau.diff(eta).subs({eta:t,lam:root})/tau.diff(lam).subs({eta:t,lam:root})
    gp = s.integrate(s.expand(P**2),(u,-1,0))
    slope = s.radsimp(s.cancel(slopes))
    verified(r"Eigenvalue derivatives at \(\eta=1\)",
             r"P_{%d}(1)^2-\lambda'_{1,%d}(1)\int_{-1}^{0}P_{%d}(u)^2\,\mathrm du" % (n,n,n),
             high-slope*gp)
    compare(r"Eigenvalue derivatives at \(\eta=1\)",r"\lambda'_{1,%d}(1)" % n,high/gp,slope)
    label = r"Normalized borders at \(\eta=\theta=1\)"
    J0 = s.cancel(F/((2*n-1)*F.coeff(z,2*n-1)))
    compare(label,r"J^{[%d]}(z)" % n,J0,J)
    a,b0 = sqrt(3),sqrt(7)
    table = [(1,1,1),(-(4+a)/6,-(3+a)/6,-(5+a)/6),
             ((35+8*b0)/60,(5+b0)/10,(23+5*b0)/30)]
    W,U,V = [s.simplify(J0.subs(z,t0)/t0) for t0 in (1,x,y)]
    label = r"Values at \(1,\ x=\sqrt{3/2},\ y=1/\sqrt2\)"
    for name,actual,reference in zip(("W","J_{x}","J_{y}"),(W,U,V),table[n-1]):
        compare(label,name+r"^{[%d]}" % n,actual,reference)
    spins = [(1/sqrt(2),1/sqrt(2)),((sqrt(6)+sqrt(2))/4,(sqrt(6)-sqrt(2))/4),
             (sqrt(8+3*b0)/4,sqrt(8-3*b0)/4)]
    p,q = spins[n-1]
    zero(p*p+q*q-1,q*q-root*p*p)
    label = r"Spin and twist magnitude at \(\eta=\theta=1\)"
    compare(label,r"q_{%d}^2" % n,root/(1+root),s.expand(q**2))
    den = W+p*x*U
    zero(q*y*V-expected*den)
    require(q>0 and expected>0 and s.simplify(den)!=0,"twist amplitude")
    rhs = tex(expected) if n<3 else r"\frac{2|q_3|y(23+5\sqrt7)}{35+8\sqrt7+6p_3 x(5+\sqrt7)}"
    add_line(label,r"0=|\psi_{%d}|-\left(%s\right)" % (n,rhs))
    label = r"Angular response at \(\eta=1\)"
    theta = s.Symbol("theta",positive=True)
    poly = s.integrate(s.expand((-1)**(n-1)*P.subs(u,-1-theta*(1-v*v))),(v,0,1))
    zero(theta*poly.diff(theta)-poly+poly.subs(theta,0)-(8*theta**2/15 if n==3 else 0))
    if n==1:
        verified(label,r"\sigma_1(\theta)",theta*poly.diff(theta))
    if n==2:
        compare(label,r"\mathcal P_2(\theta)",poly,1+1/sqrt(3)+2*theta/3)
        verified(label,r"\sigma_2(\theta)-\frac{2\theta}{3+\sqrt{3}+2\theta}",
                 (3+sqrt(3)+2*theta)*poly.diff(theta)-2*poly)
        for pos in (Q(25,24),Q(9,40)):
            actual = (theta*poly.diff(theta)/poly).subs(theta,pos)
            compare(label,r"\sigma_2\left(%s\right)" % tex(pos),actual,
                    s.cancel(2*pos/(3+sqrt(3)+2*pos)))
    if n<=2:
        verified(label,r"\sigma_{%d}-1+\mathscr R_{%d}^{-1}" % (n,n),
                 theta*poly.diff(theta)-poly+poly.subs(theta,0))


def exact_gap():
    t = eta
    c = s.Symbol("c",real=True)
    G,Z,ps = s.symbols("G Z psi",positive=True)
    gap = G*(1+c)*ps**2-2*Z**2*G**3
    ratio2 = (1+c)*ps**2/(2*Z**2*G*G)
    label = "Kerr equality and the second-order gap"
    verified(label,r"(g_f+f_R)\psi^2-2Z_{\rm W}^2g_f^3-2Z_{\rm W}^2g_f^3(\mathscr R_n^2-1)",
             gap-2*Z**2*G**3*(ratio2-1))
    w = sqrt((1+c)/2)
    verified(label,r"\frac{1-(px)^2}{(1+px)^2}-\frac{1-px}{1+px}\qquad(px=\sqrt{(1+c_R)/2})",
             s.together((1-w*w)/(1+w)**2-(1-w)/(1+w)).as_numer_denom()[0])
    T = signed_matrix(2).det()
    verified(label,r"12\tau_2-\lambda^2+2\eta(2\eta^2+3\eta+2)\lambda-\eta^4",
             12*T-lam**2+2*t*(2*t*t+3*t+2)*lam-t**4)
    w = sqrt(t*t+t+1)
    root = t*(1+t-w)**2
    verified(label,r"\lambda_{1,2}(1+\eta+\sqrt{\eta^2+\eta+1})^2-\eta^3",
             T.subs(lam,root),root*(1+t+w)**2-t**3)
    r0 = (t-1+w)/3
    verified(label,r"3r_*^2+2(1-\eta)r_*-\eta",3*r0**2+2*(1-t)*r0-t)
    theta = s.Symbol("theta")
    P = 1+r0+2*theta/3
    verified(label,r"\mathscr R_2-1-\frac{2\theta}{\eta+2+\sqrt{\eta^2+\eta+1}}",
             (P-P.subs(theta,0))*(t+2+w)-2*theta*P.subs(theta,0))


def reproduce_table():
    targets = [("0.707107","1.414214","0.267949","0.267949","1.000000"),
               ("0.258819","2.070552","0.108741","0.076436","1.422650"),
               ("0.062623","3.005900","0.028586","0.013364","2.138998")]
    w,r = sqrt(7),sqrt(3)
    roots = [s.S.One,7-4*r,127-48*w]
    polynomials = [z,z*(2*z*z-6-r)/6,z*(12*z**4-4*(10+w)*z**2+63+12*w)/60]
    ratios0 = [s.S.One,2-1/r,(46+10*w)/(18+6*w)]
    x,y = sqrt(Q(3,2)),1/sqrt(2)
    expected = [2-r,(3*r-4)/11,2*sqrt(8-3*w)*y*(23+5*w)/4/(35+8*w+6*sqrt(8+3*w)*x*(5+w)/4)]
    rows = []
    for n,root in enumerate(roots,1):
        p2 = s.radsimp(1/(1+root))
        F = exact_border(n,p2,1-p2).subs({X:x,Y:y}).expand()
        J = polynomials[n-1]
        zero(F-(2*n-1)*F.coeff(z,2*n-1)*J, signed_matrix(n,s.S.One,root).det())
        exact_outer(n,root,x,y,F,J,expected[n-1])
        close("smallest root",outer(n,mp.one)[0],number(root))
        data = field_data(n,mp.one,mp.one,1)
        R,az,psi,dr,dz,_,_,_,q = data
        g,c,_,_,_,ratio = local_numbers(data)
        close("table twist",abs(psi),number(expected[n-1]))
        close("table ratio",ratio,number(ratios0[n-1]))
        close("radial component",dr.real,abs(psi)/(2*ratio))
        close("axial component",dz.real,mp.sqrt(3)*abs(psi)/(2*ratio))
        entries = (abs(q),n/mp.sqrt(1-q*q),abs(psi),g,ratio)
        vals = tuple(fmt(a) for a in entries)
        require(vals==targets[n-1], "printed table", n, vals)
        rows.append((str(n),fmt(number(root),9),*vals))
    return rows


def run():
    proofs.clear()
    stats.clear()
    tests = (check_entries, check_inverse_shift, check_cofactors, check_transport,
             check_ernst, check_unequal_weights, check_classical, check_dale,
             check_tau_minors, check_order_three, reproduce_slopes, reproduce_table,
             reproduce_angles, check_small_pencils, check_jets, check_frame,
             check_field_inverse, check_all_roots, check_crossings, check_zero_identities,
             check_point_data, check_kerr_gap, check_order_laws, check_uncertainty)
    results = {}
    for test in tests:
        try:
            results[test] = test()
        except Exception as error:
            raise ArithmeticError(test.__name__) from error
    terms = sum(results[k] for k in (check_entries,check_inverse_shift,check_cofactors))
    require(terms==30, "expansion count")
    require(all(line!="0=0" for lines in proofs.values() for line in lines),"empty formula")
    sections,zeros,intervals = results[check_crossings]
    accepted,rejected = results[check_point_data]
    return format_results(results,terms,sections,zeros,intervals,accepted,rejected)


if __name__ == "__main__":
    path = Path(__file__).resolve().with_name("1.txt")
    try:
        output = run()
    except Exception as failure:
        path.write_text(f"FAIL  {failure}\n", encoding="utf-8")
        raise
    path.write_text(output, encoding="utf-8")
    print(output,end="")
