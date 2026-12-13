r"""
Power series implemented using PARI

EXAMPLES:

This implementation can be selected for any base ring supported by
PARI by passing the keyword ``implementation='pari'`` to the
:func:`~sage.rings.power_series_ring.PowerSeriesRing` constructor::

    sage: R.<q> = PowerSeriesRing(ZZ, implementation='pari'); R
    Power Series Ring in q over Integer Ring
    sage: S.<t> = PowerSeriesRing(CC, implementation='pari'); S                         # needs sage.rings.real_mpfr
    Power Series Ring in t over Complex Field with 53 bits of precision

Note that only the type of the elements depends on the implementation,
not the type of the parents::

    sage: type(R)
    <class 'sage.rings.power_series_ring.PowerSeriesRing_domain_with_category'>
    sage: type(q)
    <class 'sage.rings.power_series_pari.PowerSeries_pari'>
    sage: type(S)                                                                       # needs sage.rings.real_mpfr
    <class 'sage.rings.power_series_ring.PowerSeriesRing_over_field_with_category'>
    sage: type(t)                                                                       # needs sage.rings.real_mpfr
    <class 'sage.rings.power_series_pari.PowerSeries_pari'>

If `k` is a finite field implemented using PARI, this is the default
implementation for power series over `k`::

    sage: k.<c> = GF(5^12)
    sage: type(c)
    <class 'sage.rings.finite_rings.element_pari_ffelt.FiniteFieldElement_pari_ffelt'>
    sage: A.<x> = k[[]]
    sage: type(x)
    <class 'sage.rings.power_series_pari.PowerSeries_pari'>

.. WARNING::

    Because this implementation uses the PARI interface, the PARI variable
    ordering must be respected in the sense that the variable name of the
    power series ring must have higher priority than any variable names
    occurring in the base ring::

        sage: R.<y> = QQ[]
        sage: S.<x> = PowerSeriesRing(R, implementation='pari'); S
        Power Series Ring in x over Univariate Polynomial Ring in y over Rational Field

    Reversing the variable ordering leads to errors::

        sage: R.<x> = QQ[]
        sage: S.<y> = PowerSeriesRing(R, implementation='pari')
        Traceback (most recent call last):
        ...
        PariError: incorrect priority in gtopoly: variable x <= y

AUTHORS:

- Peter Bruin (December 2013): initial version
"""

# ****************************************************************************
#       Copyright (C) 2013-2017 Peter Bruin <P.J.Bruin@math.leidenuniv.nl>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from cypari2.gen cimport Gen as pari_gen
from cypari2.pari_instance cimport get_var
from cypari2.paridecl cimport gequal0, t_INT
from cypari2.paridecl cimport gel, typ, lg, valp, serprec, varn, t_POL, t_SER, t_RFRAC, t_VEC
from sage.libs.pari import pari

from sage.rings.polynomial.polynomial_element cimport Polynomial
from sage.rings.power_series_ring_element cimport PowerSeries
from sage.structure.element cimport Element
from sage.structure.parent cimport Parent
from sage.rings.infinity import infinity
from sage.rings.integer_ring import ZZ


cdef PowerSeries_pari construct_from_pari(parent, pari_gen g):
    r"""
    Fast construction of power series from PARI objects of suitable
    type (series, polynomials, scalars and rational functions).

    The resulting series has the same precision as `g`, unless `g` is
    a rational function, in which case the default precision of
    ``parent`` is used.

    TESTS:

    Check for :issue:`33224`::

        sage: R.<z> = LaurentSeriesRing(QQ, implementation='pari')
        sage: (z^-2).prec()
        +Infinity

    A quotient starting at or beyond the default precision has an
    empty prefix, also after an arithmetic operation::

        sage: A = PowerSeriesRing(QQ, 's', default_prec=5, implementation='pari')
        sage: s = A.gen()
        sage: f = s^6 / (1 - s)
        sage: f.prec(), bool(f), f.list(), (-f).prec()
        (5, False, [], 5)
        sage: (s^4 / (1 - s)).list()
        [0, 0, 0, 0, 1]

    After cancellation the precision is still the absolute cutoff::

        sage: A = PowerSeriesRing(GF(17), 's', implementation='pari')
        sage: f = A([1, 1], prec=3)
        sage: z = f - A([1, 1, 0, 1], prec=3)
        sage: z.prec(), z.list(), z[:].prec(), (-z).prec()
        (3, [], 3, 3)
        sage: z[3]
        Traceback (most recent call last):
        ...
        IndexError: index out of range
        sage: g = pari('Mod(0,17) + O(s^3)')
        sage: A(g).prec(), A(g, prec=5).prec(), A(g, prec=2).prec()
        (3, 3, 2)
    """
    cdef long t = typ(g.g)
    v = parent.variable_name()
    if t == t_SER and varn(g.g) == get_var(v):
        # Zero series can carry a modular zero in an extra word.
        prec = serprec(g.g, varn(g.g))
    elif t == t_RFRAC and pari.denominator(g) != 1:
        prec = parent.default_prec()
        # Ser takes a relative length.  For a valuation above prec
        # a negative length would select the PARI default instead.
        g = g + pari(0).Ser(v, prec)
    else:
        prec = infinity
    cdef PowerSeries_pari x = PowerSeries_pari.__new__(PowerSeries_pari)
    x._parent = parent
    x._prec = prec
    x.g = g
    return x


cdef list _uncertain_coefficients(pari_gen g, R):
    """
    Return the coefficients of a nonnegative PARI series comparing
    equal to zero.  Its polynomial part may forget all coefficients
    after the first inexact zero.  Strip only exact integer padding.
    """
    if typ(g.g) != t_SER or valp(g.g) < 0:
        raise ValueError('expected a power series of nonnegative valuation')
    cdef long end = lg(g.g)
    if end == 2 or valp(g.g) == serprec(g.g, varn(g.g)):
        return []
    G = g.fixGEN()
    while end > 2 and typ(gel(G, end - 1)) == t_INT and gequal0(gel(G, end - 1)):
        end -= 1
    if end == 2:
        return []
    return ([R.zero()] * valp(G)
            + [R(g.new_ref(gel(G, i))) for i in range(2, end)])


cdef bint _has_padic_zero_ball(PowerSeries_pari f) except -1:
    """Check for a stored inexact zero in a p-adic series or polynomial."""
    if typ(f.g.g) == t_POL:
        if lg(f.g.g) <= 3 or varn(f.g.g) != get_var(f._parent.variable_name()):
            return False
        from sage.rings.padics.padic_base_generic import pAdicBaseGeneric
        K = f.base_ring()
        if not (isinstance(K, pAdicBaseGeneric)
                and (K.is_capped_relative() or K.is_capped_absolute())):
            return False
    elif typ(f.g.g) != t_SER:
        return False
    from sage.rings.padics.padic_generic import pAdicGeneric
    if isinstance(f.base_ring(), pAdicGeneric):
        for c in f.g.Vec():
            if not c and c.type() == 't_PADIC':
                return True
    return False


cdef PowerSeries_pari _inverse_prefix(PowerSeries_pari f, length):
    """Invert a unit with stored p-adic errors through its given prefix."""
    if typ(f.g.g) == t_POL:
        # Vec starts at the highest degree for a polynomial.
        b = f.g.Vecrev()
        if length is infinity:
            length = f._parent.default_prec()
        if not length:
            return construct_from_pari(f._parent, pari(0).Ser(f.g.variable(), 0))
    else:
        b = f.g.Vec()
        length = min(length, len(b))
    u = ~b[0]
    coeffs = [u]
    for j in range(1, length):
        total = pari(0)
        for i in range(1, min(j + 1, len(b))):
            total += b[i] * coeffs[j - i]
        coeffs.append(-u * total)
    return construct_from_pari(f._parent, pari(coeffs).Ser(f.g.variable(), length))


cdef class PowerSeries_pari(PowerSeries):
    r"""
    A power series implemented using PARI.

    INPUT:

    - ``parent`` -- the power series ring to use as the parent

    - ``f`` -- object from which to construct a power series

    - ``prec`` -- (default: infinity) precision of the element
      to be constructed

    - ``check`` -- ignored, but accepted for compatibility with
      :class:`~sage.rings.power_series_poly.PowerSeries_poly`
    """
    def __init__(self, parent, f=0, prec=infinity, check=None):
        """
        Initialize ``self``.

        TESTS::

            sage: R.<q> = PowerSeriesRing(CC, implementation='pari')
            sage: TestSuite(q).run()
            sage: f = q - q^3 + O(q^10)
            sage: TestSuite(f).run()

        Neither a Sage series nor a PARI series can supply extra
        terms on conversion. Truncate before changing coefficients::

            sage: R = PowerSeriesRing(ZZ, 's', implementation='pari')
            sage: A = PowerSeriesRing(QQ, 's')
            sage: R(A([1, 2], prec=4), prec=9).prec()
            4
            sage: R(pari('1 + O(s^4)'), prec=9).prec()
            4
            sage: R(pari('1 + s^2/2 + O(s^4)'), prec=2)
            1 + O(s^2)
            sage: h = R(pari('s^2 + O(s^4)'), prec=1)
            sage: bool(h), h.list(), h.__pari__()
            (False, [], O(s))
            sage: A = PowerSeriesRing(QQ, 's', implementation='pari')
            sage: A(pari('1/s'), prec=3)
            Traceback (most recent call last):
            ...
            ValueError: series has negative valuation
            sage: B = PowerSeriesRing(Qp(17), 's', implementation='pari')             # needs sage.rings.padics
            sage: z = B(pari('O(17^3)*s + O(s^5)'), prec=3)                          # needs sage.rings.padics
            sage: z[1].precision_absolute(), z.prec(), (-z).prec()                    # needs sage.rings.padics
            (3, 3, 3)

        Convert a rational function in the coefficient field before
        expanding it, including when a factor cancels on reduction::

            sage: T = PowerSeriesRing(GF(17), 's', implementation='pari')
            sage: T(pari('1/(1-s)'), prec=3).list()
            [1, 1, 1]
            sage: T(pari('1/(2-s)'), prec=3).list()
            [9, 13, 15]
            sage: T(pari('(s+17)/s'), prec=3).list()
            [1]

        A fraction over the integers can have nonintegral power series
        coefficients. Check only the requested prefix::

            sage: T = PowerSeriesRing(ZZ, 'x', implementation='pari')
            sage: T(pari('1/(2-x)'), prec=3)
            Traceback (most recent call last):
            ...
            TypeError: power series has nonintegral coefficients
            sage: T(pari('4/(2-x)'), prec=2)
            2 + x + O(x^2)
            sage: T(pari('4/(2-x)'), prec=3)
            Traceback (most recent call last):
            ...
            TypeError: power series has nonintegral coefficients
            sage: T(pari('x^4/(2-x)'), prec=2)
            O(x^2)
            sage: T(pari('1/x'), prec=3)
            Traceback (most recent call last):
            ...
            ValueError: series has negative valuation
        """
        cdef Parent f_parent
        cdef pari_gen g
        cdef long t
        v = parent.variable_name()
        R = parent.base_ring()
        P = parent._poly_ring()

        if isinstance(f, PowerSeries):  # not only PowerSeries_pari
            f_parent = (<PowerSeries>f)._parent
            if f_parent is parent:
                prec = min(prec, (<PowerSeries>f)._prec)
                g = f.__pari__()
            elif R.has_coerce_map_from(f_parent):
                g = R.coerce(f).__pari__()
            else:
                prec = min(prec, f.prec())
                if isinstance(f, PowerSeries_pari) and prec < f.prec():
                    # Cut before extracting a possibly very long list.
                    u = f_parent.variable_name()
                    h = f.__pari__() + pari(0).Ser(u, prec)
                    if not h:
                        p = f_parent._poly_ring()(_uncertain_coefficients(h, f.base_ring()))
                    else:
                        p = f_parent._poly_ring()(h.truncate())
                else:
                    p = f.polynomial()
                    if prec < f.prec():
                        p = p.truncate(prec)
                # Use the target variable, including on explicit renaming.
                g = P(p.list()).__pari__()
        elif isinstance(f, Polynomial):
            f_parent = (<Polynomial>f)._parent
            if f_parent is P:
                g = f.__pari__()
            elif R.has_coerce_map_from(f_parent):
                g = R.coerce(f).__pari__()
            else:
                g = P.coerce(f).__pari__()
        elif isinstance(f, pari_gen):
            g = f
            t = typ(g.g)
            if t == t_POL:
                g = P(g).__pari__()
            elif t == t_SER and varn(g.g) == get_var(v):
                if valp(g.g) < 0:
                    raise ValueError('series has negative valuation')
                bound = serprec(g.g, varn(g.g))
                if prec < bound:
                    g = g + pari(0).Ser(v, prec)
                else:
                    prec = bound
                if not g and lg(g.g) > 2:
                    g = pari(_uncertain_coefficients(g, R)).Polrev(v)
                else:
                    g = P(g.Pol(v)).__pari__()
            elif t == t_RFRAC:
                if prec is infinity:
                    prec = parent.default_prec()
                from sage.categories.finite_fields import FiniteFields
                fraction = P.fraction_field()(g)
                if R in FiniteFields() and R.is_prime_field():
                    # Polynomial conversion can lift the coefficients to
                    # integers. Retain the modulus during PARI division.
                    num = pari(fraction.numerator().list()).Polrev(v)
                    den = pari(fraction.denominator().list()).Polrev(v)
                    g = num / den
                else:
                    g = fraction.__pari__()
                if g.valuation(v) < 0:
                    raise ValueError('series has negative valuation')
                if R is ZZ:
                    # Cut before testing the common denominator over QQ.
                    g = g + pari(0).Ser(v, prec)
                    if g.denominator(1) != 1:
                        raise TypeError('power series has nonintegral coefficients')
            elif t == t_VEC:
                g = P(g.Polrev(v)).__pari__()
            else:
                g = R(g).__pari__()
        elif isinstance(f, (list, tuple)):
            g = pari([R.coerce(x) for x in f]).Polrev(v)
        else:
            g = R.coerce(f).__pari__()

        if prec is infinity:
            self.g = g
        else:
            # This also handles false-valued polynomials such as
            # O(17^3)*s, which have positive, finite s-adic order.
            self.g = g + pari(0).Ser(v, prec)

        PowerSeries.__init__(self, parent, prec)

    def __hash__(self):
        """
        Return a hash of ``self``.

        TESTS::

            sage: R.<t> = PowerSeriesRing(ZZ, implementation='pari')
            sage: hash(t^2 + 1) == hash(pari(t^2 + 1))
            True
        """
        return hash(self.g)

    def __reduce__(self):
        """
        Used for pickling.

        EXAMPLES::

            sage: A.<z> = PowerSeriesRing(RR, implementation='pari')
            sage: f = z - z^3 + O(z^10)
            sage: z == loads(dumps(z))
            True
            sage: f == loads(dumps(f))
            True
        """
        return PowerSeries_pari, (self._parent, self.g, self._prec, False)

    def __pari__(self):
        """
        Convert ``self`` to a PARI object.

        TESTS::

            sage: R.<t> = PowerSeriesRing(GF(7), implementation='pari')
            sage: (3 - t^3 + O(t^5)).__pari__()
            Mod(3, 7) + Mod(6, 7)*t^3 + O(t^5)
        """
        return self.g

    def polynomial(self):
        """
        Convert ``self`` to a polynomial.

        EXAMPLES::

            sage: R.<t> = PowerSeriesRing(GF(7), implementation='pari')
            sage: f = 3 - t^3 + O(t^5)
            sage: f.polynomial()
            6*t^3 + 3
        """
        return self._parent._poly_ring()(self.list())

    def valuation(self):
        """
        Return the valuation of ``self``.

        EXAMPLES::

            sage: R.<t> = PowerSeriesRing(QQ, implementation='pari')
            sage: (5 - t^8 + O(t^11)).valuation()
            0
            sage: (-t^8 + O(t^11)).valuation()
            8
            sage: O(t^7).valuation()
            7
            sage: R(0).valuation()
            +Infinity
        """
        if not self.g:
            return self._prec
        return self.g.valuation(self._parent.variable_name())

    def __bool__(self):
        """
        Return ``True`` if ``self`` is nonzero, and ``False`` otherwise.

        EXAMPLES::

            sage: R.<t> = PowerSeriesRing(GF(11), implementation='pari')
            sage: bool(1 + t + O(t^18))
            True
            sage: bool(R(0))
            False
            sage: bool(O(t^18))
            False
        """
        return bool(self.g)

    def __call__(self, *x, **kwds):
        """
        Evaluate ``self`` at `x = a`.

        EXAMPLES::

            sage: R.<t> = PowerSeriesRing(ZZ, implementation='pari')
            sage: f = t^2 + t^3 + O(t^6)
            sage: f(t^3)
            t^6 + t^9 + O(t^18)
            sage: f(t=t^3)
            t^6 + t^9 + O(t^18)
            sage: f(f)
            t^4 + 2*t^5 + 2*t^6 + 3*t^7 + O(t^8)
            sage: f(f)(f) == f(f(f))
            True

        The following demonstrates that the problems raised in
        :issue:`3979` and :issue:`5367` are solved::

            sage: [f(t^2 + O(t^n)) for n in [9, 10, 11]]
            [t^4 + t^6 + O(t^11), t^4 + t^6 + O(t^12), t^4 + t^6 + O(t^12)]
            sage: f(t^2)
            t^4 + t^6 + O(t^12)

        It is possible to substitute a series for which only
        the precision is defined::

            sage: f(O(t^5))
            O(t^10)

        or to substitute a polynomial (the result belonging to the power
        series ring over the same base ring)::

            sage: P.<z> = ZZ[]
            sage: g = f(z + z^3); g
            z^2 + z^3 + 2*z^4 + 3*z^5 + O(z^6)
            sage: g.parent()
            Power Series Ring in z over Integer Ring

        A series defined over another ring can be substituted::

            sage: S.<u> = PowerSeriesRing(GF(7), implementation='pari')
            sage: f(2*u + u^3 + O(u^5))
            4*u^2 + u^3 + 4*u^4 + 5*u^5 + O(u^6)

        Substituting `p`-adic numbers::

            sage: f(100 + O(5^7))
            5^4 + 3*5^5 + 4*5^6 + 2*5^7 + 2*5^8 + O(5^9)
            sage: ff = PowerSeriesRing(pAdicRing(5), 't', implementation='pari')(f)
            sage: ff
            (1 + O(5^20))*t^2 + (1 + O(5^20))*t^3 + O(t^6)
            sage: ff(100 + O(5^7))
            5^4 + 3*5^5 + 4*5^6 + 2*5^7 + 2*5^8 + O(5^9)
            sage: ff(100 + O(2^7))
            Traceback (most recent call last):
            ...
            TypeError: no common canonical parent for objects with parents:
             '5-adic Ring with capped relative precision 20' and
             '2-adic Ring with capped relative precision 20'

        The argument must have valuation at least 1, unless the series
        is actually a polynomial::

            sage: f(0)
            0
            sage: f(1 + t)
            Traceback (most recent call last):
            ...
            ValueError: can only substitute elements of positive valuation
            sage: f(t^-2)
            Traceback (most recent call last):
            ...
            ValueError: can only substitute elements of positive valuation
            sage: f(2 + O(5^3))                                                         # needs sage.rings.padics
            Traceback (most recent call last):
            ...
            ValueError: can only substitute elements of positive valuation
            sage: g = t^2 + t^3
            sage: g(1 + t + O(t^2))
            2 + 5*t + O(t^2)
            sage: g(3)
            36

        Substitution of a monomial preserves trailing p-adic errors::

            sage: K = Qp(3, 10)                                                         # needs sage.rings.padics
            sage: A = PowerSeriesRing(K, 's', implementation='pari')                    # needs sage.rings.padics
            sage: f = A([K(0, 2), K(0, 4)], prec=5)                                     # needs sage.rings.padics
            sage: h = f(A.gen()^2)                                                       # needs sage.rings.padics
            sage: h[2], h.prec()                                                         # needs sage.rings.padics
            (O(3^4), 10)

        The same applies to a polynomial of positive order::

            sage: f = A([K(0, 4), K(0, 2)], prec=5)                                     # needs sage.rings.padics
            sage: s = A.gen()                                                            # needs sage.rings.padics
            sage: h = f(s + s^2)                                                         # needs sage.rings.padics
            sage: h[2], h.prec()                                                         # needs sage.rings.padics
            (O(3^2), 5)

        Substitution of variables belonging to the base ring can be
        done using keywords::

            sage: P.<a> = GF(5)[]
            sage: Q.<x> = PowerSeriesRing(P, implementation='pari')
            sage: h = (1 - a*x)^-1 + O(x^7); h
            1 + a*x + a^2*x^2 + a^3*x^3 + a^4*x^4 + a^5*x^5 + a^6*x^6 + O(x^7)
            sage: h(x^2, a=3)
            1 + 3*x^2 + 4*x^4 + 2*x^6 + x^8 + 3*x^10 + 4*x^12 + O(x^14)
        """
        if len(kwds) >= 1:
            name = self._parent.variable_name()
            if name in kwds:  # the series variable is specified by a keyword
                if x:
                    raise ValueError("must not specify %s keyword and positional argument" % name)
                x = [kwds[name]]
                del kwds[name]

        if len(x) != 1:
            raise ValueError("must specify exactly one positional argument")

        a = x[0]

        s = self._prec
        if s is infinity:
            return self.polynomial()(a)

        # Determine the parent of the result.
        P = self._parent
        Q = a.parent()
        if not Q.has_coerce_map_from(P.base_ring()):
            from sage.structure.element import canonical_coercion
            a = canonical_coercion(P.base_ring()(0), a)[1]
            Q = a.parent()

        # The result is defined if the ring Q is complete with respect
        # to an ideal I, and the element a lies in I.  Here we only
        # implement a few special cases.
        from sage.rings.padics.padic_generic import pAdicGeneric
        from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
        from sage.rings.power_series_ring import PowerSeriesRing_generic
        from sage.rings.laurent_series_ring import LaurentSeriesRing
        if isinstance(Q, pAdicGeneric):
            # Substitution of p-adic numbers in power series is
            # currently not implemented in PARI (2.8.0-development).
            t = a.valuation()
            if t <= 0:
                raise ValueError("can only substitute elements of positive valuation")
            return Q(self.polynomial()(a)).add_bigoh(t * self._prec)
        elif isinstance(Q, (PowerSeriesRing_generic, LaurentSeriesRing)):
            # In Sage, we want an error to be raised when trying to
            # substitute a series of nonpositive valuation, but PARI
            # (2.8.0-development) does not do this.  For example,
            # subst(1 + O(x), x, 1/y) yields O(y^-1).
            if a.valuation() <= 0:
                raise ValueError("can only substitute elements of positive valuation")
        elif isinstance(Q, PolynomialRing_generic):
            Q = Q.completion(Q.gen())
        elif Q.is_exact() and not a:
            pass
        else:
            raise ValueError('cannot substitute %s in %s' % (a, self))

        if not kwds:
            if (Q is P and isinstance(P.base_ring(), pAdicGeneric)
                    and typ(self.g.g) == t_SER and not self.g
                    and valp(self.g.g) < s and a.prec() is infinity and a):
                # For a monomial of order m, coefficient i goes to
                # degree m*i, even if it compares equal to zero.
                m = a.valuation()
                u = a.__pari__()
                if a[m]:
                    v = self.g.variable()
                    k = valp(self.g.g)
                    m = int(m)
                    length = m * int(s - k)

                    # Convolve scalars. PARI polynomial multiplication
                    # can discard imprecise zero coefficients.
                    def mul(left, right, stop):
                        result = {}
                        for i, x in left.items():
                            for j, y in right.items():
                                if i + j < stop:
                                    result[i + j] = result.get(i + j, 0) + x * y
                        return result

                    # Write u = v^m b and keep only the relative length
                    # for the initial power b^k and its successors.
                    b = {}
                    for j in range(min(length, int(u.poldegree()) - m + 1)):
                        c = u[m + j]
                        if c or c.type() != 't_INT':
                            b[j] = c
                    power = {0: pari(1)}
                    factor = b
                    exponent = k
                    while exponent:
                        if exponent & 1:
                            power = mul(power, factor, length)
                        exponent >>= 1
                        if exponent:
                            factor = mul(factor, factor, length)

                    coeffs = [pari(0)] * length
                    for i, c in enumerate(self.g.Vec()):
                        for j, value in power.items():
                            coeffs[m*i + j] += c * value
                        if m*(i + 1) >= length:
                            break
                        power = mul(power, b, length - m*(i + 1))
                    h = pari(coeffs).Polrev(v)
                    if k:
                        h = h * (v.Ser(v, length)**(m*k))
                    else:
                        h = h + pari(0).Ser(v, length)
                    return construct_from_pari(P, h)
            return Q(self.g(a))
        else:
            kwds[P.variable_name()] = a
            return Q(self.g(**kwds))

    def __getitem__(self, n):
        r"""
        Return the ``n``-th coefficient of ``self``.

        If ``n`` is a slice object, this returns a power series of the
        same precision, whose coefficients are the same as ``self``
        for those indices in the slice, and 0 otherwise.

        Returns 0 for negative coefficients.  Raises an :exc:`IndexError`
        if trying to access beyond known coefficients.

        EXAMPLES::

            sage: R.<t> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = 3/2 - 17/5*t^3 + O(t^5)
            sage: f[3]
            -17/5
            sage: f[-2]
            0
            sage: f[4]
            0
            sage: f[5]
            Traceback (most recent call last):
            ...
            IndexError: index out of range

            sage: R.<t> = PowerSeriesRing(ZZ, implementation='pari')
            sage: f = (2-t)^5; f
            32 - 80*t + 80*t^2 - 40*t^3 + 10*t^4 - t^5
            sage: f[:4]
            32 - 80*t + 80*t^2 - 40*t^3

            sage: f = 1 + t^3 - 4*t^4 + O(t^7); f
            1 + t^3 - 4*t^4 + O(t^7)
            sage: f[:4]
            1 + t^3 + O(t^7)
        """
        cdef long t
        if isinstance(n, slice):
            return PowerSeries_pari(self._parent, self.polynomial()[n],
                                    prec=self._prec)
        if n < 0:
            return self.base_ring().zero()

        if n >= self._prec:
            raise IndexError('index out of range')
        t = typ(self.g.g)
        if t == t_POL or t == t_SER:
            h = self.g[n]
        else:
            h = self.g
        return self.base_ring()(h)

    def __invert__(self):
        """
        Return the multiplicative inverse of ``self``.

        TESTS::

            sage: R.<t> = PowerSeriesRing(QQ, default_prec=6, implementation='pari')
            sage: ~(R(1-t))
            1 + t + t^2 + t^3 + t^4 + t^5 + O(t^6)

        The linear term of a unit can vanish to finite precision::

            sage: K = Qp(3, 10)                                                         # needs sage.rings.padics
            sage: A = PowerSeriesRing(K, 's', implementation='pari')                    # needs sage.rings.padics
            sage: g = A([1, K(0, 2)], prec=2)                                           # needs sage.rings.padics
            sage: (~g)[1], (1/g)[1], (g^(-1))[1]                                        # needs sage.rings.padics
            (O(3^2), O(3^2), O(3^2))

        The same coefficient can occur in a polynomial. Its denominator
        can compare equal to one without being known to be one::

            sage: S = PowerSeriesRing(K, 't', default_prec=4, implementation='pari')    # needs sage.rings.padics
            sage: f = S([1, K(0, 2)])                                                  # needs sage.rings.padics
            sage: (~f).prec(), (~f)[1], (~f)[3]                                         # needs sage.rings.padics
            (4, O(3^2), O(3^6))
            sage: (f^(-2))[1] == -18                                                    # needs sage.rings.padics
            True
            sage: (S.gen()/f).prec(), (S.gen()/f)[2]                                    # needs sage.rings.padics
            (4, O(3^2))
        """
        if _has_padic_zero_ball(self) and self[0].is_unit():
            return _inverse_prefix(self, self._prec)
        h = ~self.g
        if h.valuation(self._parent.variable_name()) < 0:
            return self._parent.laurent_series_ring()(h)
        return construct_from_pari(self._parent, h)

    def __neg__(self):
        """
        Return the negative of ``self``.

        TESTS::

            sage: R.<t> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = t + 17/5*t^3 + 2*t^4 + O(t^5)
            sage: -f
            -t - 17/5*t^3 - 2*t^4 + O(t^5)
        """
        return construct_from_pari(self._parent, -self.g)

    def __pow__(PowerSeries_pari self, n, m):
        """
        Exponentiation of power series.

        TESTS::

            sage: R.<t> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = 3 - t^3 + O(t^5)
            sage: a = f^3; a
            27 - 27*t^3 + O(t^5)
            sage: b = f^-3; b
            1/27 + 1/27*t^3 + O(t^5)

        Cubing preserves the possible contribution from the linear term::

            sage: K = Qp(3, 10)                                                         # needs sage.rings.padics
            sage: A = PowerSeriesRing(K, 's', implementation='pari')                    # needs sage.rings.padics
            sage: f = A([K(0, 4), K(0, 2)], prec=5)                                     # needs sage.rings.padics
            sage: (f^3)[3]                                                               # needs sage.rings.padics
            O(3^6)

        Even a nonzero series can have a square comparing equal to zero.
        The lift 81 + 3s + s^2 contributes 21870 in degree two of its cube::

            sage: x = A([K(0, 4), K(0, 1), 1], prec=3)                                 # needs sage.rings.padics
            sage: (x^3)[2] == 21870                                                      # needs sage.rings.padics
            True
        """
        if _has_padic_zero_ball(self):
            from sage.rings.integer import Integer
            from sage.arith.power import generic_power
            if isinstance(n, (int, Integer)):
                if n > 2 and typ(self.g.g) == t_SER:
                    return generic_power(self, n)
                if n < 0 and self[0].is_unit():
                    return generic_power(~self, -n)
        h = self.g ** n
        if h.valuation(self._parent.variable_name()) < 0:
            return self._parent.laurent_series_ring()(h)
        return construct_from_pari(self._parent, h)

    cpdef _add_(self, right):
        """
        Addition of power series.

        TESTS::

            sage: R.<x> = PowerSeriesRing(ZZ, implementation='pari')
            sage: f = x^4 + O(x^5); f
            x^4 + O(x^5)
            sage: g = x^2 + O(x^3); g
            x^2 + O(x^3)
            sage: f+g
            x^2 + O(x^3)
        """
        return construct_from_pari(self._parent, self.g + (<PowerSeries_pari>right).g)

    cpdef _sub_(self, right):
        """
        Subtraction of power series.

        TESTS::

            sage: k.<w> = ZZ[]
            sage: R.<t> = PowerSeriesRing(k, implementation='pari')
            sage: w*t^2 -w*t +13 - (w*t^2 + w*t)
            13 - 2*w*t
        """
        return construct_from_pari(self._parent, self.g - (<PowerSeries_pari>right).g)

    cpdef _mul_(self, right):
        """
        Multiplication of power series.

        TESTS::

            sage: k.<w> = PowerSeriesRing(ZZ, implementation='pari')
            sage: (1+17*w+15*w^3+O(w^5))*(19*w^10+O(w^12))
            19*w^10 + 323*w^11 + O(w^12)

        A series comparing equal to zero can have several coefficients
        with finite precision. Keep them all when multiplying::

            sage: K = Qp(3, 10)                                                         # needs sage.rings.padics
            sage: A = PowerSeriesRing(K, 's', implementation='pari')                    # needs sage.rings.padics
            sage: f = A([K(0, 2), K(0, 4)], prec=5)                                     # needs sage.rings.padics
            sage: (f * (1 + A.gen()))[2]                                                 # needs sage.rings.padics
            O(3^4)
            sage: (A(1, prec=5) * f)[1]                                                  # needs sage.rings.padics
            O(3^4)

        A possible linear term also contributes in higher degrees::

            sage: f = A([K(0, 4), K(0, 1)] + [K(0, 4)]*7, prec=9)                       # needs sage.rings.padics
            sage: g = A([1]*9, prec=9)                                                   # needs sage.rings.padics
            sage: (f*g)[8], (f/(1-A.gen()))[8]                                           # needs sage.rings.padics
            (O(3), O(3))
        """
        cdef pari_gen a = self.g, b = (<PowerSeries_pari>right).g
        cdef pari_gen h = a * b
        if typ(h.g) == t_SER and ((typ(a.g) == t_SER and not a)
                                  or (typ(b.g) == t_SER and not b)):
            from sage.rings.padics.padic_generic import pAdicGeneric
            if isinstance(self.base_ring(), pAdicGeneric):
                # PARI may multiply only the first coefficient of a
                # zero series. A pure tail has no coefficients to lose.
                v = h.variable()
                if ((typ(a.g) == t_SER and valp(a.g) == a.serprec(v))
                        or (typ(b.g) == t_SER and valp(b.g) == b.serprec(v))):
                    return construct_from_pari(self._parent, h)
                # PARI's polynomial product can discard contributions
                # from long vectors of p-adic errors. Convolve the
                # stored scalar coefficients up to the relative cutoff.
                n = int(h.serprec(v))
                offset = 0
                if typ(a.g) == t_SER:
                    offset += valp(a.g)
                    left = a.Vec()
                else:
                    left = a.Vecrev()
                if typ(b.g) == t_SER:
                    offset += valp(b.g)
                    other = b.Vec()
                else:
                    other = b.Vecrev()
                length = min(n - offset, len(left) + len(other) - 1)
                if length <= 0:
                    return construct_from_pari(self._parent, h)
                coeffs = [pari(0)] * length
                for i in range(min(length, len(left))):
                    c = left[i]
                    for j in range(min(length - i, len(other))):
                        coeffs[i+j] = coeffs[i+j] + c * other[j]
                polynomial = pari(coeffs).Polrev(v)
                if offset <= 1:
                    h = polynomial * v**offset + pari(0).Ser(v, n)
                else:
                    # Shift without expanding v^offset as a dense
                    # polynomial. Both factors in (1+v*polynomial)*q have
                    # visible leading terms. Subtract the exact marker.
                    q = v.Ser(v, n - offset + 1)**(offset - 1)
                    h = (1 + v * polynomial) * q - q
        return construct_from_pari(self._parent, h)

    cpdef _rmul_(self, Element c):
        """
        Right multiplication by a scalar.

        TESTS::

            sage: R.<t> = PowerSeriesRing(GF(7), implementation='pari')
            sage: f = t + 3*t^4 + O(t^11)
            sage: f * GF(7)(3)
            3*t + 2*t^4 + O(t^11)
        """
        return construct_from_pari(self._parent, self.g * c)

    cpdef _lmul_(self, Element c):
        """
        Left multiplication by a scalar.

        TESTS::

            sage: R.<t> = PowerSeriesRing(GF(11), implementation='pari')
            sage: f = 1 + 3*t^4 + O(t^120)
            sage: 2 * f
            2 + 6*t^4 + O(t^120)
        """
        return construct_from_pari(self._parent, c * self.g)

    cpdef _div_(self, right):
        """
        Division of power series.

        TESTS::

            sage: R.<t> = PowerSeriesRing(GF(11), default_prec=8, implementation='pari')
            sage: f = t/(1 - t); f
            t + t^2 + t^3 + t^4 + t^5 + t^6 + t^7 + O(t^8)
            sage: f.parent()
            Power Series Ring in t over Finite Field of size 11
            sage: g = (1 - t)/t; g
            t^-1 + 10
            sage: g.parent()
            Laurent Series Ring in t over Finite Field of size 11

        Division by a unit retains imprecise numerator coefficients::

            sage: K = Qp(3, 10)                                                         # needs sage.rings.padics
            sage: A = PowerSeriesRing(K, 's', implementation='pari')                    # needs sage.rings.padics
            sage: f = A([K(0, 4), K(0, 2)], prec=5)                                     # needs sage.rings.padics
            sage: (f / (1 - A.gen()))[1]                                                 # needs sage.rings.padics
            O(3^2)

        An uncertain denominator coefficient also contributes::

            sage: g = A([1, K(0, 2)], prec=2)                                           # needs sage.rings.padics
            sage: (A([1, K(0, 4)], prec=2) / g)[1]                                      # needs sage.rings.padics
            O(3^2)
        """
        if _has_padic_zero_ball(right) and right[0].is_unit():
            length = right.prec()
            if typ(self.g.g) == t_SER:
                length = min(length, self._prec - valp(self.g.g))
            if length is infinity:
                # The default is an absolute cutoff, even for a numerator
                # of positive order. Preserve an exact zero numerator.
                if ((typ(self.g.g) == t_INT and not self.g)
                        or (typ(self.g.g) == t_POL and lg(self.g.g) == 2)):
                    return self
                out = self._mul_(_inverse_prefix(right, length))
                return out.add_bigoh(self._parent.default_prec())
            if length:
                return self._mul_(_inverse_prefix(right, length))
        if (typ(self.g.g) == t_SER and not self.g
                and valp(self.g.g) < int(self.g.serprec(self.g.variable()))):
            from sage.rings.padics.padic_generic import pAdicGeneric
            if (isinstance(self.base_ring(), pAdicGeneric)
                    and right.prec() > 0 and right[0].is_unit()):
                # Invert only to the numerator's relative precision.
                # Adding a tail preserves an earlier denominator cutoff.
                length = int(self.g.serprec(self.g.variable())) - valp(self.g.g)
                b = (<PowerSeries_pari>right).g
                inv = ~(b + pari(0).Ser(self.g.variable(), length))
                return self._mul_(construct_from_pari(self._parent, inv))
        h = self.g / (<PowerSeries_pari>right).g
        if h.valuation(self._parent.variable_name()) < 0:
            return self._parent.laurent_series_ring()(h)
        return construct_from_pari(self._parent, h)

    def list(self):
        """
        Return the list of known coefficients for ``self``.

        This is just the list of coefficients of the underlying
        polynomial; it need not have length equal to ``self.prec()``.

        EXAMPLES::

            sage: R.<t> = PowerSeriesRing(ZZ, implementation='pari')
            sage: f = 1 - 5*t^3 + t^5 + O(t^7)
            sage: f.list()
            [1, 0, 0, -5, 0, 1]

            sage: S.<u> = PowerSeriesRing(pAdicRing(5), implementation='pari')
            sage: (2 + u).list()
            [2 + O(5^20), 1 + O(5^20)]
            sage: f = S(pari('O(5^3)*u + O(5^4)*u^2 + O(u^5)'))
            sage: f.list()
            [0, O(5^3), O(5^4)]
            sage: f[2].precision_absolute()
            4
        """
        cdef pari_gen g = self.g
        cdef long vn = get_var(self._parent.variable_name())
        R = self.base_ring()
        if typ(g.g) == t_SER and varn(g.g) == vn:
            if not g:
                return _uncertain_coefficients(g, R)
            g = g.truncate()
        if typ(g.g) == t_POL and varn(g.g) == vn:
            # t_POL has 2 codewords.  Use new_ref instead of g[i] for speed.
            G = g.fixGEN()
            return [R(g.new_ref(gel(G, i))) for i in range(2, lg(G))]
        else:
            return [R(g)]

    def padded_list(self, n=None):
        """
        Return a list of coefficients of ``self`` up to (but not
        including) `q^n`.

        The list is padded with zeroes on the right so that it has
        length `n`.

        INPUT:

        - ``n`` -- nonnegative integer (optional); if `n` is not
          given, it will be taken to be the precision of ``self``,
          unless this is ``+Infinity``, in which case we just
          return ``self.list()``

        EXAMPLES::

            sage: R.<q> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = 1 - 17*q + 13*q^2 + 10*q^4 + O(q^7)
            sage: f.list()
            [1, -17, 13, 0, 10]
            sage: f.padded_list(7)
            [1, -17, 13, 0, 10, 0, 0]
            sage: f.padded_list(10)
            [1, -17, 13, 0, 10, 0, 0, 0, 0, 0]
            sage: f.padded_list(3)
            [1, -17, 13]
            sage: f.padded_list()
            [1, -17, 13, 0, 10, 0, 0]
            sage: g = 1 - 17*q + 13*q^2 + 10*q^4
            sage: g.list()
            [1, -17, 13, 0, 10]
            sage: g.padded_list()
            [1, -17, 13, 0, 10]
            sage: g.padded_list(10)
            [1, -17, 13, 0, 10, 0, 0, 0, 0, 0]
        """
        if n is None:
            if self._prec is infinity:
                return self.list()
            else:
                n = self._prec
        if not n:
            return []

        cdef pari_gen g = self.g
        g.fixGEN()
        cdef long l, m

        R = self.base_ring()
        if typ(g.g) == t_POL and varn(g.g) == get_var(self._parent.variable_name()):
            l = lg(g.g) - 2  # t_POL has 2 codewords
            if n <= l:
                return [R(g.new_ref(gel(g.g, i + 2))) for i in range(n)]
            return ([R(g.new_ref(gel(g.g, i + 2))) for i in range(l)]
                    + [R.zero()] * (n - l))
        if typ(g.g) == t_SER and varn(g.g) == get_var(self._parent.variable_name()):
            l = lg(g.g) - 2  # t_SER has 2 codewords
            m = valp(g.g)
            if n <= m:
                return [R.zero()] * n
            if n <= l + m:
                return ([R.zero()] * m
                        + [R(g.new_ref(gel(g.g, i + 2))) for i in range(n - m)])
            return ([R.zero()] * m
                    + [R(g.new_ref(gel(g.g, i + 2))) for i in range(l)]
                    + [R.zero()] * (n - l - m))
        return [R(g)] + [R.zero()] * (n - 1)

    def monomial_coefficients(self, copy=None):
        """
        Return a dictionary of coefficients for ``self``.

        This is simply a dict for the underlying polynomial; it need
        not have keys corresponding to every number smaller than
        ``self.prec()``.

        EXAMPLES::

            sage: R.<t> = PowerSeriesRing(ZZ, implementation='pari')
            sage: f = 1 + t^10 + O(t^12)
            sage: f.monomial_coefficients()
            {0: 1, 10: 1}

        ``dict`` is an alias::

            sage: f.dict()
            {0: 1, 10: 1}
        """
        return self.polynomial().monomial_coefficients()

    dict = monomial_coefficients

    def _derivative(self, var=None):
        """
        Return the derivative of ``self`` with respect to the
        variable ``var``.

        If ``var`` is ``None``, the variable of the power series ring
        is used.

        .. SEEALSO::

            :meth:`derivative()`

        EXAMPLES::

            sage: R.<w> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = 2 + 3*w^2 + w^10 + O(w^100); f
            2 + 3*w^2 + w^10 + O(w^100)
            sage: f._derivative()
            6*w + 10*w^9 + O(w^99)
            sage: f._derivative(w)
            6*w + 10*w^9 + O(w^99)

            sage: R.<t> = PolynomialRing(ZZ)
            sage: S.<x> = PowerSeriesRing(R, implementation='pari')
            sage: f = t^3*x^4 + O(x^5)
            sage: f._derivative()
            4*t^3*x^3 + O(x^4)
            sage: f._derivative(x)
            4*t^3*x^3 + O(x^4)
            sage: f._derivative(t)
            3*t^2*x^4 + O(x^5)
        """
        if var is None:
            var = self._parent.variable_name()
        return construct_from_pari(self._parent, self.g.deriv(var))

    def integral(self, var=None):
        """
        Return the formal integral of ``self``.

        By default, the integration variable is the variable of the
        power series.  Otherwise, the integration variable is the
        optional parameter ``var``.

        .. NOTE::

            The integral is always chosen so the constant term is 0.

        EXAMPLES::

            sage: k.<w> = PowerSeriesRing(QQ, implementation='pari')
            sage: (1+17*w+15*w^3+O(w^5)).integral()
            w + 17/2*w^2 + 15/4*w^4 + O(w^6)
            sage: (w^3 + 4*w^4 + O(w^7)).integral()
            1/4*w^4 + 4/5*w^5 + O(w^8)
            sage: (3*w^2).integral()
            w^3

        TESTS::

            sage: t = PowerSeriesRing(QQ, 't', implementation='pari').gen()
            sage: f = t + 5*t^2 + 21*t^3
            sage: g = f.integral() ; g
            1/2*t^2 + 5/3*t^3 + 21/4*t^4
            sage: g.parent()
            Power Series Ring in t over Rational Field

            sage: R.<a> = QQ[]
            sage: t = PowerSeriesRing(R, 't', implementation='pari').gen()
            sage: f = a*t +5*t^2
            sage: f.integral()
            1/2*a*t^2 + 5/3*t^3
            sage: f.integral(a)
            1/2*a^2*t + 5*a*t^2
        """
        if var is None:
            var = self._parent.variable_name()
        return construct_from_pari(self._parent, self.g.intformal(var))

    def revert(self, precision=None):
        r"""
        Return the reversion of this power series.

        The reversion of a power series `f` is the power series `g` such
        that `g(f(x)) = x`.  This exists if and only if the valuation
        of ``self`` is exactly 1 and the coefficient of `x` is a unit.

        If the optional argument ``precision`` is given, the reversion
        is returned with this precision.  If ``f`` has infinite
        precision and the argument ``precision`` is not given, then
        the reversion is returned with the default precision of
        ``f.parent()``.

        The method ``compositional_inverse`` is an alias of ``revert``.

        ..WARNING::

            This implementation can only handle some rings of positive characteristic.

        EXAMPLES::

            sage: R.<x> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = 2*x + 3*x^2 - x^4 + O(x^5)
            sage: g = f.revert()
            sage: g
            1/2*x - 3/8*x^2 + 9/16*x^3 - 131/128*x^4 + O(x^5)
            sage: f(g)
            x + O(x^5)
            sage: g(f)
            x + O(x^5)

            sage: A.<t> = PowerSeriesRing(ZZ, implementation='pari')
            sage: a = t - t^2 - 2*t^4 + t^5 + O(t^6)
            sage: b = a.revert(); b
            t + t^2 + 2*t^3 + 7*t^4 + 25*t^5 + O(t^6)
            sage: a(b)
            t + O(t^6)
            sage: b(a)
            t + O(t^6)

            sage: B.<b,c> = PolynomialRing(ZZ)
            sage: A.<t> = PowerSeriesRing(B, implementation='pari')
            sage: f = t + b*t^2 + c*t^3 + O(t^4)
            sage: g = f.revert(); g
            t - b*t^2 + (2*b^2 - c)*t^3 + O(t^4)
            sage: f(g)
            t + O(t^4)
            sage: g(f)
            t + O(t^4)

            sage: A.<t> = PowerSeriesRing(ZZ, implementation='pari')
            sage: B.<x> = PowerSeriesRing(A, implementation='pari')
            sage: f = (1 - 3*t + 4*t^3 + O(t^4))*x + (2 + t + t^2 + O(t^3))*x^2 + O(x^3)
            sage: g = f.revert(); g
            (1 + 3*t + 9*t^2 + 23*t^3 + O(t^4))*x
             + (-2 - 19*t - 118*t^2 + O(t^3))*x^2 + O(x^3)

        The optional argument ``precision`` sets the precision of the output::

            sage: R.<x> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = 2*x + 3*x^2 - 7*x^3 + x^4 + O(x^5)
            sage: g = f.revert(precision=3); g
            1/2*x - 3/8*x^2 + O(x^3)
            sage: f(g)
            x + O(x^3)
            sage: g(f)
            x + O(x^3)

        If the input series has infinite precision, the precision of the
        output is automatically set to the default precision of the parent
        ring::

            sage: R.<x> = PowerSeriesRing(QQ, default_prec=20, implementation='pari')
            sage: (x - x^2).revert()  # get some Catalan numbers
            x + x^2 + 2*x^3 + 5*x^4 + 14*x^5 + 42*x^6 + 132*x^7 + 429*x^8
             + 1430*x^9 + 4862*x^10 + 16796*x^11 + 58786*x^12 + 208012*x^13
             + 742900*x^14 + 2674440*x^15 + 9694845*x^16 + 35357670*x^17
             + 129644790*x^18 + 477638700*x^19 + O(x^20)
            sage: (x - x^2).revert(precision=3)
            x + x^2 + O(x^3)

        We can handle some rings of positive characteristic::

            sage: R.<t> = PowerSeriesRing(GF(5), implementation='pari')
            sage: f = t + t^2 + t^3 + O(t^4)
            sage: g = f.revert(); g
            t + 4*t^2 + t^3 + O(t^4)
            sage: f(g) == g(f) == t
            True

            sage: k.<a> = GF(3**2)
            sage: R.<t> = PowerSeriesRing(k, implementation='pari')
            sage: f = a*t + (1-a)*t^2 + (1+a)*t^3 + O(t^4)
            sage: f.revert()
            Traceback (most recent call last):
            ...
            PariError: impossible inverse in Fl_inv: Mod(0, 3)

        TESTS::

            sage: R.<x> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = 1 + 2*x + 3*x^2 - x^4 + O(x^5)
            sage: f.revert()
            Traceback (most recent call last):
            ...
            PariError: domain error in serreverse: valuation != 1
        """
        cdef PowerSeries_pari f
        if self._prec is infinity:
            if precision is None:
                precision = self._parent.default_prec()
            f = self.add_bigoh(precision)
        else:
            if precision is None:
                precision = self._prec
            f = self
        return PowerSeries_pari(self._parent, f.g.serreverse(), precision)

    compositional_inverse = revert

    def reverse(self, precision=None):
        r"""
        Return the reverse of ``self``.

        The reverse of a power series `f` is the power series `g` such
        that `g(f(x)) = x`.  This exists if and only if the valuation
        of ``self`` is exactly 1 and the coefficient of `x` is a unit.

        If the optional argument ``precision`` is given, the reverse
        is returned with this precision.  If ``f`` has infinite
        precision and the argument ``precision`` is not given, then
        the reverse is returned with the default precision of
        ``f.parent()``.

        EXAMPLES::

            sage: R.<x> = PowerSeriesRing(QQ, implementation='pari')
            sage: f = 2*x + 3*x^2 - x^4 + O(x^5)
            sage: g = f.reverse(); g
            doctest:warning...
            DeprecationWarning: reverse is deprecated; use revert instead
            See https://github.com/sagemath/sage/issues/40576 for details.
            1/2*x - 3/8*x^2 + 9/16*x^3 - 131/128*x^4 + O(x^5)
            sage: f(g)
            x + O(x^5)
            sage: g(f)
            x + O(x^5)
        """
        from sage.misc.superseded import deprecation_cython
        deprecation_cython(40576, 'reverse is deprecated; use revert instead')
        return self.revert(precision)
