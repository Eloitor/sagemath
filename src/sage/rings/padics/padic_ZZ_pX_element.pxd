from sage.libs.ntl.types cimport ZZ_pX_c
from sage.libs.ntl.ZZ_pX cimport ZZ_pX_deg, ZZ_pX_RightShift, ZZ_pX_min_val_coeff
from sage.rings.padics.padic_ext_element cimport pAdicExtElement
from sage.rings.padics.pow_computer_ext cimport PowComputer_ZZ_pX

cdef class pAdicZZpXElement(pAdicExtElement):
    cdef PowComputer_ZZ_pX prime_pow


cdef inline bint _constant_mod(ZZ_pX_c& f, long absprec, PowComputer_ZZ_pX prime_pow) except -1:
    """
    Test if the integral representative f is constant at ramified
    precision absprec. The coefficients are stored modulo p^ceil(absprec/e).
    """
    if ZZ_pX_deg(f) <= 0:
        return True
    if absprec % prime_pow.e == 0:
        return False
    # In an Eisenstein basis the terms have distinct orders modulo e.
    # Drop the constant. The first coefficient of least p-adic valuation
    # then gives the order of the tail, with its index shifted back by one.
    cdef ZZ_pX_c tail
    cdef long val = 0, index = 0
    ZZ_pX_RightShift(tail, f, 1)
    ZZ_pX_min_val_coeff(val, index, tail, prime_pow.pow_ZZ_tmp(1)[0])
    return prime_pow.e * val + index + 1 >= absprec
