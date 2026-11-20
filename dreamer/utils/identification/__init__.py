"""
LLL identification of a walk column's integer forms (p, q) with p·v / q·v → L.

* :mod:`.scoring` — exact big-integer scoring of a form (digits, δ) from the column as integers and the constant as
  round(L·10^P).
* :mod:`.lattice` — LLL relation lattices built from integers truncated to the bits a weight needs; one constant, or
  several with a common denominator (``JointConstant``).
* :mod:`.significance` — how many digits beyond chance a relation holds, and the acceptance rule K·M·10^−E < α.
"""
