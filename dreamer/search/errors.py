"""
Exceptions of the search stage.
"""
class ResultIgnored(Exception):
    """
    Raised to drop a search result that should not be recorded (e.g. a δ whose denominator is too small).
    """
    default_msg = 'Result ignored. Cause: '
    cause_small_denom = 'delta denominator too small. Suspected as no convergence trajectory.'
