"""
Caching helpers.
"""
import functools


def cached_property(func, ignore_pickle=False):
    """
    ``functools.cached_property`` with an extra ``_ignore_pickle`` marker attribute.
    Note: nothing reads ``_ignore_pickle`` at present, so the flag has no effect.
    :param func: The method computing the property.
    :param ignore_pickle: Value stored as the property's ``_ignore_pickle`` attribute.
    :return: The cached property.
    """
    prop = functools.cached_property(func)
    prop._ignore_pickle = ignore_pickle
    return prop
