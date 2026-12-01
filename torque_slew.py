"""Sampled joint-torque slew limits for the existing coupled tracker.
No continuous-time actuator model; floating root remains unactuated.
"""
import math
import numpy as np


def rate(options):
    if 'maxTorqueRateNmPerS' not in options:
        return None
    value=options['maxTorqueRateNmPerS']
    if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
        raise ValueError('maxTorqueRateNmPerS must be finite and positive')
    return float(value)


def limit(tree, desired, previous, delta):
    """Project each joint independently onto a ball about its previous torque.
    Both endpoints already obey the joint cap, so convex interpolation retains it.
    """
    out=np.asarray(desired,float).copy()
    for sl in tree.sl.values():
        d=out[sl]-previous[sl];n=np.linalg.norm(d)
        if n>delta:
            out[sl]=previous[sl]+d*(delta/n)
    if not tree.fixed:out[:6]=0
    return out


def peak(tree, current, previous):
    return max((float(np.linalg.norm(current[sl]-previous[sl])) for sl in tree.sl.values()),default=0.)
