"""Turning a growth-optimal fraction into a position that can be held."""
import math


def rebalance(weight, realized, target, fee):
    """Wealth kept and signed trade, per dollar of pre-trade wealth."""
    if not (0 <= weight <= 1 and 0 <= target <= 1 and 0 <= fee < 1
            and math.isfinite(realized) and realized >= -1
            and 1 + weight*realized > 0):
        raise ValueError("invalid weights, return or fee")
    drifted = weight*(1+realized)/(1+weight*realized)
    side = 1 if target > drifted else -1
    wealth = (1 + side*fee*drifted)/(1 + side*fee*target)
    return wealth, target*wealth - drifted


def losing_run_cap(drawdown, losses):
    """Largest stake that survives a run of full losses."""
    if not 0 <= drawdown < 1 or losses < 1:
        raise ValueError("expected a drawdown in [0,1) and at least one loss")
    return 1 - (1-drawdown)**(1/losses)


def estimation_scale(edge, variance):
    """Fraction of the plug-in stake that maximises average true growth."""
    if edge == 0 or variance < 0 or not math.isfinite(edge + variance):
        raise ValueError("expected a nonzero edge and nonnegative variance")
    return edge**2/(edge**2 + variance)
