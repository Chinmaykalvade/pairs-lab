"""Pairs research with walk-forward selection and independent ledger checks."""
from .config import Settings, load
from .models import Models
from .engine import run, Study, Run
from .audit import AuditError, reconcile, future_check
from .analytics import summary, paired_intervals, factors

__all__ = ["Settings","Models","Study","Run","load","run","summary","paired_intervals",
           "factors","AuditError","reconcile","future_check"]
