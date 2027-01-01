"""Extractive text summarization from scratch, dependency-free."""

from .summarize import METHODS, Summary, summarize

__all__ = ["METHODS", "Summary", "summarize"]
__version__ = "0.1.0"
