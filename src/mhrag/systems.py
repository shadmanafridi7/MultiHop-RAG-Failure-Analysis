"""Registry of the systems that can be run."""
from .improved import ImprovedRetriever
from .retrieval import BaselineRetriever

SYSTEMS = {
    "baseline": BaselineRetriever,
    "improved": ImprovedRetriever,  # defaults = the variant selected on the Dev set
}
