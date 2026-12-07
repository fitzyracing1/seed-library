"""seed-library: a shared, versioned catalog of seeds/vectors; models store indices into it."""
from .catalog import Catalog
from .codec import LibCode

__version__ = "0.1.0"
__all__ = ["Catalog", "LibCode"]
