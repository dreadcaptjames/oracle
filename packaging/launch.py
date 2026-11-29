"""Entry point for the bundled desktop app."""
import sys
from oracle.app import main

sys.exit(main(sys.argv[1:]))
