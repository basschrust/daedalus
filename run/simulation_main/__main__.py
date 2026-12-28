"""CLI entry point; spawned workers import their own targets, not this CLI."""

from run.simulation_main import main

if __name__ == "__main__":
    main()
