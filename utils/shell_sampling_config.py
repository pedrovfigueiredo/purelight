from __future__ import annotations


SHELL_MIN_MULTIPLIER_DEFAULT = 1.0
SHELL_MAX_MULTIPLIER_DEFAULT = 10.0


def resolve_shell_multipliers(
    *,
    cli_shell_min,
    cli_shell_max,
    cfg_source,
) -> tuple[float, float]:
    shell_min_multiplier = (
        float(cli_shell_min)
        if cli_shell_min is not None
        else float(
            getattr(
                cfg_source,
                "shell_min_multiplier",
                getattr(cfg_source, "min_distance_multiplier", SHELL_MIN_MULTIPLIER_DEFAULT),
            )
        )
    )
    shell_max_multiplier = (
        float(cli_shell_max)
        if cli_shell_max is not None
        else float(
            getattr(
                cfg_source,
                "shell_max_multiplier",
                getattr(cfg_source, "max_distance_multiplier", SHELL_MAX_MULTIPLIER_DEFAULT),
            )
        )
    )
    if shell_min_multiplier <= 0.0:
        raise ValueError(f"shell_min_multiplier must be > 0, got {shell_min_multiplier}.")
    if shell_max_multiplier < shell_min_multiplier:
        raise ValueError(
            "shell_max_multiplier must be >= shell_min_multiplier, "
            f"got {shell_max_multiplier} < {shell_min_multiplier}."
        )
    return float(shell_min_multiplier), float(shell_max_multiplier)
