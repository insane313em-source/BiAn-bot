def wave_gate(state: dict) -> dict:
    p_wave = state["p_bayes_up"] + state["p_bayes_down"]
    ci_width = state["ci_hi"] - state["ci_lo"]

    allow = (
        p_wave >= 0.60
        and ci_width <= 0.20
        and state["n_samples"] >= 500
        and state["rv_5m"] >= 0.00030
    )

    return {
        "allow": allow,
        "p_wave": p_wave,
        "ci_width": ci_width,
    }
