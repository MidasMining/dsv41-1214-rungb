# SPDX-License-Identifier: Apache-2.0
"""Registration shim standing in for the sm_80 fork plugin entry point.

Registers the port's environment variables (``vllm_sm80_port/envs.py``) into
vLLM's lazy table so ``envs.VLLM_EXL3_*`` resolves everywhere. The fork
registers the same table from its platform and general plugin entry points;
this port has no entry points, so readers call it at import time.
"""

_env_vars_registered = False


def register_fork_env_vars() -> None:
    global _env_vars_registered
    if _env_vars_registered:
        return
    import vllm.envs as envs
    from vllm_sm80_port.envs import register_env_vars

    register_env_vars(envs.environment_variables)
    _env_vars_registered = True
