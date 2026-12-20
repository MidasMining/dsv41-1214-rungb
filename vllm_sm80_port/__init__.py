# SPDX-License-Identifier: Apache-2.0
"""EXL3 port overlay package (from Morrow's vllm_sm80, adapted to this tree).

Registers the port's environment variables into vLLM's lazy table at import
time: the fork registered them from its plugin entry points, which this port
does not install, and readers (kernels_exl3.hybrid, .quant, .ops) run before
any engine component that could call the registration explicitly.
"""
from vllm_sm80_port.plugin import register_fork_env_vars

register_fork_env_vars()
