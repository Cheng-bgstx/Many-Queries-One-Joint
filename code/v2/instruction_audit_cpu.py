"""Run instruction_audit.main() on the CPU (both GPUs are busy): distillation fits use dev='cpu'."""
import inspect
import sys

import joints  # noqa: E402
import instruction_audit  # noqa: E402

names = list(inspect.signature(joints.distill_mixture).parameters)[1:]
defaults = list(joints.distill_mixture.__defaults__)
defaults[names.index('dev')] = 'cpu'
joints.distill_mixture.__defaults__ = tuple(defaults)
instruction_audit.distill_mixture = joints.distill_mixture
instruction_audit.main()
