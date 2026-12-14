from typing import Any

import law

from needle.tasks.base.downstream import describe_downstream_tasks


class DownstreamListingMixin(law.Task):
    """Mixin that appends the configured downstream tasks to the ``--print-status`` output.

    ``DownstreamTask`` cannot show the user's wrapped tasks in the dependency tree (they are only
    known after the config is read), so ``--print-status`` lists them separately: their names, a
    short description, what they require and how many branches they expand to. Requires the
    task to provide a ``config`` (see ``HydraParamsMixin``).
    """

    def _print_status(self, args: Any) -> Any:
        skip_abort = super()._print_status(args)
        print("")
        print(describe_downstream_tasks(self.config.downstream_tasks))  # type: ignore[attr-defined]
        return skip_abort
