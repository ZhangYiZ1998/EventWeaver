"""Training callbacks for stable checkpoint naming."""

from lightning.pytorch.callbacks import ModelCheckpoint

class CustomModelCheckpoint(ModelCheckpoint):
    """Lightning checkpoint callback with a stable name for ``save_last``.

    All checkpoint cadence, monitored metric, destination, and retention
    behavior come from :class:`lightning.pytorch.callbacks.ModelCheckpoint`.
    This subclass only post-processes the formatted filename when ``save_last``
    is enabled; it does not save files or mutate trainer configuration itself.
    """

    def format_checkpoint_name(self, *args, **kwargs):
        """Format a checkpoint name and replace the epoch template for last.ckpt.

        Args:
            *args: Positional arguments accepted by Lightning's formatter.
            **kwargs: Keyword arguments accepted by Lightning's formatter.

        Returns:
            The parent-formatted filename, with the literal ``{epoch:02d}``
            replaced by ``last`` when ``save_last`` is true.
        """
        filename = super().format_checkpoint_name(*args, **kwargs)
        if self.save_last:
            filename = filename.replace("{epoch:02d}", "last")
        return filename
