"""Long/flat prediction signals with the study's existing entry/exit timing."""


class PredictionStrategy:
    def __init__(self, predictions):
        self.signals = {}
        for row in predictions.itertuples(index=False):
            self.signals[row.target_entry_date] = "LONG" if row.predicted_return > 0 else "FLAT"
            # A subsequent prediction at this open takes precedence over expiry.
            self.signals.setdefault(row.target_exit_date, "FLAT")

    def on_bar(self, timestamp):
        return self.signals.get(timestamp, "NO_CHANGE")
