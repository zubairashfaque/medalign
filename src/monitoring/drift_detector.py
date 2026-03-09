"""Production monitoring and drift detection for MedAlign."""

from collections import defaultdict
from datetime import datetime

from loguru import logger


class DriftDetector:
    """Monitors input and output distributions for drift detection."""

    def __init__(self, window_size: int = 1000) -> None:
        self.window_size = window_size
        self.input_lengths: list[int] = []
        self.output_lengths: list[int] = []
        self.confidence_scores: list[float] = []
        self.topic_counts: dict[str, int] = defaultdict(int)
        self._baseline_stats: dict = {}

    def record(
        self,
        input_text: str,
        output_text: str,
        confidence: float = 0.0,
    ) -> None:
        """Record a prediction for monitoring.

        Args:
            input_text: Input question.
            output_text: Generated answer.
            confidence: Model confidence score.
        """
        self.input_lengths.append(len(input_text))
        self.output_lengths.append(len(output_text))
        self.confidence_scores.append(confidence)

        # Trim to window
        if len(self.input_lengths) > self.window_size:
            self.input_lengths = self.input_lengths[-self.window_size :]
            self.output_lengths = self.output_lengths[-self.window_size :]
            self.confidence_scores = self.confidence_scores[-self.window_size :]

    def set_baseline(self) -> None:
        """Set current statistics as baseline for drift comparison."""
        self._baseline_stats = self.get_current_stats()
        logger.info(f"Baseline set: {self._baseline_stats}")

    def get_current_stats(self) -> dict:
        """Get current distribution statistics."""
        if not self.input_lengths:
            return {}
        return {
            "n_samples": len(self.input_lengths),
            "avg_input_length": sum(self.input_lengths) / len(self.input_lengths),
            "avg_output_length": sum(self.output_lengths) / len(self.output_lengths),
            "avg_confidence": sum(self.confidence_scores) / len(self.confidence_scores),
            "timestamp": datetime.now().isoformat(),
        }

    def check_drift(self, threshold: float = 0.3) -> dict:
        """Check for drift against baseline.

        Args:
            threshold: Relative change threshold for alerting.

        Returns:
            Dict with drift indicators.
        """
        if not self._baseline_stats:
            return {"drift_detected": False, "reason": "No baseline set"}

        current = self.get_current_stats()
        if not current:
            return {"drift_detected": False, "reason": "No data"}

        alerts = []
        for key in ["avg_input_length", "avg_output_length", "avg_confidence"]:
            baseline_val = self._baseline_stats.get(key, 0)
            current_val = current.get(key, 0)
            if baseline_val > 0:
                change = abs(current_val - baseline_val) / baseline_val
                if change > threshold:
                    alerts.append(f"{key}: {change:.1%} change")

        drift_detected = len(alerts) > 0
        if drift_detected:
            logger.warning(f"Drift detected: {alerts}")

        return {
            "drift_detected": drift_detected,
            "alerts": alerts,
            "current_stats": current,
            "baseline_stats": self._baseline_stats,
        }
