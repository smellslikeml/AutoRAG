from typing import List, Tuple

import pandas as pd

from autorag.nodes.passagefilter.base import BasePassageFilter
from autorag.utils.util import convert_inputs_to_list, result_to_dataframe


class AbstentionFilter(BasePassageFilter):
	"""
	Score-distribution-based abstention for reranked passages.

	Adapted from "Towards Trustworthy Reranking: A Simple yet Effective
	Abstention Mechanism" (Gisserot-Boukhlef et al., arXiv:2402.12997).

	Unlike the other passage filters, this one can return an *empty* passage
	set for a query when the reranker looks unconfident. The intuition from
	the paper is that a trustworthy reranker should decline to answer rather
	than surface likely-irrelevant passages. Confidence is read directly off
	the score distribution (reference-free), so no calibration labels are
	needed.
	"""

	@result_to_dataframe(["retrieved_contents", "retrieved_ids", "retrieve_scores"])
	def pure(self, previous_result: pd.DataFrame, *args, **kwargs):
		_, contents, scores, ids = self.cast_to_run(previous_result)
		return self._pure(contents, scores, ids, *args, **kwargs)

	def _pure(
		self,
		contents_list: List[List[str]],
		scores_list: List[List[float]],
		ids_list: List[List[str]],
		confidence_method: str = "1-2",
		confidence_threshold: float = None,
		abstention_rate: float = 0.1,
		reverse: bool = False,
	) -> Tuple[List[List[str]], List[List[str]], List[List[float]]]:
		"""
		Abstain (drop every passage) for low-confidence queries.

		Confidence is computed from the reranked score distribution alone.
		A query keeps all of its passages when confident and returns empty
		lists when the reranker is judged unreliable for that query.

		:param contents_list: List of content strings for each query.
		:param scores_list: List of scores for each content.
		:param ids_list: List of ids for each content.
		:param confidence_method: How to read confidence off the score
			distribution. One of:
			- "1-2": gap between the top-1 and top-2 scores (default).
			- "max": the single highest score.
			- "std": standard deviation of the scores.
			These are the parameter-free, reference-free signals from the paper.
		:param confidence_threshold: Absolute confidence below which a query
			abstains. When given, it takes precedence over ``abstention_rate``.
		:param abstention_rate: Fraction of the batch to abstain on when no
			absolute threshold is supplied. The least-confident queries are
			dropped first, mirroring the paper's abstention-rate protocol.
			Default is 0.1 (abstain on the least-confident 10%).
		:param reverse: If True, the lower the score, the better. Scores are
			flipped internally so higher always means more relevant.
		:return: Filtered lists of contents, ids, and scores. Abstained
			queries carry empty lists.
		"""
		confidences = [
			self._confidence(scores, confidence_method, reverse)
			for scores in scores_list
		]

		if confidence_threshold is not None:
			keep_flags = [c >= confidence_threshold for c in confidences]
		else:
			keep_flags = self._keep_by_rate(confidences, abstention_rate)

		remain_content_list = [
			contents if keep else []
			for contents, keep in zip(contents_list, keep_flags)
		]
		remain_ids_list = [
			ids if keep else [] for ids, keep in zip(ids_list, keep_flags)
		]
		remain_scores_list = [
			list(scores) if keep else []
			for scores, keep in zip(scores_list, keep_flags)
		]

		return remain_content_list, remain_ids_list, remain_scores_list

	@staticmethod
	@convert_inputs_to_list
	def _confidence(
		scores_list: List[float], method: str, reverse: bool = False
	) -> float:
		"""
		Read a reference-free confidence value off a single query's scores.

		A flat score distribution (no clear winner) reads as low confidence;
		a distribution with one clear peak reads as high confidence.
		"""
		assert isinstance(scores_list, list), "scores_list must be a list."
		if not scores_list:
			return 0.0

		adjusted = [-s for s in scores_list] if reverse else list(scores_list)

		if method == "max":
			return float(max(adjusted))
		if method == "std":
			mean = sum(adjusted) / len(adjusted)
			variance = sum((s - mean) ** 2 for s in adjusted) / len(adjusted)
			return float(variance**0.5)
		if method == "1-2":
			if len(adjusted) < 2:
				return float(max(adjusted))
			top_two = sorted(adjusted, reverse=True)[:2]
			return float(top_two[0] - top_two[1])
		raise ValueError(
			f"Unknown confidence_method '{method}'. Use one of 'max', 'std', '1-2'."
		)

	@staticmethod
	def _keep_by_rate(confidences: List[float], abstention_rate: float) -> List[bool]:
		"""
		Keep the most-confident queries, abstaining on the least-confident
		``abstention_rate`` fraction of the batch.
		"""
		if not 0.0 <= abstention_rate <= 1.0:
			raise ValueError("abstention_rate must be between 0.0 and 1.0.")

		num_queries = len(confidences)
		num_abstain = int(num_queries * abstention_rate)
		if num_abstain <= 0:
			return [True] * num_queries

		ranked = sorted(range(num_queries), key=lambda i: confidences[i])
		abstain_indices = set(ranked[:num_abstain])
		return [i not in abstain_indices for i in range(num_queries)]
