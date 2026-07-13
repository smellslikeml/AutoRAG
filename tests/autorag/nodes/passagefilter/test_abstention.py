import numpy as np
import pytest

from autorag.nodes.passagefilter import AbstentionFilter
from autorag.support import get_support_modules
from tests.autorag.nodes.passagefilter.test_passage_filter_base import (
	contents_example,
	scores_example,
	ids_example,
	project_dir,
	previous_result,
)


@pytest.fixture
def abstention_filter_instance():
	return AbstentionFilter(project_dir=project_dir, previous_result=previous_result)


def test_abstention_filter_registered():
	# The registry lookup is the production call site wiring in support.py.
	assert get_support_modules("abstention_filter") is AbstentionFilter
	assert get_support_modules("AbstentionFilter") is AbstentionFilter


def test_abstention_by_rate(abstention_filter_instance):
	# scores_example "1-2" gaps: query0 -> 0.3, query1 -> 0.4.
	# abstention_rate=0.5 drops the single least-confident query (query0).
	contents, ids, scores = abstention_filter_instance._pure(
		contents_example,
		scores_example,
		ids_example,
		abstention_rate=0.5,
	)
	assert contents[0] == [] and ids[0] == [] and scores[0] == []
	assert contents[1] == contents_example[1]
	assert scores[1] == scores_example[1]


def test_abstention_by_threshold(abstention_filter_instance):
	contents, ids, scores = abstention_filter_instance._pure(
		contents_example,
		scores_example,
		ids_example,
		confidence_method="1-2",
		confidence_threshold=0.35,
	)
	# query0 gap 0.3 < 0.35 abstains; query1 gap 0.4 >= 0.35 is kept.
	assert contents[0] == []
	assert len(contents[1]) == len(contents_example[1])


def test_abstention_keeps_all_when_rate_zero(abstention_filter_instance):
	contents, ids, scores = abstention_filter_instance._pure(
		contents_example,
		scores_example,
		ids_example,
		abstention_rate=0.0,
	)
	assert contents == contents_example
	assert all(len(c) > 0 for c in contents)


def test_abstention_confidence_methods(abstention_filter_instance):
	for method in ["max", "std", "1-2"]:
		conf = AbstentionFilter._confidence(scores_example[0], method)
		assert isinstance(conf, float)


def test_abstention_numpy_scores(abstention_filter_instance):
	numpy_scores = np.array([[0.1, 0.8, 0.1, 0.5], [0.1, 0.2, 0.7, 0.3]])
	contents, ids, scores = abstention_filter_instance._pure(
		contents_example,
		numpy_scores,
		ids_example,
		abstention_rate=0.5,
	)
	assert contents[0] == []
	assert len(contents[1]) == 4


def test_abstention_filter_node():
	result_df = AbstentionFilter.run_evaluator(
		project_dir=project_dir,
		previous_result=previous_result,
		abstention_rate=0.5,
	)
	for column_name in ["retrieved_contents", "retrieved_ids", "retrieve_scores"]:
		assert column_name in result_df.columns
	filtered = result_df["retrieved_contents"].tolist()
	# At least one query abstained (empty) at this abstention rate.
	assert any(len(c) == 0 for c in filtered)
