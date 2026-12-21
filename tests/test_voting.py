import numpy as np
import pytest

from bd24.core.voting import MemberRecalls, combine_votes, pairwise_agreement, vote_weights


def test_new_members_start_neutral():
    assert (MemberRecalls(3, 2).values == 0.5).all()


def test_recalls_match_hand_computation():
    r = MemberRecalls(2, 2, fading=1)
    y = np.array([0, 0, 1])
    r.update(np.array([[0, 0, 0], [0, 1, 1]]), y)
    # (hits + 1) / (seen + 2)
    np.testing.assert_allclose(r.values, [[3 / 4, 1 / 3], [2 / 4, 2 / 3]])


def test_recalls_do_not_depend_on_batch_size():
    rng = np.random.default_rng(0)
    y, votes = rng.integers(0, 3, 200), rng.integers(0, 3, (4, 200))
    whole, one_by_one = MemberRecalls(4, 3, 0.9), MemberRecalls(4, 3, 0.9)
    whole.update(votes, y)
    for i in range(200):
        one_by_one.update(votes[:, i : i + 1], y[i : i + 1])
    np.testing.assert_allclose(whole.values, one_by_one.values)


def test_majority_samples_do_not_change_minority_recall():
    r = MemberRecalls(1, 2, fading=0.9)
    r.update(np.array([[1, 0]]), np.array([1, 1]))
    before = r.values[0, 1]
    r.update(np.zeros((1, 1000), dtype=int), np.zeros(1000, dtype=int))
    assert r.values[0, 1] == before


def test_recall_weights_let_a_good_minority_member_win():
    # one member votes 1, two vote 0
    votes = np.array([[1], [0], [0]])
    recalls = np.array([[0.9, 0.9], [0.4, 0.1], [0.4, 0.1]])
    assert combine_votes(votes, vote_weights(recalls, "uniform")).tolist() == [0]
    assert combine_votes(votes, vote_weights(recalls, "recall")).tolist() == [1]


def test_gmean_variant_silences_an_always_minority_member():
    # member 0 always predicts 1; member 1 is good on both classes
    votes = np.array([[1], [0]])
    recalls = np.array([[0.01, 0.99], [0.9, 0.9]])
    assert combine_votes(votes, vote_weights(recalls, "recall")).tolist() == [1]
    assert combine_votes(votes, vote_weights(recalls, "recall_gmean")).tolist() == [0]


def test_ties_go_to_the_lower_label():
    assert combine_votes(np.array([[1], [0]]), np.ones((2, 2))).tolist() == [0]


def test_pairwise_agreement_matches_hand_computation():
    # record 0: all three pairs agree; record 1: one pair of three agrees
    assert pairwise_agreement(np.array([[0, 0], [0, 0], [0, 1]])) == pytest.approx(2 / 3)
    assert np.isnan(pairwise_agreement(np.array([[0, 1]])))


def test_unknown_voting_is_rejected():
    with pytest.raises(ValueError):
        vote_weights(np.ones((1, 2)), "majority")
