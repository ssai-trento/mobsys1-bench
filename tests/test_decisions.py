"""Decision points on generated session splits."""
import pytest

from conftest import checkins, grid_traces
from mobsys1.decisions import decision_table, sequences, target_positions
from mobsys1.sessions import day_sessions, deepmove_sessions

LOOSE = dict(trace_min=3, global_visit=2, hour_gap=24, min_gap=30, session_min=2, session_max=6,
             sessions_min=2, train_split=0.7)


def splits(seed):
    yield deepmove_sessions(checkins(seed), LOOSE)
    yield day_sessions(grid_traces(seed), {"history_frac": 0.7, "merge_stays": True})


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("targets", ["last", "all"])
def test_targets(seed, targets):
    for rec in splits(seed):
        for _, seq in sequences(rec):
            pos = target_positions(seq, targets)
            for p in pos:
                assert seq["is_test"].iat[p] and seq["session"].iat[p] == seq["session"].iat[p - 1]
            # per test session with >= 2 records: one target (last) or all but its first record (all)
            test = seq[seq.is_test]
            expect = {s: (1 if targets == "last" else len(g) - 1) for s, g in test.groupby("session") if len(g) > 1}
            got = seq.iloc[pos].groupby("session").size().to_dict() if len(pos) else {}
            assert got == expect
            if targets == "last":
                assert all(p == seq.index[seq.session == seq.session.iat[p]].max() for p in pos)


@pytest.mark.parametrize("seed", range(3))
def test_decision_table(seed):
    for rec in splits(seed):
        d = decision_table("t", "src", rec)
        assert d["id"].is_unique
        assert (d["id"] == "t:src:" + d["user_id"] + ":" + d["pos"].astype(str)).all()
        assert set(d["user_id"]) <= set(rec.loc[rec.split == "train", "user_id"])
