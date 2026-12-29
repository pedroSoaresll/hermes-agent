"""The store holder's ``state_meta`` prefix read returns nothing for an empty prefix."""
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


def test_empty_prefix(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.state_meta.set("loop:s1", "1")
        assert raw_holder(store).list_meta_prefix("") == []


def test_a_prefix_nobody_uses_never_reads_the_stored_values(tmp_path, monkeypatch):
    """Idle gateway watchers run this every few seconds; one live store holds 24 MB of values."""
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.state_meta.set("gateway.policy", "x" * 100_000)
        holder = raw_holder(store)
        asked = []
        read_all = holder._read_all
        monkeypatch.setattr(holder, "_read_all", lambda sql, params=(): asked.append((sql, params)) or read_all(sql, params))
        assert holder.list_meta_prefix("loop:") == []
        [(sql, params)] = asked
        steps = [row[3] for row in read_all("EXPLAIN QUERY PLAN " + sql, params)]
        reads = [step for step in steps if "state_meta" in step]
        assert reads
        for step in reads:
            assert "COVERING INDEX" in step or "INTEGER PRIMARY KEY" in step, steps
