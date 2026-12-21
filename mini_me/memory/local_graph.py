"""Embedded Ladybug projection for GraphitiIndex. No cloud or embeddings."""

from types import SimpleNamespace

import real_ladybug as lbug

from .search import mentioned_values


class LocalGraph:
    def __init__(self, path):
        self.db = lbug.Database(str(path), buffer_pool_size=64 * 1024 * 1024, max_num_threads=2)
        self.conn = lbug.Connection(self.db)
        self.conn.execute(
            "CREATE NODE TABLE IF NOT EXISTS Subject(uuid STRING, name STRING, "
            "group_id STRING, PRIMARY KEY (uuid))"
        )
        self.conn.execute(
            "CREATE NODE TABLE IF NOT EXISTS Value(uuid STRING, name STRING, "
            "group_id STRING, PRIMARY KEY (uuid))"
        )
        self.conn.execute(
            "CREATE REL TABLE IF NOT EXISTS Fact(FROM Subject TO Value, "
            "name STRING, topic STRING, attr STRING, card_id STRING, group_id STRING, "
            "event_id STRING, entity_id STRING, occurred_at INT64)"
        )
        columns = {row[1] for row in self._all("CALL table_info('Fact') RETURN *", {})}
        for name, definition in (("event_id", "STRING DEFAULT ''"),
                                 ("entity_id", "STRING DEFAULT ''"), ("occurred_at", "INT64")):
            if name not in columns:
                self.conn.execute(f"ALTER TABLE Fact ADD {name} {definition}")

    def close(self):
        self.conn.close()
        self.db.close()

    def clear(self):
        self.conn.execute("MATCH (s:Subject) DETACH DELETE s")
        self.conn.execute("MATCH (v:Value) DETACH DELETE v")

    def _all(self, query, params):
        result = self.conn.execute(query, params)
        rows = []
        while result.has_next():
            rows.append(result.get_next())
        return rows

    def _event_meta(self, edge):
        attrs = edge.attributes if isinstance(getattr(edge, "attributes", None), dict) else {}
        event_id = attrs.get("event_id") or ""
        entity_id = attrs.get("entity_id") or ""
        occurred = attrs.get("occurred_at")
        if type(occurred) is not int:
            occurred = None
        return str(event_id), str(entity_id), occurred

    async def add_triplet(self, source_node, edge, target_node):
        card_id = edge.attributes["card_id"]
        gid = edge.group_id
        event_id, entity_id, occurred_at = self._event_meta(edge)
        self.conn.execute(
            "MERGE (s:Subject {uuid: $uuid}) SET s.name = $name, s.group_id = $gid",
            {"uuid": source_node.uuid, "name": source_node.name, "gid": source_node.group_id},
        )
        self.conn.execute(
            "MERGE (v:Value {uuid: $uuid}) SET v.name = $name, v.group_id = $gid",
            {"uuid": target_node.uuid, "name": target_node.name, "gid": target_node.group_id},
        )
        self.conn.execute(
            "MATCH (s:Subject {uuid: $su}), (v:Value {uuid: $vu}) "
            "MERGE (s)-[f:Fact {card_id: $cid}]->(v) "
            "SET f.name = $key, f.topic = $topic, f.attr = $attr, f.group_id = $gid, "
            "f.event_id = $eid, f.entity_id = $ent, f.occurred_at = $occ_day",
            {"su": source_node.uuid, "vu": target_node.uuid, "cid": card_id, "key": edge.name,
             "attr": edge.name.rpartition("/")[2], "topic": edge.name.rpartition("/")[0], "gid": gid,
             "eid": event_id, "ent": entity_id, "occ_day": occurred_at},
        )
        return SimpleNamespace(edges=[edge])

    async def search(self, question, group_ids):
        if not question or not group_ids:
            return []
        params = {"groups": list(group_ids), "q": question}
        # A topic is explicit, e.g. 露营/地点. Traverse from a named value via
        # the same subject to the requested sibling, never across groups.
        related = self._all(
            "MATCH (a:Value)<-[r:Fact]-(s:Subject)-[f:Fact]->(v:Value) "
            "WHERE s.group_id IN $groups AND r.group_id = s.group_id "
            "AND f.group_id = s.group_id AND r.topic <> '' AND r.topic = f.topic "
            "AND r.card_id <> f.card_id AND r.event_id = f.event_id "
            "AND r.entity_id = f.entity_id AND size(a.name) >= 2 AND contains($q, a.name) "
            "AND contains($q, f.attr) "
            "RETURN DISTINCT f.group_id, f.card_id, a.name "
            "ORDER BY a.name, f.card_id", params)
        # Discard a partial place name if all its mentions are inside a longer one.
        if related:
            matched = mentioned_values(question, (row[2] for row in related))
            related = [(group, cid) for group, cid, name in related if name in matched][:20]
            if not related:
                return []
        # Qualifying by an anchor is stricter than a global attribute match.
        direct = [] if related else self._all(
            "MATCH (s:Subject)-[f:Fact]->(v:Value) WHERE s.group_id IN $groups "
            "AND f.group_id = s.group_id AND (contains($q, f.name) OR "
            "(size(v.name) >= 2 AND contains($q, v.name))) "
            "RETURN DISTINCT f.group_id, f.card_id ORDER BY f.card_id LIMIT 20", params)
        return [{"group_id": group, "attributes": {"card_id": cid}}
                for group, cid in related + direct]

    def event_cards(self, group_id, event_id):
        if not group_id or not event_id:
            return []
        rows = self._all(
            "MATCH (s:Subject)-[f:Fact]->(v:Value) "
            "WHERE f.group_id = $gid AND s.group_id = $gid AND f.event_id = $eid "
            "RETURN DISTINCT f.card_id ORDER BY f.card_id",
            {"gid": group_id, "eid": event_id},
        )
        return [row[0] for row in rows]
