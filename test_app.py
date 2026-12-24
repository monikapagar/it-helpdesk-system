import db
import ml

def test_ticket_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "PATH", str(tmp_path / "t.db"))
    db.init()
    ticket_id = db.add("VPN", "vpn keeps disconnecting", "Network", "Medium")
    db.set_status(ticket_id, "Resolved")
    assert db.all_tickets().iloc[0].status == "Resolved"

def test_prediction_and_similarity():
    assert ml.predict("forgot my password")[0] == "Access"
    found = ml.similar("vpn disconnecting", [(1, "vpn keeps disconnecting"), (2, "printer toner")])
    assert found[0][0] == 1
