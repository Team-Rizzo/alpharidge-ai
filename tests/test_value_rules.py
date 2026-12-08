from datetime import datetime, timedelta, timezone

import pytest

from alpharidge_ai.judge import combine
from alpharidge_ai.schema import Claim
from alpharidge_ai.schema import types
from alpharidge_ai.validator import reverify
from alpharidge_ai.validator.judge import verdict_body
from alpharidge_ai.verify.release import dateline_wire, page_release, wire_credit

from tests.test_judge import model_answers, pick

START = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
START_MS = int(START.timestamp() * 1000)
OK = {"fixed_check": {"passed": True}, "kind": "claim"}


@pytest.fixture(autouse=True)
def _no_switch(monkeypatch):
    monkeypatch.setattr(types, "_switch", None)
    for k in ("EL_PAY_TABLE", "EL_PAY_TABLE_FROM_MS", "EL_EVENT_PAY_X", "EL_SCOOP_PREMIUM",
              "EL_SCOOP_MISS_DEBT_X"):
        monkeypatch.delenv(k, raising=False)


def launch(**kw):
    out = dict(kind="event", headline="Acme launches Widget", event_type="product_launch",
               category="technology", event_date="2026-12-10",
               source_url="https://news.example.org/acme-widget",
               actors=[{"id_scheme": "other", "id": "a", "role": "company", "name": "Acme Inc."}],
               facts=[{"field": "product", "value": "Widget"}],
               quote="Acme Inc. on Thursday launched Widget, its new home robot, the company said.")
    out.update(kw)
    return Claim(**out)


def answers(**kw):
    return model_answers(q0=pick("same", same=0.9), **kw)


def ld(provider):
    return ('<script type="application/ld+json">{"@type": "NewsArticle", "provider": '
            '{"@type": "Organization", "name": "%s"}}</script>' % provider)


def test_a_release_is_known_by_its_wire_credit_or_its_dateline():
    assert wire_credit(ld("PR Newswire")) == "prnewswire"
    assert wire_credit(ld("GlobeNewswire")) == "globenewswire"
    assert wire_credit(ld("Reuters")) is None
    assert dateline_wire("NEW YORK, Dec. 4, 2026 /PRNewswire/ -- Acme today") == "prnewswire"
    assert dateline_wire("TOKYO, December 04, 2026--(BUSINESS WIRE)--Kioxia") == "businesswire"
    assert dateline_wire("AUSTIN, Texas, Dec. 4, 2026 (GLOBE NEWSWIRE) -- Acme") == "globenewswire"
    assert dateline_wire("VANCOUVER (Newsfile Corp. - December 4, 2026) - Acme") == "newsfile"
    assert dateline_wire("Acme said its sales rose, according to a Business Wire report") is None
    assert dateline_wire(None) is None
    assert page_release("", "Reuters - Acme launched Widget on Thursday.") is None
    # Only the top of the page is read: a wire named deep in a news story is not a dateline.
    assert page_release("", "x" * 2000 + " (BUSINESS WIRE) ") is None


def test_a_launch_from_a_release_is_not_paid_and_other_types_from_one_are():
    rec = combine.combined([{**OK, "release": "prnewswire", "answers": answers()}], launch())
    assert (rec["outcome"], rec["reason"], rec["release"]) == ("reject", "release_source",
                                                               "prnewswire")
    # One judge's page credit is enough.
    two = [{**OK, "release": None, "answers": answers()},
           {**OK, "release": "businesswire", "answers": answers()}]
    assert combine.combined(two, launch())["reason"] == "release_source"
    # A release address or a dateline in the quote is a release without any page credit.
    wire = launch(source_url="https://www.prnewswire.com/news-releases/acme-widget-302.html")
    assert combine.combined([{**OK, "release": None, "answers": answers()}],
                            wire)["reason"] == "release_source"
    dated = launch(quote="SEATTLE, Dec. 10, 2026 /PRNewswire/ -- Acme Inc. today launched Widget.")
    assert combine.combined([{**OK, "release": None, "answers": answers()}],
                            dated)["reason"] == "release_source"
    news = combine.combined([{**OK, "release": None, "answers": answers()}], launch())
    assert news["outcome"] == "pass" and news["release"] is None
    deal = launch(event_type="merger_acquisition", headline="Acme to acquire Beta",
                  actors=[{"id_scheme": "other", "id": "a", "role": "acquirer", "name": "Acme"}],
                  facts=[], quote="Acme Inc. agreed on Thursday to acquire Beta Systems.")
    got = combine.combined([{**OK, "release": "prnewswire", "answers": answers()}], deal)
    assert got["release"] == "prnewswire" and got.get("reason") != "release_source"


def test_bodies_from_before_the_value_table_combine_as_before():
    c = launch()
    old = combine.combined([{**OK, "answers": answers()}], c)
    assert old["outcome"] == "pass" and "release" not in old and "pay_tier" not in old
    # Every body must carry the field: a mix combines by the old rules.
    mixed = [{**OK, "answers": answers()}, {**OK, "release": "prnewswire", "answers": answers()}]
    assert "release" not in combine.combined(mixed, c)


def test_a_claim_the_judge_reads_as_a_lower_tier_type_is_paid_at_that_tier():
    funding = launch(event_type="funding", headline="Acme raises $5M",
                     facts=[{"field": "amount", "value": 5, "unit": "usd_millions"}],
                     quote="Acme Inc. said on Thursday it raised $5 million.")
    low = combine.combined([{**OK, "release": None,
                             "answers": answers(kind=pick("partnership", partnership=0.8))}],
                           funding)
    assert low["pay_tier"] == "low"
    unsure = combine.combined([{**OK, "release": None,
                                "answers": answers(kind=pick("partnership", partnership=0.5))}],
                              funding)
    assert "pay_tier" not in unsure
    higher = combine.combined([{**OK, "release": None,
                                "answers": answers(kind=pick("funding", funding=0.9))}], launch())
    assert "pay_tier" not in higher


def test_a_validator_reverifies_pay_at_the_records_tier():
    received = START + timedelta(minutes=1)
    types.set_pay_switch({"pay_table": "value", "from_ms": START_MS})
    c = launch(event_type="funding", facts=[{"field": "amount", "value": 5, "unit": "usd_millions"}])
    low = types.event_price("low", received)
    item = {"route": "event", "points": 0.4 * low, "factors": {"base": low, "T": 1.0, "A": 1.0},
            "judge": {"pay_tier": "low"}, "published_at": None}
    assert reverify.paid_right(item, c, received)
    item["judge"] = {}
    assert not reverify.paid_right(item, c, received)


def test_judges_name_the_release_only_under_the_value_table():
    class Page:
        html, text = ld("PR Newswire"), "Acme launched Widget."
    item = {"key": "k", "claim_id": 1, "kind": "claim"}
    assert b'"release"' not in verdict_body(item, launch(), "h", {}, True, None, Page())
    types.set_pay_switch({"pay_table": "value", "from_ms": 1})
    assert b'"release":"prnewswire"' in verdict_body(item, launch(), "h", {}, True, None, Page())
    confirm = {**item, "kind": "confirm"}
    assert b'"release"' not in verdict_body(confirm, launch(), "h", {}, True, None, Page())


def test_a_release_heading_marks_a_release():
    assert dateline_wire("EX-99.1 Exhibit 99.1 FOR IMMEDIATE RELEASE Acme Inc. today") == "release"


def test_release_credits_in_other_forms_and_bad_markup():
    assert wire_credit('<script type="application/ld+json">{"author": "PR Newswire"}</script>'
                       ) == "prnewswire"
    assert wire_credit(ld("Cision PR Newswire")) == "prnewswire"
    assert wire_credit(ld("GlobeNewswire, Inc.")) == "globenewswire"
    assert wire_credit('<script type="application/ld+json">{"author": {"name": "x", '
                       '"url": "http://[bad"}}</script>') is None
    assert dateline_wire("NEW YORK, Dec. 4, 2026 /PRNewswire-FirstCall/ -- Acme") == "prnewswire"


def test_a_site_named_like_an_ir_host_is_not_a_release():
    news = launch(source_url="https://www.investors.com/news/technology/acme-widget/")
    assert combine.combined([{**OK, "release": None, "answers": answers()}],
                            news)["outcome"] == "pass"
    ir = launch(source_url="https://investors.acme.com/news/acme-widget")
    assert combine.combined([{**OK, "release": None, "answers": answers()}],
                            ir)["reason"] == "release_source"


def test_a_claim_on_a_results_release_keeps_its_own_tier():
    layoffs = launch(event_type="layoffs", headline="Acme cuts 500 jobs",
                     facts=[{"field": "jobs_cut", "value": 500}],
                     quote="Acme Inc. said on Thursday it will cut 500 jobs.")
    rec = combine.combined([{**OK, "release": None,
                             "answers": answers(kind=pick("earnings", earnings=0.9))}], layoffs)
    assert "pay_tier" not in rec


def test_reverify_ignores_the_prompt_version_and_refuses_value_fields_the_bodies_lack(
        monkeypatch):
    import json
    c = launch()
    bodies = [{**OK, "key": "k", "claim_id": "1", "as": "product_launch", "release": None,
               "answers": answers()}]
    rec = {**combine.combined(bodies, c), "posts": [
        {"validator": "v1", "body": json.dumps(bodies[0])}]}
    monkeypatch.setattr(reverify, "post_signed", lambda p: True)
    assert reverify.panel_problem(rec, "1", c, {"v1"}) is None
    assert reverify.panel_problem({**rec, "prompt_version": "v18"}, "1", c, {"v1"}) is None
    old = [{k: v for k, v in bodies[0].items() if k != "release"}]
    plain = {**combine.combined(old, c), "posts": [{"validator": "v1",
                                                     "body": json.dumps(old[0])}]}
    assert reverify.panel_problem(plain, "1", c, {"v1"}) is None
    assert reverify.panel_problem({**plain, "pay_tier": "low"}, "1", c,
                                  {"v1"}) == "verdict_mismatch"
