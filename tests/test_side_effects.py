"""The side-effect finder, with a stand-in for the model and for PubMed."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from scripts.app import Finder, make_handler
from src import BC5CDRDataLoader, BioTokenizer
from src.pubmed import Paper, build_query, parse_papers
from src.side_effects import find_side_effects, group_key, split_sentences

MEDICINES = ["famotidine", "Famotidine", "cisplatin", "doxorubicin", "DOX", "lithium", "Lithium"]
PROBLEMS = ["delirium", "Delirium", "ulcers", "ulcer", "seizures", "seizure", "nausea",
            "torsades de pointes", "TdP", "heart failure"]


class WordList:
    """Finds the names above, as the trained model would."""

    def find_entities(self, texts):
        return [self._find(text) for text in texts]

    def _find(self, text):
        found, taken = [], set()
        for kind, names in (("Chemical", MEDICINES), ("Disease", PROBLEMS)):
            for name in sorted(names, key=len, reverse=True):
                start = text.find(name)
                while start >= 0:
                    end = start + len(name)
                    if not taken & set(range(start, end)):
                        taken |= set(range(start, end))
                        found.append({"entity_type": kind, "start_char": start,
                                      "end_char": end, "text": name})
                    start = text.find(name, end)
        return sorted(found, key=lambda e: e["start_char"])


def paper(abstract, title="A report", pmid="1"):
    return Paper(pmid=pmid, title=title, abstract=abstract, year="2001")


def find(medicine, *abstracts):
    answer = find_side_effects(
        medicine, [paper(a, pmid=str(i)) for i, a in enumerate(abstracts)], WordList()
    )
    return ([p["name"] for p in answer["blamed"]], [p["name"] for p in answer["mentioned"]])


@pytest.mark.parametrize("sentence", [
    "Famotidine-associated delirium.",
    "We saw famotidine induced delirium in six patients.",
    "Famotidine caused delirium.",
    "Delirium caused by famotidine is rare.",
    "Treatment of famotidine-induced delirium is simple.",
    "Famotidine delirium.",
    "Famotidine caused nausea and delirium.",
])
def test_blamed(sentence):
    assert "delirium" in find("famotidine", sentence)[0]


@pytest.mark.parametrize("sentence", [
    "Famotidine is effective in ulcers.",
    "Famotidine was given to patients with ulcers.",
    "The ulcers treated with famotidine healed.",
    "Famotidine did not cause ulcers.",
    "Famotidine for nausea-induced ulcers.",
    "Famotidine-related effects were seen in ulcers patients.",
    "Famotidine has side effects in ulcers.",
    "Children with ulcers after famotidine were seen.",
    "Stopping famotidine results in ulcers.",
    "Withdrawal of famotidine caused ulcers.",
    "Famotidine caused nausea in patients with ulcers.",
    "Famotidine-associated effects in people without ulcers.",
    "We saw ulcers following nausea in a famotidine user.",
    "Famotidine and cisplatin-induced ulcers were compared.",
])
def test_only_mentioned(sentence):
    blamed, mentioned = find("famotidine", sentence)
    assert "ulcers" in mentioned and "ulcers" not in blamed


def test_other_sentences_do_not_count():
    assert find("famotidine", "Famotidine was given. Then nausea was seen.") == ([], [])


def test_short_names_are_understood():
    text = "We gave doxorubicin (DOX) and saw torsades de pointes (TdP). DOX caused TdP."
    assert find("doxorubicin", text) == (["torsades de pointes"], [])


def test_broken_names_are_left_out(monkeypatch):
    monkeypatch.setattr(f"{__name__}.PROBLEMS", [", gastric (", "loss of", "seizure"])
    text = "Lithium caused seizure, gastric (rare) and loss of hair."
    assert find("lithium", text) == (["seizure"], [])


def test_papers_are_counted_once():
    answer = find_side_effects("lithium", [
        paper("Lithium caused seizures. Lithium caused seizures again.", pmid="1"),
        paper("A seizure was caused by lithium.", pmid="2"),
        paper("Lithium and seizures.", pmid="3"),
    ], WordList())
    (seizure,) = answer["blamed"]
    assert (seizure["papers"], seizure["blamed_by"]) == (3, 2)
    assert "".join(text for text, _ in seizure["evidence"][1]["sentence"]) == (
        "A seizure was caused by lithium."
    )
    assert ["seizure", "problem"] in seizure["evidence"][1]["sentence"]


def test_sentences_and_spelling():
    text = "Seen by Dr. Smith vs. others. It was 2.5 mg. The end"
    assert [text[a:b].strip() for a, b in split_sentences(text)] == [
        "Seen by Dr. Smith vs. others.", "It was 2.5 mg.", "The end",
    ]
    assert group_key("Seizures") == group_key("seizure")
    assert group_key("diabetes mellitus") == "diabetes mellitus"


def test_pubmed_answer_is_read():
    xml = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>42</PMID><Article>
    <Journal><JournalIssue><PubDate><MedlineDate>1998 Jan-Feb</MedlineDate></PubDate>
    </JournalIssue></Journal><ArticleTitle>On <i>lithium</i>.</ArticleTitle><Abstract>
    <AbstractText Label="AIM">One.</AbstractText><AbstractText>Two CO<sub>2</sub>.</AbstractText>
    </Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    assert parse_papers(xml) == [Paper("42", "On lithium.", "One. Two CO2.", "1998")]


def test_a_name_cannot_change_the_search():
    assert build_query('x"[ti] OR (cancer)').startswith('"x ti OR cancer"[Title/Abstract] AND ')


def test_medicine_data_is_complete():
    loader = BC5CDRDataLoader()
    sizes = {name: len(rows) for name, rows in loader.load_data().items()}
    assert sizes == {"train": 5228, "validation": 5330, "test": 5865}
    assert all(loader.validate_bio_sequence(name) for name in sizes)


def test_more_training_data_leaves_the_test_data_alone():
    plain = BC5CDRDataLoader().load_data()
    more = BC5CDRDataLoader(more_training_data=True).load_data()
    assert {name: len(rows) for name, rows in more.items()} == {
        "train": 9492, "validation": 1066, "test": 5865,
    }
    assert more["test"]["tokens"] == plain["test"]["tokens"]
    assert more["train"]["tokens"][5228:] + more["validation"]["tokens"][:] == (
        plain["validation"]["tokens"][:]
    )


def test_capitals_can_be_kept():
    assert BioTokenizer(lowercase=False).tokenizer.tokenize("Wilson") == ["Wilson"]


@pytest.fixture
def site(monkeypatch):
    finder = Finder("no model", 5)
    finder.pipeline = WordList()
    monkeypatch.setattr("scripts.app.search_papers",
                        lambda name, limit: [paper("Famotidine caused delirium.")])
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(finder))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_the_page_and_a_search(site):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    assert b"Side-effect finder" in opener.open(f"{site}/").read()
    answer = json.load(opener.open(f"{site}/api/search?medicine=%20Famotidine%20"))
    assert (answer["medicine"], answer["blamed"][0]["name"]) == ("Famotidine", "delirium")
    for wrong in ("", "%3F%3F", "a" * 81):
        with pytest.raises(urllib.error.HTTPError) as error:
            opener.open(f"{site}/api/search?medicine={wrong}")
        assert error.value.code == 400
